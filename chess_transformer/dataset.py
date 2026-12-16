"""Memory-mapped binary shard dataset for ultra-fast GPU training."""

from __future__ import annotations

import glob
import os
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset

RECORD_DTYPE = np.dtype([
    ("board", np.uint8, (64,)),   # 64 bytes: canonical piece IDs 0..12
    ("meta", np.uint8),           #  1 byte: castling (0..3) + ep_file (4..7)
    ("source", np.uint8),         #  1 byte: 0=lichess_eval, 1=lichess_puzzle
    ("move1", np.uint16),         #  2 bytes: best move idx [0..1857]
    ("move2", np.uint16),         #  2 bytes: 2nd PV move idx (65535 if none)
    ("move2_w", np.uint8),        #  1 byte: weight for move2 (0..127 -> 0.0..0.5)
    ("depth", np.uint8),          #  1 byte: Stockfish depth (0..255)
    ("wdl_w", np.uint8),          #  1 byte: win prob * 255
    ("wdl_d", np.uint8),          #  1 byte: draw prob * 255
    ("cp", np.int16),             #  2 bytes: clamped cp [-10000, 10000]
    ("rating", np.uint16),        #  2 bytes: Lichess puzzle Elo rating (0 for evals / legacy shards)
    ("pad", np.uint8, (2,)),      #  2 bytes: padding -> 80 bytes total
])
assert RECORD_DTYPE.itemsize == 80


def load_shard(path: str) -> np.memmap:
    n = os.path.getsize(path) // RECORD_DTYPE.itemsize
    return np.memmap(path, dtype=RECORD_DTYPE, mode="r", shape=(n,))


class ShardBatchStream(IterableDataset):
    """High-throughput batched shard streamer directly yielding GPU-ready mini-batches.

    Instead of Python-level per-sample __getitem__ (slow for 10k pos/s), we read
    randomized contiguous/indexed chunks of `batch_size` directly from memmapped
    80-byte shards in NumPy and convert to PyTorch tensors in one vectorized call!
    """

    def __init__(
        self,
        shard_paths: List[str],
        batch_size: int,
        seed: int = 42,
        min_depth: int = 0,
        puzzle_boost: float = 1.0,
        infinite: bool = True,
    ):
        super().__init__()
        self.shard_paths = sorted(shard_paths)
        assert len(self.shard_paths) > 0, "No shard files found"
        self.batch_size = batch_size
        self.seed = seed
        self.min_depth = min_depth
        self.puzzle_boost = puzzle_boost
        self.infinite = infinite

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1

        rng = np.random.default_rng(self.seed + worker_id * 10007)
        epoch = 0

        while True:
            # Split shards across workers each epoch with fresh permutation
            perm = rng.permutation(len(self.shard_paths))
            my_shards = [self.shard_paths[i] for i in perm[worker_id::num_workers]]
            if not my_shards:
                my_shards = [self.shard_paths[perm[worker_id % len(perm)]]]

            for spath in my_shards:
                mm = load_shard(spath)
                n = len(mm)
                if n < self.batch_size:
                    continue

                if self.min_depth > 0:
                    valid_idx = np.nonzero(mm["depth"] >= self.min_depth)[0]
                    if len(valid_idx) < self.batch_size:
                        continue
                    rng.shuffle(valid_idx)
                    n_batches = len(valid_idx) // self.batch_size
                    for b in range(n_batches):
                        idxs = valid_idx[b * self.batch_size : (b + 1) * self.batch_size]
                        chunk = mm[idxs]
                        yield _chunk_to_tensors(chunk)
                else:
                    # Fast block-shuffled indexing: shuffle blocks of 256 for sequential OS page hits
                    # plus random offset so batches are diverse and fast (~200k+ samples/sec CPU!)
                    block_size = 256
                    n_blocks = n // block_size
                    block_order = rng.permutation(n_blocks)
                    blocks_per_batch = max(1, self.batch_size // block_size)
                    n_batches = n_blocks // blocks_per_batch
                    for b in range(n_batches):
                        chosen_blocks = block_order[b * blocks_per_batch : (b + 1) * blocks_per_batch]
                        parts = [mm[blk * block_size : (blk + 1) * block_size] for blk in chosen_blocks]
                        chunk = np.concatenate(parts, axis=0)
                        if len(chunk) > self.batch_size:
                            chunk = chunk[: self.batch_size]
                        yield _chunk_to_tensors(chunk)

            epoch += 1
            if not self.infinite:
                break


def _chunk_to_tensors(chunk: np.ndarray) -> Tuple[torch.Tensor, ...]:
    board = torch.from_numpy(np.ascontiguousarray(chunk["board"]))          # uint8 [B, 64]
    meta = torch.from_numpy(np.ascontiguousarray(chunk["meta"]))            # uint8 [B]
    move1 = torch.from_numpy(np.ascontiguousarray(chunk["move1"]).astype(np.int64))   # int64 [B]
    move2 = torch.from_numpy(np.ascontiguousarray(chunk["move2"]).astype(np.int64))   # int64 [B]
    move2_w = torch.from_numpy(np.ascontiguousarray(chunk["move2_w"]).astype(np.float32) / 255.0)  # float32 [B]
    wdl_w = chunk["wdl_w"].astype(np.float32) / 255.0
    wdl_d = chunk["wdl_d"].astype(np.float32) / 255.0
    wdl_l = np.clip(1.0 - wdl_w - wdl_d, 0.0, 1.0)
    wdl = torch.from_numpy(np.stack([wdl_w, wdl_d, wdl_l], axis=-1))        # float32 [B, 3]
    cp = torch.from_numpy(np.ascontiguousarray(chunk["cp"]).astype(np.float32))       # float32 [B]
    source = torch.from_numpy(np.ascontiguousarray(chunk["source"]))        # uint8 [B]
    return board, meta, move1, move2, move2_w, wdl, cp, source


class ValidationShardDataset(Dataset):
    """Deterministic validation dataset loaded from a single .bin shard."""

    def __init__(self, path: str, max_samples: Optional[int] = None):
        mm = load_shard(path)
        if max_samples is not None and len(mm) > max_samples:
            self.data = np.array(mm[:max_samples], copy=True)
        else:
            self.data = np.array(mm, copy=True)

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(self, start: int, end: int) -> Tuple[torch.Tensor, ...]:
        return _chunk_to_tensors(self.data[start:end])


def list_shards(data_dir: str, prefix: str = "train_") -> List[str]:
    return sorted(glob.glob(os.path.join(data_dir, f"{prefix}*.bin")))

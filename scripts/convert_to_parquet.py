"""Convert 80-byte binary shards (.bin) into bucketed Parquet datasets for Zephon curricula.

Each curriculum bucket becomes its own subdirectory of Parquet shards
(``<out_dir>/<bucket>/shard_0000.parquet``), ready for ``zephon.io.Dataset.from_path``
and ``ScheduledMixtureWorkSource`` / ``StepMixturePlan``.

Supported recipes:
  - ``depth_source``: eval_shallow (d<18), eval_mid (18<=d<24), eval_deep (d>=24), puzzles
  - ``phase``:        endgame (<=12 pcs), middlegame (13..24 pcs), opening (>=25 pcs), puzzles
  - ``clarity``:      eval_clear (|cp|>=300 or move2_w==0), eval_subtle (else), puzzles
  - ``elo_depth``:    eval_shallow, eval_mid, eval_deep, puzzle_easy (<1500), puzzle_mid (1500-2099), puzzle_hard (>=2100)
  - ``source``:       evals, puzzles
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_transformer.dataset import RECORD_DTYPE, list_shards, load_shard

PARQUET_SCHEMA = pa.schema([
    ("board", pa.binary(64)),
    ("meta", pa.uint8()),
    ("source", pa.uint8()),
    ("move1", pa.uint16()),
    ("move2", pa.uint16()),
    ("move2_w", pa.uint8()),
    ("depth", pa.uint8()),
    ("wdl_w", pa.uint8()),
    ("wdl_d", pa.uint8()),
    ("cp", pa.int16()),
    ("rating", pa.uint16()),
    ("piece_count", pa.uint8()),
])

RECIPE_BUCKETS: Dict[str, List[str]] = {
    "depth_source": ["eval_shallow", "eval_mid", "eval_deep", "puzzles"],
    "phase": ["endgame", "middlegame", "opening", "puzzles"],
    "clarity": ["eval_clear", "eval_subtle", "puzzles"],
    "elo_depth": [
        "eval_shallow",
        "eval_mid",
        "eval_deep",
        "puzzle_easy",
        "puzzle_mid",
        "puzzle_hard",
    ],
    "source": ["evals", "puzzles"],
}


def assign_buckets(records: np.ndarray, recipe: str) -> Dict[str, np.ndarray]:
    """Return boolean masks mapping bucket_name -> mask over ``records``."""
    src = records["source"]
    is_eval = src == 0
    is_puzzle = src == 1

    if recipe == "depth_source":
        depth = records["depth"]
        return {
            "eval_shallow": is_eval & (depth < 18),
            "eval_mid": is_eval & (depth >= 18) & (depth < 24),
            "eval_deep": is_eval & (depth >= 24),
            "puzzles": is_puzzle,
        }

    if recipe == "phase":
        piece_count = (records["board"] != 0).sum(axis=1)
        return {
            "endgame": is_eval & (piece_count <= 12),
            "middlegame": is_eval & (piece_count >= 13) & (piece_count <= 24),
            "opening": is_eval & (piece_count >= 25),
            "puzzles": is_puzzle,
        }

    if recipe == "clarity":
        cp_abs = np.abs(records["cp"].astype(np.int32))
        clear = (cp_abs >= 300) | (records["move2_w"] == 0)
        return {
            "eval_clear": is_eval & clear,
            "eval_subtle": is_eval & (~clear),
            "puzzles": is_puzzle,
        }

    if recipe == "elo_depth":
        depth = records["depth"]
        rating = records["rating"]
        return {
            "eval_shallow": is_eval & (depth < 18),
            "eval_mid": is_eval & (depth >= 18) & (depth < 24),
            "eval_deep": is_eval & (depth >= 24),
            "puzzle_easy": is_puzzle & (rating < 1500),
            "puzzle_mid": is_puzzle & (rating >= 1500) & (rating < 2100),
            "puzzle_hard": is_puzzle & (rating >= 2100),
        }

    if recipe == "source":
        return {
            "evals": is_eval,
            "puzzles": is_puzzle,
        }

    raise ValueError(f"Unknown recipe {recipe!r}. Expected one of {sorted(RECIPE_BUCKETS)}")


def records_to_arrow_table(records: np.ndarray) -> pa.Table:
    """Vectorized conversion of structured RECORD_DTYPE array -> PyArrow Table."""
    n = len(records)
    board_bytes = np.ascontiguousarray(records["board"], dtype=np.uint8).tobytes()
    board_arr = pa.Array.from_buffers(
        pa.binary(64),
        n,
        [None, pa.py_buffer(board_bytes)],
    )
    piece_count = (records["board"] != 0).sum(axis=1, dtype=np.uint8)
    return pa.Table.from_arrays(
        [
            board_arr,
            pa.array(np.ascontiguousarray(records["meta"]), type=pa.uint8()),
            pa.array(np.ascontiguousarray(records["source"]), type=pa.uint8()),
            pa.array(np.ascontiguousarray(records["move1"]), type=pa.uint16()),
            pa.array(np.ascontiguousarray(records["move2"]), type=pa.uint16()),
            pa.array(np.ascontiguousarray(records["move2_w"]), type=pa.uint8()),
            pa.array(np.ascontiguousarray(records["depth"]), type=pa.uint8()),
            pa.array(np.ascontiguousarray(records["wdl_w"]), type=pa.uint8()),
            pa.array(np.ascontiguousarray(records["wdl_d"]), type=pa.uint8()),
            pa.array(np.ascontiguousarray(records["cp"]), type=pa.int16()),
            pa.array(np.ascontiguousarray(records["rating"]), type=pa.uint16()),
            pa.array(piece_count, type=pa.uint8()),
        ],
        schema=PARQUET_SCHEMA,
    )


class _BucketWriter:
    """Buffers records per bucket, shuffles on flush, and writes zstd Parquet shards."""

    def __init__(
        self,
        name: str,
        bucket_dir: str,
        rows_per_shard: int,
        row_group_size: int,
        rng: np.random.Generator,
        compression: str = "zstd",
    ) -> None:
        self.name = name
        self.bucket_dir = bucket_dir
        self.rows_per_shard = rows_per_shard
        self.row_group_size = row_group_size
        self.rng = rng
        self.compression = compression

        self._chunks: List[np.ndarray] = []
        self._buffered = 0
        self.shard_idx = 0
        self.total_rows = 0

    def append(self, arr: np.ndarray) -> None:
        if len(arr) == 0:
            return
        self._chunks.append(np.array(arr, copy=True))
        self._buffered += len(arr)
        while self._buffered >= self.rows_per_shard:
            self._flush_one(self.rows_per_shard)

    def _flush_one(self, take: int) -> None:
        merged = np.concatenate(self._chunks, axis=0)
        head = merged[:take]
        tail = merged[take:]
        self._chunks = [tail] if len(tail) > 0 else []
        self._buffered = len(tail)

        perm = self.rng.permutation(len(head))
        head = head[perm]

        os.makedirs(self.bucket_dir, exist_ok=True)
        out_path = os.path.join(self.bucket_dir, f"shard_{self.shard_idx:04d}.parquet")
        table = records_to_arrow_table(head)
        pq.write_table(
            table,
            out_path,
            row_group_size=self.row_group_size,
            compression=self.compression,
        )
        self.shard_idx += 1
        self.total_rows += len(head)

    def close(self) -> None:
        if self._buffered > 0:
            self._flush_one(self._buffered)


def _replace_directory_atomically(staging_dir: str, target_dir: str) -> None:
    """Replace ``target_dir`` with ``staging_dir`` without leaving stale files behind."""
    target_dir = os.path.normpath(os.path.abspath(target_dir))
    parent_dir = os.path.dirname(target_dir)
    backup_dir: Optional[str] = None
    try:
        if os.path.exists(target_dir):
            backup_dir = tempfile.mkdtemp(
                prefix=f".{os.path.basename(target_dir)}.old.",
                dir=parent_dir,
            )
            os.rmdir(backup_dir)
            os.rename(target_dir, backup_dir)
        os.rename(staging_dir, target_dir)
    except Exception:
        if backup_dir is not None and os.path.exists(backup_dir) and not os.path.exists(target_dir):
            os.rename(backup_dir, target_dir)
        raise
    else:
        if backup_dir is not None and os.path.exists(backup_dir):
            shutil.rmtree(backup_dir)


def convert_shards_to_parquet(
    data_dir: str,
    out_dir: str,
    recipe: str = "depth_source",
    shard_prefix: str = "train_",
    shard_paths: Optional[Sequence[str]] = None,
    rows_per_shard: int = 500_000,
    row_group_size: int = 65_536,
    max_positions: Optional[int] = None,
    seed: int = 42,
    compression: str = "zstd",
) -> Dict:
    """Convert .bin shards in ``data_dir`` into bucketed Parquet subdirectories in ``out_dir``.

    Writes into a fresh sibling staging directory and atomically swaps it into ``out_dir``
    so reconversions never leave surplus Parquet shards from prior runs behind.
    """
    if recipe not in RECIPE_BUCKETS:
        raise ValueError(f"Unknown recipe {recipe!r}. Expected one of {sorted(RECIPE_BUCKETS)}")

    if shard_paths is not None:
        shards = sorted(os.path.abspath(p) for p in shard_paths)
        missing = [p for p in shards if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"Missing shard files: {missing}")
    else:
        shards = list_shards(data_dir, prefix=shard_prefix)
    if not shards:
        raise FileNotFoundError(f"No shards matching '{shard_prefix}*.bin' in {data_dir}")

    out_dir = os.path.normpath(os.path.abspath(out_dir))
    parent_dir = os.path.dirname(out_dir) or "."
    os.makedirs(parent_dir, exist_ok=True)
    staging_dir = tempfile.mkdtemp(
        prefix=f".{os.path.basename(out_dir)}.tmp.",
        dir=parent_dir,
    )

    try:
        rng = np.random.default_rng(seed)
        writers = {
            b: _BucketWriter(
                name=b,
                bucket_dir=os.path.join(staging_dir, b),
                rows_per_shard=rows_per_shard,
                row_group_size=row_group_size,
                rng=rng,
                compression=compression,
            )
            for b in RECIPE_BUCKETS[recipe]
        }

        t0 = time.time()
        seen = 0
        zero_rating_puzzles = 0

        for idx, spath in enumerate(shards, start=1):
            mm = load_shard(spath)
            if max_positions is not None:
                remaining = max_positions - seen
                if remaining <= 0:
                    break
                if len(mm) > remaining:
                    mm = mm[:remaining]

            if recipe == "elo_depth":
                zero_rating_puzzles += int(((mm["source"] == 1) & (mm["rating"] == 0)).sum())

            masks = assign_buckets(mm, recipe)
            for bname, mask in masks.items():
                if mask.any():
                    writers[bname].append(mm[mask])

            seen += len(mm)
            elapsed = time.time() - t0
            print(
                f"[convert] ({idx}/{len(shards)}) {os.path.basename(spath)} | "
                f"seen={seen:,} | {seen / max(elapsed, 1e-3):,.0f} pos/s",
                flush=True,
            )
            if max_positions is not None and seen >= max_positions:
                break

        for w in writers.values():
            w.close()

        if recipe == "elo_depth" and zero_rating_puzzles > 0:
            print(
                f"[convert] WARNING: {zero_rating_puzzles:,} puzzle records had rating=0 "
                "(likely from legacy HF .bin shards without Elo ratings) and were placed in 'puzzle_easy'. "
                "Re-run prepare_data.py to populate puzzle Elo ratings.",
                flush=True,
            )

        manifest = {
            "recipe": recipe,
            "source_dir": os.path.abspath(data_dir),
            "source_shards": [os.path.basename(s) for s in shards],
            "max_positions": max_positions,
            "total_positions": seen,
            "rows_per_shard": rows_per_shard,
            "row_group_size": row_group_size,
            "compression": compression,
            "buckets": {
                b: {"rows": w.total_rows, "shards": w.shard_idx}
                for b, w in writers.items()
                if w.total_rows > 0
            },
        }
        staging_manifest = os.path.join(staging_dir, "manifest.json")
        with open(staging_manifest, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        _replace_directory_atomically(staging_dir, out_dir)
    except Exception:
        if os.path.exists(staging_dir):
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    manifest_path = os.path.join(out_dir, "manifest.json")
    elapsed = time.time() - t0
    print(f"[convert] Done in {elapsed:.1f}s -> {manifest_path}", flush=True)
    for b, info in manifest["buckets"].items():
        print(f"  - {b:14s}: {info['rows']:10,} rows ({info['shards']} shards)", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert .bin shards to Zephon-ready bucketed Parquet.")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory with train_*.bin shards.")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for bucketed Parquet datasets.")
    parser.add_argument(
        "--recipe",
        type=str,
        default="depth_source",
        choices=sorted(RECIPE_BUCKETS),
        help="Curriculum bucketing recipe.",
    )
    parser.add_argument("--shard-prefix", type=str, default="train_")
    parser.add_argument("--rows-per-shard", type=int, default=500_000)
    parser.add_argument("--row-group-size", type=int, default=65_536)
    parser.add_argument("--max-positions", type=int, default=None, help="Optional cap for quick local tests.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compression", type=str, default="zstd")
    args = parser.parse_args()

    convert_shards_to_parquet(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        recipe=args.recipe,
        shard_prefix=args.shard_prefix,
        rows_per_shard=args.rows_per_shard,
        row_group_size=args.row_group_size,
        max_positions=args.max_positions,
        seed=args.seed,
        compression=args.compression,
    )


if __name__ == "__main__":
    main()

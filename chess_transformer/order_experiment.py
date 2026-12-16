"""Matched-exposure depth curricula for a single Zephon training lane."""

import hashlib
from pathlib import Path

import numpy as np
from zephon.work import StepMixturePlan

ARMS = ("order_uniform", "order_forward", "order_reverse")
BUCKETS = (
    "eval_deep",
    "eval_mid",
    "eval_shallow",
    "puzzles",
)  # Zephon dataset ID order


def chunk_quotas(sizes, arm, steps, batch_size, chunk_size):
    """Round cumulative targets, so no independent per-chunk rounding error accumulates."""
    if arm not in ARMS or set(sizes) != set(BUCKETS):
        raise ValueError(
            "Order experiments require a matched arm and all four depth_source buckets"
        )
    total = steps * batch_size
    if (
        chunk_size <= 0
        or chunk_size % batch_size
        or total % chunk_size
        or total < 2 * chunk_size
    ):
        raise ValueError(
            "Use at least two whole chunks with an integral number of batches per chunk"
        )
    counts = np.array([sizes[k] for k in BUCKETS], dtype=np.int64)
    if total > counts.sum() or counts.min() <= 0:
        raise ValueError(
            "Insufficient depth_source records for sampling without replacement"
        )

    # Largest remainders give a single integer budget shared by all arms.
    quota, remainder = np.divmod(counts * total, counts.sum())
    quota[np.argsort(-remainder, kind="stable")[: total - quota.sum()]] += 1
    mean = quota / total
    delta = np.array([0.85, 0, 0, 0.15]) - mean
    # Smaller/local corpora may not support the full slope without negative weights.
    moving = delta != 0
    delta *= min(1.0, np.min(mean[moving] / np.abs(delta[moving])))
    if arm == "order_uniform":
        delta.fill(0)

    n = total // chunk_size
    chunks = np.empty((n, len(BUCKETS)), dtype=np.int64)
    used = np.zeros_like(quota)
    for i in range(1, n + 1):
        # Integral of mean + (2t - 1) * delta over [0, i/n].
        target = i * chunk_size * (mean + (i / n - 1) * delta)
        need = target - used
        take = np.clip(np.floor(need).astype(np.int64), 0, quota - used)
        while take.sum() < chunk_size:
            take[np.argmax(np.where(take < quota - used, need - take, -np.inf))] += 1
        while take.sum() > chunk_size:
            take[np.argmax(np.where(take > 0, take - need, -np.inf))] -= 1
        used += take
        chunks[i - 1] = take
    return chunks[::-1] if arm == "order_reverse" else chunks


class OrderExperiment:
    """Check unique Parquet row IDs at delivery, including across checkpoint restores."""

    def __init__(self, datasets, arm, steps, batch_size, chunk_size):
        self.arm = arm
        self.batch_size = batch_size
        self.chunk_size = chunk_size
        sizes = {k: ds.total() for k, ds in datasets.items()}
        self.chunks = chunk_quotas(sizes, arm, steps, batch_size, chunk_size)
        self.targets = self.chunks.cumsum(axis=0)
        self.plan = StepMixturePlan(
            phases=[
                (i * chunk_size // batch_size, dict(zip(BUCKETS, row.tolist())))
                for i, row in enumerate(self.chunks)
            ],
            total_steps=steps,
        )
        # Bind row IDs to file contents, even if someone replaces a shard of equal size.
        digest = hashlib.sha256()
        self.offsets = {}
        offset = 0
        for d, name in enumerate(BUCKETS):
            ds = datasets[name]
            for path in sorted(Path(ds.path).rglob("*.parquet")):
                digest.update(f"{name}/{path.relative_to(ds.path)}".encode())
                with path.open("rb") as f:
                    digest.update(hashlib.file_digest(f, "sha256").digest())
            for shard, count in zip(ds.ids(), ds.counts()):
                self.offsets[d, int(shard)] = offset
                offset += int(count)
        self.corpus = digest.hexdigest()
        self.seen = np.zeros(offset, dtype=bool)
        self.used = np.zeros(len(BUCKETS), dtype=np.int64)

    def observe(self, ids):
        if len(ids) != self.batch_size:
            raise ValueError("Incomplete order experiment batch")
        indices = np.fromiter(
            (self.offsets[d, s] + r for d, s, r in ids), dtype=np.int64
        )
        if self.seen[indices].any() or np.unique(indices).size != len(ids):
            raise ValueError("Repeated record in order experiment")
        self.seen[indices] = True
        self.used += np.bincount([d for d, _, _ in ids], minlength=len(BUCKETS))
        n = int(self.used.sum())
        if n % self.chunk_size == 0:
            if not np.array_equal(self.used, self.targets[n // self.chunk_size - 1]):
                raise ValueError(
                    f"Order experiment departed from scheduled quotas at record {n}"
                )

    def checkpoint(self):
        return dict(
            arm=self.arm,
            corpus=self.corpus,
            used=self.used.tolist(),
            seen=np.packbits(self.seen).tobytes(),
        )

    def restore(self, state):
        if state["corpus"] != self.corpus or state["arm"] != self.arm:
            raise ValueError("Order experiment checkpoint mismatch")
        self.used[:] = state["used"]
        self.seen[:] = np.unpackbits(
            np.frombuffer(state["seen"], dtype=np.uint8), count=len(self.seen)
        )

    def report(self):
        if (
            not np.array_equal(self.used, self.targets[-1])
            or self.seen.sum() != self.used.sum()
        ):
            raise ValueError("Incomplete order experiment")
        return dict(
            corpus_sha256=self.corpus,
            rows_sha256=hashlib.sha256(np.packbits(self.seen)).hexdigest(),
            counts=dict(zip(BUCKETS, self.used.tolist())),
        )

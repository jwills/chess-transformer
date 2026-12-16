"""Zephon 0.3.0 curriculum dataloader for bucketed ChessTransformer Parquet datasets."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

import numpy as np
import torch

from zephon import Pipeline
from zephon.io import Dataset
from zephon.types import SampleBatch
from zephon.work import (
    ConstantSchedule,
    MixtureSpec,
    PiecewiseConstantSchedule,
    PiecewiseLinearSchedule,
    ScheduledMixtureWorkSource,
    StaticMixtureWorkSource,
    StepMixturePlan,
)

from chess_transformer.order_experiment import ARMS, OrderExperiment

CURRICULUM_PRESETS = (
    *ARMS,
    "uniform",
    "depth_anneal",
    "depth_anneal_puz15",
    "depth_2stage",
    "depth_2stage_puz15",
    "tactics_ramp",
    "phase_easy_to_hard",
    "clarity_easy_to_hard",
    "elo_ladder",
)


def discover_parquet_buckets(parquet_dir: str) -> Dict[str, Dataset]:
    """Load each Parquet bucket subdirectory under ``parquet_dir`` as a Zephon ``Dataset``.

    When ``manifest.json`` is present, validates that Zephon's discovered row count
    for every bucket (and overall total) matches the manifest so stale or surplus
    Parquet shards cannot silently contaminate training.
    """
    if not os.path.isdir(parquet_dir):
        raise FileNotFoundError(f"Parquet directory does not exist: {parquet_dir}")

    manifest_path = os.path.join(parquet_dir, "manifest.json")
    manifest: Optional[Dict[str, Any]] = None
    expected_rows: Dict[str, int] = {}
    bucket_names: List[str] = []
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        for name, info in manifest.get("buckets", {}).items():
            rows = int(info.get("rows", 0))
            if rows > 0:
                bucket_names.append(name)
                expected_rows[name] = rows
    else:
        for entry in sorted(os.listdir(parquet_dir)):
            sub = os.path.join(parquet_dir, entry)
            if os.path.isdir(sub) and any(fn.endswith(".parquet") for fn in os.listdir(sub)):
                bucket_names.append(entry)

    if not bucket_names:
        raise ValueError(f"No non-empty Parquet bucket subdirectories found in {parquet_dir}")

    datasets = {
        name: Dataset.from_path(name, os.path.join(parquet_dir, name), fmt="parquet")
        for name in sorted(bucket_names)
    }

    if manifest is not None:
        mismatches: List[str] = []
        for name, ds in datasets.items():
            discovered = ds.total()
            expected = expected_rows[name]
            if discovered != expected:
                mismatches.append(f"{name}: discovered={discovered}, manifest={expected}")
        if mismatches:
            raise ValueError(
                f"Parquet bucket row count mismatch against {manifest_path} "
                f"({'; '.join(mismatches)}). Re-run convert_to_parquet.py into a clean directory."
            )
        manifest_total = manifest.get("total_positions")
        if manifest_total is not None:
            discovered_total = sum(ds.total() for ds in datasets.values())
            if discovered_total != int(manifest_total):
                raise ValueError(
                    f"Parquet total row count mismatch against {manifest_path}: "
                    f"discovered={discovered_total}, manifest={int(manifest_total)}."
                )

    return datasets


def _require_buckets(available: Mapping[str, Dataset], required: List[str], preset: str) -> None:
    missing = [b for b in required if b not in available]
    if missing:
        raise ValueError(
            f"Curriculum preset {preset!r} requires buckets {required}, "
            f"but {missing} are missing (available: {sorted(available)})"
        )


def build_curriculum_plan(
    preset: str,
    datasets: Mapping[str, Dataset],
    total_steps: int,
) -> Optional[StepMixturePlan]:
    """Build a Zephon ``StepMixturePlan`` for ``preset``, or ``None`` for static ``uniform``."""
    if preset == "uniform":
        return None

    if total_steps < 2:
        raise ValueError(f"total_steps must be >= 2 for scheduled curricula, got {total_steps}")

    s20 = max(1, int(round(0.20 * total_steps)))
    s35 = max(s20 + 1, int(round(0.35 * total_steps))) if total_steps >= 5 else max(1, total_steps // 2)
    s50 = max(1, int(round(0.50 * total_steps)))
    s75 = max(s50 + 1, int(round(0.75 * total_steps))) if total_steps >= 4 else max(1, total_steps - 1)
    s80 = max(1, min(total_steps - 1, int(round(0.80 * total_steps))))

    if preset == "depth_anneal":
        _require_buckets(datasets, ["eval_shallow", "eval_mid", "eval_deep", "puzzles"], preset)
        return StepMixturePlan(
            schedules={
                "eval_shallow": PiecewiseLinearSchedule([(0, 0.35), (s50, 0.10), (total_steps, 0.0)]),
                "eval_mid": PiecewiseLinearSchedule([(0, 0.25), (s50, 0.30), (total_steps, 0.10)]),
                "eval_deep": PiecewiseLinearSchedule([(0, 0.20), (s50, 0.40), (total_steps, 0.85)]),
                "puzzles": PiecewiseLinearSchedule([(0, 0.20), (s50, 0.20), (total_steps, 0.05)]),
            },
            total_steps=total_steps,
            on_misaligned_breakpoint="split",
        )

    if preset == "depth_anneal_puz15":
        _require_buckets(datasets, ["eval_shallow", "eval_mid", "eval_deep", "puzzles"], preset)
        return StepMixturePlan(
            schedules={
                "eval_shallow": PiecewiseLinearSchedule([(0, 0.35), (s50, 0.10), (total_steps, 0.0)]),
                "eval_mid": PiecewiseLinearSchedule([(0, 0.25), (s50, 0.25), (total_steps, 0.0)]),
                "eval_deep": PiecewiseLinearSchedule([(0, 0.20), (s50, 0.45), (total_steps, 0.85)]),
                "puzzles": PiecewiseLinearSchedule([(0, 0.20), (s50, 0.20), (total_steps, 0.15)]),
            },
            total_steps=total_steps,
            on_misaligned_breakpoint="split",
        )

    if preset == "depth_2stage":
        _require_buckets(datasets, ["eval_shallow", "eval_mid", "eval_deep", "puzzles"], preset)
        total_rows = sum(ds.total() for ds in datasets.values())
        natural = {name: ds.total() / total_rows for name, ds in datasets.items()}
        return StepMixturePlan(
            phases=[
                (0, natural),
                (s80, {"eval_shallow": 0.0, "eval_mid": 0.0, "eval_deep": 1.0, "puzzles": 0.0}),
            ],
            total_steps=total_steps,
            on_misaligned_breakpoint="split",
        )

    if preset == "depth_2stage_puz15":
        _require_buckets(datasets, ["eval_shallow", "eval_mid", "eval_deep", "puzzles"], preset)
        total_rows = sum(ds.total() for ds in datasets.values())
        natural = {name: ds.total() / total_rows for name, ds in datasets.items()}
        return StepMixturePlan(
            phases=[
                (0, natural),
                (s80, {"eval_shallow": 0.0, "eval_mid": 0.0, "eval_deep": 0.85, "puzzles": 0.15}),
            ],
            total_steps=total_steps,
            on_misaligned_breakpoint="split",
        )

    if preset == "tactics_ramp":
        if set(datasets) == {"evals", "puzzles"}:
            return StepMixturePlan(
                schedules={
                    "evals": PiecewiseLinearSchedule([(0, 0.90), (s50, 0.60), (total_steps, 0.95)]),
                    "puzzles": PiecewiseLinearSchedule([(0, 0.10), (s50, 0.40), (total_steps, 0.05)]),
                },
                total_steps=total_steps,
                on_misaligned_breakpoint="split",
            )
        _require_buckets(datasets, ["eval_shallow", "eval_mid", "eval_deep", "puzzles"], preset)
        return StepMixturePlan(
            schedules={
                "eval_shallow": PiecewiseLinearSchedule([(0, 0.35), (s50, 0.10), (total_steps, 0.0)]),
                "eval_mid": PiecewiseLinearSchedule([(0, 0.30), (s50, 0.25), (total_steps, 0.15)]),
                "eval_deep": PiecewiseLinearSchedule([(0, 0.25), (s50, 0.30), (total_steps, 0.80)]),
                "puzzles": PiecewiseLinearSchedule([(0, 0.10), (s50, 0.35), (total_steps, 0.05)]),
            },
            total_steps=total_steps,
            on_misaligned_breakpoint="split",
        )

    if preset == "phase_easy_to_hard":
        _require_buckets(datasets, ["endgame", "middlegame", "opening", "puzzles"], preset)
        return StepMixturePlan(
            schedules={
                "endgame": PiecewiseLinearSchedule([(0, 0.50), (s50, 0.25), (total_steps, 0.20)]),
                "middlegame": PiecewiseLinearSchedule([(0, 0.25), (s50, 0.35), (total_steps, 0.40)]),
                "opening": PiecewiseLinearSchedule([(0, 0.10), (s50, 0.20), (total_steps, 0.30)]),
                "puzzles": PiecewiseLinearSchedule([(0, 0.15), (s50, 0.20), (total_steps, 0.10)]),
            },
            total_steps=total_steps,
            on_misaligned_breakpoint="split",
        )

    if preset == "clarity_easy_to_hard":
        _require_buckets(datasets, ["eval_clear", "eval_subtle", "puzzles"], preset)
        return StepMixturePlan(
            schedules={
                "eval_clear": PiecewiseLinearSchedule([(0, 0.60), (s50, 0.40), (total_steps, 0.25)]),
                "eval_subtle": PiecewiseLinearSchedule([(0, 0.15), (s50, 0.40), (total_steps, 0.65)]),
                "puzzles": PiecewiseLinearSchedule([(0, 0.25), (s50, 0.20), (total_steps, 0.10)]),
            },
            total_steps=total_steps,
            on_misaligned_breakpoint="split",
        )

    if preset == "elo_ladder":
        required = [
            "eval_shallow",
            "eval_mid",
            "eval_deep",
            "puzzle_easy",
            "puzzle_mid",
            "puzzle_hard",
        ]
        _require_buckets(datasets, required, preset)
        return StepMixturePlan(
            schedules={
                "eval_shallow": PiecewiseLinearSchedule([(0, 0.30), (s50, 0.10), (total_steps, 0.0)]),
                "eval_mid": PiecewiseLinearSchedule([(0, 0.25), (s50, 0.25), (total_steps, 0.10)]),
                "eval_deep": PiecewiseLinearSchedule([(0, 0.15), (s50, 0.35), (total_steps, 0.70)]),
                "puzzle_easy": PiecewiseLinearSchedule([(0, 0.25), (s35, 0.15), (s75, 0.0), (total_steps, 0.0)]),
                "puzzle_mid": PiecewiseLinearSchedule([(0, 0.05), (s35, 0.10), (s75, 0.15), (total_steps, 0.05)]),
                "puzzle_hard": PiecewiseLinearSchedule([(0, 0.0), (s35, 0.05), (s75, 0.15), (total_steps, 0.15)]),
            },
            total_steps=total_steps,
            on_misaligned_breakpoint="split",
        )

    raise ValueError(f"Unknown curriculum preset {preset!r}. Expected one of {CURRICULUM_PRESETS}")


_COLLATED_KEYS = ("board", "meta", "move1", "move2", "move2_w", "wdl", "cp", "source")


def _rows_to_numpy_dict(batch: SampleBatch) -> Dict[str, np.ndarray]:
    records = batch.records
    n = len(records)
    payloads = [r.payload for r in records]

    first_board = payloads[0]["board"]
    if isinstance(first_board, (bytes, bytearray, memoryview)):
        board_np = np.frombuffer(
            b"".join(p["board"] for p in payloads), dtype=np.uint8
        ).reshape(n, 64).copy()
    else:
        board_np = np.stack([np.asarray(p["board"], dtype=np.uint8) for p in payloads], axis=0)

    meta_np = np.fromiter((p["meta"] for p in payloads), dtype=np.uint8, count=n)
    move1_np = np.fromiter((p["move1"] for p in payloads), dtype=np.int64, count=n)
    move2_np = np.fromiter((p["move2"] for p in payloads), dtype=np.int64, count=n)
    move2_w_np = np.fromiter((p["move2_w"] for p in payloads), dtype=np.float32, count=n) / 255.0
    wdl_w = np.fromiter((p["wdl_w"] for p in payloads), dtype=np.float32, count=n) / 255.0
    wdl_d = np.fromiter((p["wdl_d"] for p in payloads), dtype=np.float32, count=n) / 255.0
    wdl_l = np.clip(1.0 - wdl_w - wdl_d, 0.0, 1.0)
    wdl_np = np.stack([wdl_w, wdl_d, wdl_l], axis=-1)
    cp_np = np.fromiter((p["cp"] for p in payloads), dtype=np.float32, count=n)
    source_np = np.fromiter((p["source"] for p in payloads), dtype=np.uint8, count=n)

    return {
        "board": board_np,
        "meta": meta_np,
        "move1": move1_np,
        "move2": move2_np,
        "move2_w": move2_w_np,
        "wdl": wdl_np,
        "cp": cp_np,
        "source": source_np,
    }


def collate_batch_to_numpy(batch: SampleBatch) -> SampleBatch:
    """Collapse per-row dicts into 8 contiguous NumPy arrays inside Zephon's MTP worker.

    Preserves every record's ``meta`` (lane/chunk/sample cursor) for deterministic
    checkpointing while shipping 8 arrays over IPC instead of B Python dicts.
    """
    records = batch.records
    collated = _rows_to_numpy_dict(batch)
    new_records = (replace(records[0], payload=collated),) + tuple(
        replace(r, payload=None) for r in records[1:]
    )
    return SampleBatch(records=new_records)


def sample_batch_to_tensors(batch: SampleBatch) -> Tuple[torch.Tensor, ...]:
    """Convert a Zephon ``SampleBatch`` into the 8-tensor training tuple."""
    first_payload = batch.records[0].payload
    if isinstance(first_payload, dict) and "wdl" in first_payload:
        return tuple(torch.from_numpy(first_payload[k]) for k in _COLLATED_KEYS)
    collated = _rows_to_numpy_dict(batch)
    return tuple(torch.from_numpy(collated[k]) for k in _COLLATED_KEYS)


class ZephonChessLoader:
    """Thin wrapper around a Zephon ``Pipeline`` yielding ChessTransformer tensor batches."""

    def __init__(
        self,
        parquet_dir: str,
        batch_size: int,
        total_steps: int,
        curriculum: str = "depth_anneal",
        seed: int = 42,
        chunk_size: int = 16384,
        workers: int = 4,
        shuffle_within_shard: bool = False,
        mtp_mode: bool = True,
        plan: Optional[StepMixturePlan] = None,
    ) -> None:
        self.parquet_dir = parquet_dir
        self.batch_size = batch_size
        self.total_steps = total_steps
        self.curriculum = curriculum
        self.chunk_size = chunk_size
        self.datasets_by_name = discover_parquet_buckets(parquet_dir)
        datasets = list(self.datasets_by_name.values())

        self.experiment = None
        if curriculum in ARMS:
            if plan is not None or shuffle_within_shard:
                raise ValueError("Matched curricula use a fixed plan and shard traversal")
            self.experiment = OrderExperiment(
                self.datasets_by_name, curriculum, total_steps, batch_size, chunk_size
            )
            plan = self.experiment.plan
        elif plan is None:
            plan = build_curriculum_plan(curriculum, self.datasets_by_name, total_steps)
        self.plan = plan

        if plan is None:
            total_rows = sum(ds.total() for ds in datasets)
            natural = {ds.name: ds.total() / total_rows for ds in datasets}
            self.work_source = StaticMixtureWorkSource(
                datasets=datasets,
                mixture=MixtureSpec(natural),
                chunk_size=chunk_size,
                seed=seed,
                shuffle_shards=True,
                shuffle_within_shard=shuffle_within_shard,
                exhausted_policy="repeat",
            )
        else:
            self.work_source = ScheduledMixtureWorkSource(
                datasets=datasets,
                schedule=plan,
                chunk_size=chunk_size,
                seed=seed,
                shuffle_shards=True,
                shuffle_within_shard=shuffle_within_shard,
                exhausted_policy="stop" if self.experiment else "repeat",
            )

        self.pipeline = (
            Pipeline(self.work_source)
            .fetch(parallelism=max(1, workers), max_batch=batch_size)
            .batch(microbatch_size=batch_size, drop_last=True)
            .map_batch(
                collate_batch_to_numpy,
                drop_none=False,
                preserves_records=True,
                parallelism=max(1, workers),
            )
            .options(
                global_batch_size=batch_size,
                deterministic=True,
                max_workers=max(1, workers),
                mtp_mode=mtp_mode,
            )
        )

    def describe(self) -> str:
        lines = [
            f"ZephonChessLoader(curriculum={self.curriculum!r}, batch_size={self.batch_size}, "
            f"buckets={ {k: v.total() for k, v in self.datasets_by_name.items()} })"
        ]
        if self.experiment:
            lines.append(f"Matched row budgets: {self.experiment.targets[-1].tolist()}")
        elif self.plan is not None:
            lines.append(
                self.plan.describe(
                    global_batch_size=self.batch_size,
                    chunk_size=self.chunk_size,
                    canonical_replicas=1,
                )
            )
        return "\n".join(lines)

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, ...]]:
        for sample_batch in self.pipeline:
            if self.experiment:
                self.experiment.observe(sample_batch.ids)
            yield sample_batch_to_tensors(sample_batch)

    def checkpoint(self) -> Dict[str, Any]:
        state = self.pipeline.checkpoint()
        if self.experiment:
            return {"pipeline": state, "order": self.experiment.checkpoint()}
        return state

    def restore(self, state: Dict[str, Any]) -> None:
        if self.experiment:
            self.experiment.restore(state["order"])
            state = state["pipeline"]
        self.pipeline.restore(state)

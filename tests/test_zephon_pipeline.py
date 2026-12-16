"""Regression tests for Parquet conversion, manifest validation, and deterministic Zephon resumption."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from chess_transformer.dataset import RECORD_DTYPE
from chess_transformer.zephon_loader import discover_parquet_buckets
from scripts.convert_to_parquet import convert_shards_to_parquet


def _make_synthetic_records(n: int, seed: int = 0) -> np.ndarray:
    """Create ``n`` valid RECORD_DTYPE records distributed across all depth_source buckets."""
    rng = np.random.default_rng(seed)
    arr = np.zeros(n, dtype=RECORD_DTYPE)
    for i in range(n):
        # Simple valid board token IDs in [0, 12]
        arr["board"][i] = rng.integers(0, 13, size=64, dtype=np.uint8)
        arr["meta"][i] = np.uint8(rng.integers(0, 16))
        bucket_idx = i % 4
        if bucket_idx == 0:
            arr["source"][i] = 0
            arr["depth"][i] = 14  # eval_shallow
        elif bucket_idx == 1:
            arr["source"][i] = 0
            arr["depth"][i] = 20  # eval_mid
        elif bucket_idx == 2:
            arr["source"][i] = 0
            arr["depth"][i] = 28  # eval_deep
        else:
            arr["source"][i] = 1
            arr["depth"][i] = 0  # puzzles
            arr["rating"][i] = 1750
        arr["move1"][i] = np.uint16(rng.integers(0, 1858))
        arr["move2"][i] = np.uint16(rng.integers(0, 1858))
        arr["move2_w"][i] = np.uint8(64)
        arr["wdl_w"][i] = np.uint8(120)
        arr["wdl_d"][i] = np.uint8(80)
        arr["cp"][i] = np.int16(rng.integers(-500, 500))
    return arr


def _write_bin_shard(path: str, records: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    records.tofile(path)


class TestParquetConversionAndValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="chess_pq_test_")
        self.raw_dir = os.path.join(self.tmpdir, "raw")
        self.pq_dir = os.path.join(self.tmpdir, "parquet_depth")
        _write_bin_shard(os.path.join(self.raw_dir, "train_eval_0000.bin"), _make_synthetic_records(48, seed=1))
        _write_bin_shard(os.path.join(self.raw_dir, "train_eval_0001.bin"), _make_synthetic_records(48, seed=2))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_reconversion_with_fewer_positions_leaves_no_stale_shards(self) -> None:
        # Initial conversion: 96 positions with 8 rows/shard -> 3 shards per bucket
        m1 = convert_shards_to_parquet(
            data_dir=self.raw_dir,
            out_dir=self.pq_dir,
            recipe="depth_source",
            rows_per_shard=8,
            row_group_size=4,
            max_positions=96,
            seed=42,
        )
        self.assertEqual(m1["total_positions"], 96)
        ds1 = discover_parquet_buckets(self.pq_dir)
        self.assertEqual(sum(ds.total() for ds in ds1.values()), 96)

        # Reconvert into the same directory with fewer positions (32 -> 1 shard per bucket)
        m2 = convert_shards_to_parquet(
            data_dir=self.raw_dir,
            out_dir=self.pq_dir,
            recipe="depth_source",
            rows_per_shard=8,
            row_group_size=4,
            max_positions=32,
            seed=42,
        )
        self.assertEqual(m2["total_positions"], 32)
        ds2 = discover_parquet_buckets(self.pq_dir)
        self.assertEqual(sum(ds.total() for ds in ds2.values()), 32)
        for bucket, info in m2["buckets"].items():
            pq_files = sorted(fn for fn in os.listdir(os.path.join(self.pq_dir, bucket)) if fn.endswith(".parquet"))
            self.assertEqual(len(pq_files), info["shards"])

    def test_discover_parquet_buckets_rejects_surplus_shard_contamination(self) -> None:
        convert_shards_to_parquet(
            data_dir=self.raw_dir,
            out_dir=self.pq_dir,
            recipe="depth_source",
            rows_per_shard=8,
            row_group_size=4,
            max_positions=32,
            seed=42,
        )
        # Plant a surplus Parquet shard in eval_deep to simulate stale files
        bucket_dir = os.path.join(self.pq_dir, "eval_deep")
        shutil.copy2(
            os.path.join(bucket_dir, "shard_0000.parquet"),
            os.path.join(bucket_dir, "shard_0001.parquet"),
        )
        with self.assertRaisesRegex(ValueError, "row count mismatch"):
            discover_parquet_buckets(self.pq_dir)

    def test_modal_manifest_check_detects_shard_limit_changes(self) -> None:
        try:
            from scripts.modal_train import _manifest_matches_request
        except ImportError:
            self.skipTest("modal is not installed in this environment")

        shard0 = os.path.join(self.raw_dir, "train_eval_0000.bin")
        shard1 = os.path.join(self.raw_dir, "train_eval_0001.bin")
        convert_shards_to_parquet(
            data_dir=self.raw_dir,
            out_dir=self.pq_dir,
            recipe="depth_source",
            shard_paths=[shard0, shard1],
            rows_per_shard=16,
            row_group_size=8,
            seed=42,
        )

        # Matches when request matches
        self.assertIsNotNone(
            _manifest_matches_request(
                pq_dir=self.pq_dir,
                recipe="depth_source",
                expected_source_shards=["train_eval_0000.bin", "train_eval_0001.bin"],
                rows_per_shard=16,
            )
        )
        # Rejects when shard limit changes (e.g. max_eval_shards=1)
        self.assertIsNone(
            _manifest_matches_request(
                pq_dir=self.pq_dir,
                recipe="depth_source",
                expected_source_shards=["train_eval_0000.bin"],
                rows_per_shard=16,
            )
        )
        # Rejects when rows_per_shard changes
        self.assertIsNone(
            _manifest_matches_request(
                pq_dir=self.pq_dir,
                recipe="depth_source",
                expected_source_shards=["train_eval_0000.bin", "train_eval_0001.bin"],
                rows_per_shard=32,
            )
        )


class TestDeterministicZephonResume(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="chess_resume_test_")
        self.data_dir = os.path.join(self.tmpdir, "data")
        self.pq_dir = os.path.join(self.tmpdir, "parquet")
        _write_bin_shard(os.path.join(self.data_dir, "train_0000.bin"), _make_synthetic_records(128, seed=7))
        _write_bin_shard(os.path.join(self.data_dir, "val_eval.bin"), _make_synthetic_records(16, seed=9))
        convert_shards_to_parquet(
            data_dir=self.data_dir,
            out_dir=self.pq_dir,
            recipe="depth_source",
            rows_per_shard=16,
            row_group_size=8,
            seed=42,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _run_train(self, extra_args: list[str]) -> subprocess.CompletedProcess:
        cmd = [
            sys.executable,
            os.path.join(REPO_ROOT, "scripts", "train.py"),
            "--loader", "zephon",
            "--data-dir", self.data_dir,
            "--parquet-dir", self.pq_dir,
            "--curriculum", "depth_anneal",
            "--device", "cpu",
            "--no-compile",
            "--batch-size", "4",
            "--chunk-size", "8",
            "--workers", "1",
            "--lr", "1e-3",
            "--min-lr", "1e-4",
            "--warmup-steps", "2",
            "--log-every", "100",
            "--seed", "123",
            *extra_args,
        ]
        return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)

    def test_resume_matches_uninterrupted_run_deterministically(self) -> None:
        ckpt_uninterrupted = os.path.join(self.tmpdir, "ckpt_uninterrupted")
        ckpt_resumed = os.path.join(self.tmpdir, "ckpt_resumed")

        # 1. Uninterrupted 6-step run (eval every 2 steps, plus final step 6)
        r_full = self._run_train([
            "--ckpt-dir", ckpt_uninterrupted,
            "--stage-name", "full",
            "--max-steps", "6",
            "--eval-every", "6",
        ])
        self.assertEqual(r_full.returncode, 0, msg=f"stderr:\n{r_full.stderr}\nstdout:\n{r_full.stdout}")

        # 2. Split run with identical 6-step horizon:
        #    Part 1 stops cleanly after step 1 via --max-hours 0, Part 2 stops after step 2,
        #    Part 3 resumes to step 6.
        r_part1 = self._run_train([
            "--ckpt-dir", ckpt_resumed,
            "--stage-name", "split",
            "--max-steps", "6",
            "--max-hours", "0",
            "--eval-every", "6",
        ])
        self.assertEqual(r_part1.returncode, 0, msg=f"stderr:\n{r_part1.stderr}\nstdout:\n{r_part1.stdout}")

        mid_ckpt_path = os.path.join(ckpt_resumed, "split_latest.pt")
        mid_ckpt = torch.load(mid_ckpt_path, map_location="cpu", weights_only=False)
        self.assertEqual(mid_ckpt["step"], 1)
        self.assertEqual(mid_ckpt["positions_seen"], 4)
        self.assertIn("loader_state", mid_ckpt)
        self.assertIn("rng_state", mid_ckpt)

        r_part2 = self._run_train([
            "--ckpt-dir", ckpt_resumed,
            "--stage-name", "split",
            "--resume", mid_ckpt_path,
            "--max-steps", "6",
            "--max-hours", "0",
            "--eval-every", "6",
        ])
        self.assertEqual(r_part2.returncode, 0, msg=f"stderr:\n{r_part2.stderr}\nstdout:\n{r_part2.stdout}")
        mid_ckpt2 = torch.load(mid_ckpt_path, map_location="cpu", weights_only=False)
        self.assertEqual(mid_ckpt2["step"], 2)
        self.assertEqual(mid_ckpt2["positions_seen"], 8)

        r_part3 = self._run_train([
            "--ckpt-dir", ckpt_resumed,
            "--stage-name", "split",
            "--resume", mid_ckpt_path,
            "--max-steps", "6",
            "--eval-every", "6",
        ])
        self.assertEqual(r_part3.returncode, 0, msg=f"stderr:\n{r_part3.stderr}\nstdout:\n{r_part3.stdout}")

        full_ckpt = torch.load(os.path.join(ckpt_uninterrupted, "full_latest.pt"), map_location="cpu", weights_only=False)
        resumed_ckpt = torch.load(mid_ckpt_path, map_location="cpu", weights_only=False)

        self.assertEqual(resumed_ckpt["step"], full_ckpt["step"])
        self.assertEqual(resumed_ckpt["positions_seen"], full_ckpt["positions_seen"])
        self.assertAlmostEqual(resumed_ckpt["metrics"]["lr"], full_ckpt["metrics"]["lr"], places=12)
        self.assertAlmostEqual(resumed_ckpt["metrics"]["pol_loss"], full_ckpt["metrics"]["pol_loss"], places=6)
        self.assertAlmostEqual(resumed_ckpt["metrics"]["wdl_loss"], full_ckpt["metrics"]["wdl_loss"], places=6)
        self.assertEqual(resumed_ckpt["metrics"]["top1"], full_ckpt["metrics"]["top1"])

        for k, v_full in full_ckpt["model"].items():
            v_res = resumed_ckpt["model"][k]
            self.assertTrue(
                torch.allclose(v_full, v_res, atol=1e-5, rtol=1e-5),
                msg=f"Model parameter mismatch after resume: {k} (max_diff={(v_full - v_res).abs().max().item()})",
            )
        for k, v_full in full_ckpt["ema"].items():
            v_res = resumed_ckpt["ema"][k]
            self.assertTrue(
                torch.allclose(v_full, v_res, atol=1e-5, rtol=1e-5),
                msg=f"EMA parameter mismatch after resume: {k} (max_diff={(v_full - v_res).abs().max().item()})",
            )
        full_opt_state = full_ckpt["optimizer"]["state"]
        res_opt_state = resumed_ckpt["optimizer"]["state"]
        self.assertEqual(set(full_opt_state.keys()), set(res_opt_state.keys()))
        for param_id, st_full in full_opt_state.items():
            st_res = res_opt_state[param_id]
            self.assertEqual(st_full["step"], st_res["step"])
            for field in ("exp_avg", "exp_avg_sq"):
                self.assertTrue(
                    torch.allclose(st_full[field], st_res[field], atol=1e-5, rtol=1e-5),
                    msg=f"Optimizer {field} mismatch for param {param_id}",
                )

        # 3. --init-from starts a fresh stage (step resets to 0 -> finishes at max_steps=2)
        ckpt_stage2 = os.path.join(self.tmpdir, "ckpt_stage2")
        r_init = self._run_train([
            "--ckpt-dir", ckpt_stage2,
            "--stage-name", "stage2",
            "--init-from", mid_ckpt_path,
            "--max-steps", "2",
            "--eval-every", "2",
        ])
        self.assertEqual(r_init.returncode, 0, msg=f"stderr:\n{r_init.stderr}\nstdout:\n{r_init.stdout}")
        s2_ckpt = torch.load(os.path.join(ckpt_stage2, "stage2_latest.pt"), map_location="cpu", weights_only=False)
        self.assertEqual(s2_ckpt["step"], 2)
        self.assertEqual(s2_ckpt["positions_seen"], 8)

        # 4. --init-from and --resume are mutually exclusive
        r_both = self._run_train([
            "--ckpt-dir", ckpt_stage2,
            "--stage-name", "bad",
            "--init-from", mid_ckpt_path,
            "--resume", mid_ckpt_path,
            "--max-steps", "2",
        ])
        self.assertNotEqual(r_both.returncode, 0)
        self.assertIn("mutually exclusive", r_both.stderr)


if __name__ == "__main__":
    unittest.main()

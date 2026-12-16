"""Run ChessTransformer + Zephon 0.3.0 curriculum sweeps in parallel on Modal.

Usage:
  # Matched 30.72M-row sweep (prepare depth_source first)
  modal run --detach scripts/modal_train.py --action order --run-prefix matched01

  # 1. One-time: download 37M HF shards to a Modal Volume & convert to bucketed Parquet
  modal run scripts/modal_train.py --action prepare --recipes depth_source,phase

  # 2. Fan out curriculum A/B experiments in parallel on A100s (e.g. 30k steps ~ 30M pos, ~12-15 min)
  modal run scripts/modal_train.py --action sweep \
      --recipe depth_source \
      --curricula uniform,depth_2stage,depth_anneal,tactics_ramp \
      --max-steps 30000 --gpu A100

  # 3. Or do both in one command (great for a quick 5k-step smoke sweep first!)
  modal run scripts/modal_train.py --action both \
      --recipe depth_source \
      --curricula uniform,depth_anneal \
      --max-steps 5000 --eval-every 1000 --gpu L40S
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional

import modal

ORDER_ARMS = ("order_uniform", "order_forward", "order_reverse")
APP_NAME = "chess-transformer-zephon"
VOLUME_NAME = "chess-transformer-data"
VOL_MOUNT = "/vol"
REMOTE_REPO = "/root/repo"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "python-chess>=1.999",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.25.0",
        "zstandard>=0.23.0",
        "numpy>=1.26.0",
        "tqdm>=4.66.0",
        "requests>=2.31.0",
        "zephon[parquet]==0.3.0",
    )
    .env({"PYTHONPATH": REMOTE_REPO})
    .add_local_dir("chess_transformer", remote_path=f"{REMOTE_REPO}/chess_transformer")
    .add_local_dir("scripts", remote_path=f"{REMOTE_REPO}/scripts")
)


def _manifest_matches_request(
    pq_dir: str,
    recipe: str,
    expected_source_shards: List[str],
    rows_per_shard: int,
) -> Optional[Dict[str, Any]]:
    """Return existing manifest iff it matches the requested recipe, shards, and row counts."""
    manifest_path = os.path.join(pq_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        return None
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

    if manifest.get("recipe") != recipe:
        return None
    if manifest.get("rows_per_shard") != rows_per_shard:
        return None
    if manifest.get("source_shards") != sorted(expected_source_shards):
        return None

    from chess_transformer.zephon_loader import discover_parquet_buckets

    try:
        discover_parquet_buckets(pq_dir)
    except (FileNotFoundError, ValueError):
        return None

    return manifest


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    cpu=8,
    memory=16384,
    timeout=3600,
)
def prepare_dataset(
    recipes: List[str],
    max_eval_shards: int = 0,
    max_puzzle_shards: int = 0,
    rows_per_shard: int = 500_000,
    force_convert: bool = False,
) -> Dict[str, Any]:
    """Download shards from Hugging Face to /vol/raw and convert to /vol/parquet/<recipe>."""
    import shutil
    from huggingface_hub import HfApi, hf_hub_download

    sys.path.insert(0, REMOTE_REPO)
    from scripts.convert_to_parquet import convert_shards_to_parquet

    raw_dir = os.path.join(VOL_MOUNT, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    api = HfApi()
    repo_files = api.list_repo_files("azygod/chess-transformer-37m", repo_type="dataset")
    eval_shards = sorted(f for f in repo_files if f.startswith("shards/train_eval_") and f.endswith(".bin"))
    puzzle_shards = sorted(f for f in repo_files if f.startswith("shards/train_puzzle_") and f.endswith(".bin"))
    if max_eval_shards > 0:
        eval_shards = eval_shards[:max_eval_shards]
    if max_puzzle_shards > 0:
        puzzle_shards = puzzle_shards[:max_puzzle_shards]

    selected_train_shards = sorted(os.path.basename(f) for f in eval_shards + puzzle_shards)
    selected_train_paths = [os.path.join(raw_dir, fn) for fn in selected_train_shards]

    needed = ["shards/val_eval.bin", "shards/puzzles_test.jsonl"] + eval_shards + puzzle_shards
    downloaded = 0
    for remote_f in needed:
        dst = os.path.join(raw_dir, os.path.basename(remote_f))
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            continue
        src = hf_hub_download("azygod/chess-transformer-37m", filename=remote_f, repo_type="dataset")
        shutil.copy2(src, dst)
        downloaded += 1
        print(f"[prepare] Downloaded {os.path.basename(dst)} ({os.path.getsize(dst) / 1e6:.1f} MB)", flush=True)

    print(f"[prepare] Raw files ready in {raw_dir} ({downloaded} newly downloaded, {len(needed)} total)", flush=True)
    vol.commit()

    manifests: Dict[str, Any] = {}
    for recipe in recipes:
        pq_dir = os.path.join(VOL_MOUNT, "parquet", recipe)
        manifest_path = os.path.join(pq_dir, "manifest.json")
        if not force_convert:
            existing = _manifest_matches_request(
                pq_dir=pq_dir,
                recipe=recipe,
                expected_source_shards=selected_train_shards,
                rows_per_shard=rows_per_shard,
            )
            if existing is not None:
                print(f"[prepare] Skipping {recipe} (manifest matches at {manifest_path})", flush=True)
                manifests[recipe] = existing
                continue
            if os.path.exists(manifest_path):
                print(
                    f"[prepare] Reconverting {recipe} (existing manifest at {manifest_path} "
                    f"does not match requested shards/options)",
                    flush=True,
                )
        manifests[recipe] = convert_shards_to_parquet(
            data_dir=raw_dir,
            out_dir=pq_dir,
            recipe=recipe,
            shard_paths=selected_train_paths,
            rows_per_shard=rows_per_shard,
        )
        vol.commit()

    return manifests


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    gpu="A100",
    cpu=8,
    memory=32768,
    timeout=3600 * 6,
)
def train_curriculum(
    run_name: str,
    recipe: str,
    curriculum: str,
    max_steps: int = 30000,
    batch_size: int = 1024,
    chunk_size: int = 16384,
    lr: float = 1.5e-3,
    min_lr: float = 1.5e-4,
    warmup_steps: int = 1500,
    eval_every: int = 2500,
    log_every: int = 250,
    workers: int = 4,
    seed: int = 42,
    max_hours: float = 5.5,
    run_puzzle_eval: bool = True,
) -> Dict[str, Any]:
    """Train one ChessTransformer run with Zephon curriculum and evaluate on held-out puzzles."""
    vol.reload()
    raw_dir = os.path.join(VOL_MOUNT, "raw")
    pq_dir = os.path.join(VOL_MOUNT, "parquet", recipe)
    ckpt_dir = os.path.join(VOL_MOUNT, "runs", run_name)
    os.makedirs(ckpt_dir, exist_ok=curriculum not in ORDER_ARMS)

    cmd = [
        sys.executable,
        f"{REMOTE_REPO}/scripts/train.py",
        "--loader", "zephon",
        "--data-dir", raw_dir,
        "--parquet-dir", pq_dir,
        "--ckpt-dir", ckpt_dir,
        "--stage-name", run_name,
        "--curriculum", curriculum,
        "--batch-size", str(batch_size),
        "--chunk-size", str(chunk_size),
        "--lr", str(lr),
        "--min-lr", str(min_lr),
        "--warmup-steps", str(warmup_steps),
        "--max-steps", str(max_steps),
        "--max-hours", str(max_hours),
        "--eval-every", str(eval_every),
        "--log-every", str(log_every),
        "--workers", str(workers),
        "--seed", str(seed),
        "--device", "cuda",
    ]
    print(f"[{run_name}] Launching: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=REMOTE_REPO)

    history_path = os.path.join(ckpt_dir, f"history_{run_name}.jsonl")
    history: List[Dict[str, Any]] = []
    if os.path.exists(history_path):
        with open(history_path, "r", encoding="utf-8") as f:
            history = [json.loads(line) for line in f if line.strip()]

    summary: Dict[str, Any] = {
        "run_name": run_name,
        "recipe": recipe,
        "curriculum": curriculum,
        "seed": seed,
        "final_val": history[-1] if history else {},
        "best_top1": max((h.get("top1", 0.0) for h in history), default=0.0),
    }

    puzzles_path = os.path.join(raw_dir, "puzzles_test.jsonl")
    eval_ckpt = os.path.join(ckpt_dir, f"{run_name}_latest.pt")
    if run_puzzle_eval and os.path.exists(puzzles_path) and os.path.exists(eval_ckpt):
        import torch

        sys.path.insert(0, REMOTE_REPO)
        from chess_transformer.search import ChessEngine
        from scripts.benchmark import bench_puzzles

        ckpt_meta = torch.load(eval_ckpt, map_location="cpu", weights_only=False)
        evaluated_step = ckpt_meta.get("step")
        evaluated_positions = ckpt_meta.get("positions_seen")
        del ckpt_meta

        print(
            f"[{run_name}] Running held-out 6-bucket searchless puzzle eval on "
            f"{os.path.basename(eval_ckpt)} (step={evaluated_step})...",
            flush=True,
        )
        engine = ChessEngine.from_checkpoint(eval_ckpt, device="cuda", use_fp16=True)
        puzzle_res = bench_puzzles(
            engine,
            puzzles_path,
            per_bucket_searchless=200,
            per_bucket_mcts=0,
        )
        puzzle_res["checkpoint"] = os.path.basename(eval_ckpt)
        puzzle_res["evaluated_step"] = evaluated_step
        puzzle_res["evaluated_positions_seen"] = evaluated_positions
        puzzle_out = os.path.join(ckpt_dir, "puzzle_eval.json")
        with open(puzzle_out, "w", encoding="utf-8") as f:
            json.dump(puzzle_res, f, indent=2)
        summary["evaluated_checkpoint"] = os.path.basename(eval_ckpt)
        summary["evaluated_step"] = evaluated_step
        summary["puzzle_eval"] = puzzle_res

    vol.commit()
    return summary


def _print_summary_table(results: List[Dict[str, Any]]) -> None:
    print("\n=== Curriculum Sweep Summary ===")
    header = (
        f"{'Run':24s} | {'Curriculum':18s} | {'Top-1':>7s} | {'Top-3':>7s} | "
        f"{'Top-5':>7s} | {'WDL Acc':>7s} | {'Brier':>7s} | {'CP MAE':>7s} | {'Puzzles':>7s}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        v = r.get("final_val", {})
        puz = r.get("puzzle_eval", {}).get("searchless", {}).get("overall", {}).get("full_solve")
        puz_str = f"{puz * 100:6.2f}%" if isinstance(puz, (int, float)) else "    n/a"
        print(
            f"{r['run_name']:24s} | {r['curriculum']:18s} | "
            f"{v.get('top1', 0.0) * 100:6.2f}% | {v.get('top3', 0.0) * 100:6.2f}% | "
            f"{v.get('top5', 0.0) * 100:6.2f}% | {v.get('wdl_acc', 0.0) * 100:6.2f}% | "
            f"{v.get('win_brier', 0.0):7.4f} | {v.get('cp_mae', 0.0):7.1f} | {puz_str}"
        )


def verify_order_sweep(results):
    if len(results) != 3 or {r["curriculum"] for r in results} != set(ORDER_ARMS):
        raise ValueError("Expected exactly one run per order arm")
    reference = None
    for result in results:
        final = result["final_val"]
        audit = final.get("order_audit")
        if (not audit or final["step"] != 30000 or final["positions_seen"] != 30_720_000
                or sum(audit["counts"].values()) != 30_720_000):
            raise ValueError(f"Incomplete matched run: {result['run_name']}")
        if reference is not None and audit != reference:
            raise ValueError("Order arms consumed different training data")
        reference = audit
    print("Verified identical exposure:", json.dumps(reference, sort_keys=True))


@app.local_entrypoint()
def main(
    action: str = "both",
    recipe: str = "depth_source",
    recipes: str = "",
    curricula: str = "uniform,depth_2stage,depth_anneal",
    runs: str = "",
    run_prefix: str = "exp",
    gpu: str = "A100",
    max_steps: int = 30000,
    batch_size: int = 1024,
    chunk_size: int = 16384,
    lr: float = 1.5e-3,
    min_lr: float = 1.5e-4,
    warmup_steps: int = 1500,
    eval_every: int = 2500,
    seed: int = 42,
    max_eval_shards: int = 0,
    max_puzzle_shards: int = 0,
    force_convert: bool = False,
    run_puzzle_eval: bool = True,
) -> None:
    if action in ("prepare", "both"):
        recipe_list = [r.strip() for r in (recipes or recipe).split(",") if r.strip()]
        print(f"Preparing Modal volume '{VOLUME_NAME}' for recipes={recipe_list}...")
        manifests = prepare_dataset.remote(
            recipes=recipe_list,
            max_eval_shards=max_eval_shards,
            max_puzzle_shards=max_puzzle_shards,
            force_convert=force_convert,
        )
        print("Prepared manifests:", json.dumps(manifests, indent=2))

    if action in ("sweep", "both", "order"):
        if action == "order":
            if (batch_size, max_steps, chunk_size) != (1024, 30000, 16384) or runs or recipe != "depth_source":
                raise ValueError("Use depth_source, 30000 steps, batch 1024, chunk 16384 and no --runs")
            pairs = [("depth_source", arm) for arm in ORDER_ARMS]
        elif runs.strip():
            # Format: "recipe:curriculum,recipe:curriculum,..."
            pairs = []
            for spec in runs.split(","):
                spec = spec.strip()
                if not spec:
                    continue
                rec, cur = spec.split(":", 1)
                pairs.append((rec.strip(), cur.strip()))
        else:
            pairs = [(recipe, c.strip()) for c in curricula.split(",") if c.strip()]

        args_list = [
            (
                f"{run_prefix}_{curr}",
                rec,
                curr,
                max_steps,
                batch_size,
                chunk_size,
                lr,
                min_lr,
                warmup_steps,
                eval_every,
                250,
                8,
                seed,
                5.5,
                run_puzzle_eval,
            )
            for rec, curr in pairs
        ]
        print(f"Launching {len(args_list)} parallel Modal runs on {gpu}: {pairs}")
        runner = train_curriculum.with_options(gpu=gpu)
        results = list(runner.starmap(args_list))
        if action == "order":
            verify_order_sweep(results)
        _print_summary_table(results)

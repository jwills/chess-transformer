# Curriculum Learning for Chess with Zephon 0.3.0

This fork extends [azygoss/chess-transformer](https://github.com/azygoss/chess-transformer) with **[Zephon 0.3.0](https://github.com/datologyai/zephon)** to explore a simple question: **if you keep the model, optimizer, seed, and compute budget identical, how much does the *order* in which a chess transformer sees positions change how well it plays?**

---

## Why Curriculum Learning Matters in Chess

The 36.94M-position dataset (`azygod/chess-transformer-37m`) combines two very different kinds of chess data:

1. **30.01M Stockfish cloud evaluations** across a wide range of search depths. Shallow evaluations (`depth < 18`) are plentiful and teach basic piece coordination, while deep evaluations (`depth >= 24`) provide much cleaner move targets and sharper Win/Draw/Loss (WDL) probabilities.
2. **6.93M Lichess tactical puzzles**, which teach forcing multi-move calculation — *but* do not include Stockfish-calibrated value evaluations (they use synthetic centipawn labels like `450` or `10000`).

In the upstream repository, training handles this with a manual two-stage workflow: run a full training job on all shards, stop, and launch a second job filtered to `depth >= 24` evaluation shards only. That works, but it is rigid — testing a smooth annealing schedule, keeping a small floor of tactical puzzles late in training, or trying an entirely different difficulty axis (like endgames-to-openings) requires custom shard-filtering code.

With **Zephon 0.3.0**, you partition the dataset once into compressed Parquet buckets and express any curriculum declaratively as a `StepMixturePlan`.

---

## How the Pipeline Works

### 1. Bucket Once into Zstd Parquet
[`scripts/convert_to_parquet.py`](scripts/convert_to_parquet.py) converts the 80-byte binary `.bin` shards into zstd-compressed Parquet subdirectories at ~1–2M positions/second (~800 MB for all 37M positions, ~3.6× smaller than raw `.bin`). Each bucketing recipe partitions the data along a different chess axis:

| Recipe | Buckets | Intuition |
|---|---|---|
| `depth_source` | `eval_shallow` (`depth < 18`), `eval_mid` (`18–23`), `eval_deep` (`≥ 24`), `puzzles` | Progress from noisy/broad evals to high-depth Stockfish targets while controlling tactical puzzle exposure. |
| `phase` | `endgame` (`≤ 12` pieces), `middlegame` (`13–24`), `opening` (`≥ 25`), `puzzles` | Mirror how human players often study chess: master simpler, fewer-piece boards before crowded positions. |
| `clarity` | `eval_clear` (`\|cp\| ≥ 300` or single best move), `eval_subtle`, `puzzles` | Learn decisive, obvious moves first, then spend late capacity on close, nuanced positions. |
| `elo_depth` | Eval depth buckets + `puzzle_easy` (`< 1500`), `puzzle_mid` (`1500–2099`), `puzzle_hard` (`≥ 2100`) | Ramp puzzle difficulty by Lichess Elo alongside eval depth *(requires shards built with the updated [`scripts/prepare_data.py`](scripts/prepare_data.py))*. |
| `source` | `evals`, `puzzles` | Simple two-way split for testing eval vs. puzzle ratios. |

### 2. Declare the Curriculum as a Mixture Schedule
[`chess_transformer/zephon_loader.py`](chess_transformer/zephon_loader.py) wraps each bucket directory with `Dataset.from_path(..., fmt="parquet")` and feeds it into Zephon's `ScheduledMixtureWorkSource` (or `StaticMixtureWorkSource` for the uniform baseline).

For example, here is the winning `depth_anneal_puz15` curriculum — smoothly shifting from broad shallow/mid evals toward deep evals while holding a 15% puzzle floor through the end of training:

```python
StepMixturePlan(
    schedules={
        "eval_shallow": PiecewiseLinearSchedule([(0, 0.35), (s50, 0.10), (total_steps, 0.00)]),
        "eval_mid":     PiecewiseLinearSchedule([(0, 0.25), (s50, 0.25), (total_steps, 0.00)]),
        "eval_deep":    PiecewiseLinearSchedule([(0, 0.20), (s50, 0.45), (total_steps, 0.85)]),
        "puzzles":      PiecewiseLinearSchedule([(0, 0.20), (s50, 0.20), (total_steps, 0.15)]),
    },
    total_steps=total_steps,
    on_misaligned_breakpoint="split",
)
```

Under the hood, `ZephonChessLoader` uses parallel `.fetch()`, multi-process GIL isolation (`mtp_mode=True`), and in-worker NumPy collation to sustain ~11k positions/sec end-to-end on an A100, while saving deterministic `loader_state` inside every checkpoint.

---

## What We Found: 8-Run A100 Curriculum Sweep

To isolate the effect of data ordering, we ran **8 controlled experiments** on Modal A100s. Every run used the exact same 9.24M-parameter architecture, random seed (`42`), batch size (`1024`), optimizer (`AdamW`, cosine LR `1.5e-3 → 1.5e-4`), and compute budget (**30,000 steps = 30.72M positions**, ~45 minutes per run). Only the Zephon mixture schedule changed.

### The Story Across Two Rounds

1. **Round 1 exposed a sharp tradeoff between value accuracy and tactical skill.**
   Compared to the `uniform` baseline (52.36% Top-1, 71.33% puzzles), switching hard to 100% deep evals for the final 20% of training (`depth_2stage`) noticeably improved policy Top-1 (52.68%) and dramatically improved value calibration (83.87% WDL accuracy, 0.0140 Brier). *However*, dropping puzzles to 0% caused **tactical forgetting**: searchless puzzle solve rate fell nearly 4 points to 67.58%. Smoothly annealing with a 5% puzzle floor (`depth_anneal`) recovered half that loss (69.25%), pointing directly to Round 2.

2. **Round 2 solved tactical forgetting: smooth depth annealing + a 15% puzzle floor (`depth_anneal_puz15`) won Policy Top-1 & Top-5 without sacrificing tactics.**
   Keeping 15% puzzles through the end of a smooth depth anneal achieved the highest overall Policy Top-1 (**52.79%**, +0.43% over `uniform`) and Top-5 (**91.15%**) while scoring **71.00%** on held-out searchless puzzles — including the best scores of all 8 runs on `1500–1800` (**92.0%**) and `1800–2100` (**73.5%**). Notably, smooth annealing beat a hard 2-stage switch at the exact same 15% puzzle floor (`52.79% / 71.00%` vs `52.20% / 69.50%`), confirming that gradual transitions matter.

3. **Why value calibration still favored 0% late puzzles — and the clear next step.**
   `depth_2stage` (0% puzzles late) kept the best value head (**83.87% WDL Acc**, **0.0140 Brier**, **85.5 cp MAE**) because Lichess puzzle records carry synthetic value labels (`cp=450` or `10000`) rather than Stockfish-calibrated evaluations. When puzzles remain at 15% late in training, those synthetic labels nudge the value head off-calibration. **Masking value loss (`wdl_loss` and `cp_loss`) on puzzle rows (`source == 1`)** is a clean next experiment to combine `depth_anneal_puz15`'s policy and tactics with `depth_2stage`'s value head.

4. **Alternative difficulty axes shape distinct strengths.**
   Neither `phase_easy_to_hard` nor `clarity_easy_to_hard` beat `depth_anneal_puz15` on Top-1, but both showed clear signal: `clarity_easy_to_hard` lifted WDL accuracy to **82.86%** (+1.56% over `uniform`), and `phase_easy_to_hard` tied `uniform` for the top score on tough `2100–2400` puzzles (**48.5%**).

---

### Benchmark Tables

#### 1. Held-out Stockfish Validation (`val_eval.bin`, 30,000 positions) & Searchless Puzzles (`n=1,200`)

*Policy metrics (`Top-1/3/5`, `Pol CE`) measure agreement with Stockfish's best move; Value metrics (`WDL Acc`, `Brier`, `CP MAE`) measure how accurately the value head predicts game outcome and centipawn advantage; `Puzzles` measures full multi-move tactical solves with zero search.*

| Round | Curriculum | Recipe | Top-1 ↑ | Top-3 ↑ | Top-5 ↑ | Pol CE ↓ | WDL Acc ↑ | Brier ↓ | CP MAE ↓ | Puzzles ↑ | Raw Legal ↑ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 | `uniform` *(baseline)* | `depth_source` | 52.36% | **81.64%** | 91.01% | 1.4384 | 81.30% | 0.0176 | 89.5 | **71.33%** | 100.00% |
| R1 | `depth_2stage` *(0% puz late)* | `depth_source` | 52.68% | 81.47% | 91.14% | **1.4313** | **83.87%** | **0.0140** | **85.5** | 67.58% | 100.00% |
| R1 | `depth_anneal` *(5% puz late)* | `depth_source` | 52.56% | 81.49% | 90.92% | 1.4329 | 83.16% | 0.0148 | 86.0 | 69.25% | 100.00% |
| R1 | `tactics_ramp` *(5% puz late)* | `depth_source` | 52.42% | 81.48% | 90.79% | 1.4367 | 82.74% | 0.0153 | 86.9 | 69.83% | 100.00% |
| R2 | `depth_2stage_puz15` *(15% puz late)* | `depth_source` | 52.20% | 81.31% | 91.01% | 1.4397 | 81.95% | 0.0179 | 92.8 | 69.50% | 100.00% |
| R2 | **`depth_anneal_puz15`** *(15% puz late)* | `depth_source` | **52.79%** | 81.49% | **91.15%** | 1.4375 | 82.20% | 0.0173 | 90.6 | 71.00% | 100.00% |
| R2 | `phase_easy_to_hard` | `phase` | 52.17% | 81.04% | 90.68% | 1.4503 | 81.78% | 0.0160 | 87.6 | 69.25% | 100.00% |
| R2 | `clarity_easy_to_hard` | `clarity` | 52.37% | 81.22% | 90.97% | 1.4426 | 82.86% | 0.0174 | 87.5 | 68.58% | 100.00% |

#### 2. Held-out Lichess Tactical Puzzles by Elo Bucket (Searchless Full Solve, `n=200`/bucket)

| Curriculum | `<1200` | `1200–1500` | `1500–1800` | `1800–2100` | `2100–2400` | `2400+` | Overall |
|---|---:|---:|---:|---:|---:|---:|---:|
| `uniform` | **100.0%** | 94.5% | 90.0% | 71.0% | **48.5%** | **24.0%** | **71.3%** |
| `depth_2stage` | 98.0% | 92.0% | 87.5% | 67.0% | 41.5% | 19.5% | 67.6% |
| `depth_anneal` | **100.0%** | 95.5% | 87.5% | 69.5% | 42.0% | 21.0% | 69.2% |
| `tactics_ramp` | 99.5% | **96.5%** | 89.5% | 71.5% | 39.5% | 22.5% | 69.8% |
| `depth_2stage_puz15` | **100.0%** | 94.5% | 89.5% | 70.0% | 43.0% | 20.0% | 69.5% |
| **`depth_anneal_puz15`** | **100.0%** | **96.5%** | **92.0%** | **73.5%** | 41.0% | 23.0% | 71.0% |
| `phase_easy_to_hard` | **100.0%** | 94.0% | 87.0% | 65.0% | **48.5%** | 21.0% | 69.2% |
| `clarity_easy_to_hard` | **100.0%** | **96.5%** | 89.0% | 65.5% | 40.0% | 20.5% | 68.6% |

Raw training curves (`history_*.jsonl`) and puzzle evaluations (`puzzle_eval.json`) for all 8 runs are checked into [`results/zephon_depth_source_30k/`](results/zephon_depth_source_30k/) and [`results/zephon_round2_30k/`](results/zephon_round2_30k/).

---

## Try It Yourself

### Local Setup

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
```

Convert `.bin` shards (from `azygod/chess-transformer-37m` or [`scripts/prepare_data.py`](scripts/prepare_data.py)) into bucketed Parquet:

```bash
.venv/bin/python scripts/convert_to_parquet.py \
  --data-dir data \
  --out-dir data/parquet_depth \
  --recipe depth_source
```

Run a curriculum training job locally (supports `--device auto|cuda|mps|cpu`):

```bash
.venv/bin/python scripts/train.py \
  --loader zephon \
  --data-dir data \
  --parquet-dir data/parquet_depth \
  --curriculum depth_anneal_puz15 \
  --stage-name zephon_depth_anneal_puz15
```

### Parallel A/B Sweeps on Modal

To reproduce the multi-GPU sweep without downloading 37M positions to your laptop:

```bash
uv pip install --python .venv/bin/python modal
.venv/bin/modal setup

# 1. One-time: pull all 36.94M positions from Hugging Face onto a Modal Volume & convert to Parquet
.venv/bin/modal run scripts/modal_train.py \
  --action prepare \
  --recipes depth_source,phase,clarity

# 2. Fan out curricula in parallel on A100s (30k steps = 30.72M positions each, ~45 min)
.venv/bin/modal run --detach scripts/modal_train.py \
  --action sweep \
  --recipe depth_source \
  --curricula uniform,depth_2stage,depth_anneal,depth_anneal_puz15 \
  --run-prefix exp_a100 \
  --max-steps 30000 \
  --gpu A100

# 3. Pull results and print a side-by-side comparison table
.venv/bin/modal volume get chess-transformer-data runs ./modal_runs
.venv/bin/python scripts/compare_runs.py --runs-dir ./modal_runs
```

---

## Summary of Files Added & Updated

- [`chess_transformer/zephon_loader.py`](chess_transformer/zephon_loader.py) — `ZephonChessLoader` and 9 built-in curriculum presets (`uniform`, `depth_anneal`, `depth_anneal_puz15`, `depth_2stage`, `depth_2stage_puz15`, `tactics_ramp`, `phase_easy_to_hard`, `clarity_easy_to_hard`, `elo_ladder`).
- [`scripts/convert_to_parquet.py`](scripts/convert_to_parquet.py) — Vectorized `.bin` → bucketed zstd Parquet converter with 5 bucketing recipes.
- [`scripts/train.py`](scripts/train.py) — Adds `--loader zephon`, `--parquet-dir`, `--curriculum`, `--chunk-size`, `loader_state` checkpointing, and `--device auto|cuda|mps|cpu` portability while keeping the model, loss, optimizer, EMA, and validation loop identical.
- [`chess_transformer/dataset.py`](chess_transformer/dataset.py) & [`scripts/prepare_data.py`](scripts/prepare_data.py) — Backward-compatibly stores Lichess puzzle Elo `rating` (`uint16`) in 2 of the 4 unused padding bytes of `RECORD_DTYPE` and adds optional `--parquet-dir` / `--parquet-recipe` export.
- [`scripts/modal_train.py`](scripts/modal_train.py) — Modal Volume dataset prep, parallel GPU sweeps, and automatic 6-bucket held-out puzzle evaluation.
- [`scripts/compare_runs.py`](scripts/compare_runs.py) — Prints a side-by-side summary table from `history_*.jsonl` and `puzzle_eval.json`.

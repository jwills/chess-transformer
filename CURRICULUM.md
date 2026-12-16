# Curriculum Learning for Chess with Zephon 0.3.0

*Companion code and benchmark logs for the Datology blog post: **[Curriculum Learning for Chess with Zephon](https://www.datologyai.com/blog/zephon-curriculum)**.*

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
[`scripts/convert_to_parquet.py`](scripts/convert_to_parquet.py) converts the 80-byte binary `.bin` shards into zstd-compressed Parquet subdirectories at ~1–2M positions/second (~800 MB for all 37M positions, ~3.6× smaller than raw `.bin`), using atomic directory replacement and manifest row-count verification so stale shards can never silently contaminate a run. Each bucketing recipe partitions the data along a different chess axis:

| Recipe | Buckets | Intuition |
|---|---|---|
| `depth_source` | `eval_shallow` (`depth < 18`), `eval_mid` (`18–23`), `eval_deep` (`≥ 24`), `puzzles` | Progress from noisy/broad evals to high-depth Stockfish targets while controlling tactical puzzle exposure. |
| `phase` | `endgame` (`≤ 12` pieces), `middlegame` (`13–24`), `opening` (`≥ 25`), `puzzles` | Mirror how human players often study chess: master simpler, fewer-piece boards before crowded positions. |
| `clarity` | `eval_clear` (`\|cp\| ≥ 300` or single best move), `eval_subtle`, `puzzles` | Learn decisive, obvious moves first, then spend late capacity on close, nuanced positions. |
| `elo_depth` | Eval depth buckets + `puzzle_easy` (`< 1500`), `puzzle_mid` (`1500–2099`), `puzzle_hard` (`≥ 2100`) | Ramp puzzle difficulty by Lichess Elo alongside eval depth *(requires shards built with the updated [`scripts/prepare_data.py`](scripts/prepare_data.py))*. |
| `source` | `evals`, `puzzles` | Simple two-way split for testing eval vs. puzzle ratios. |

### 2. Declare the Curriculum as a Mixture Schedule
[`chess_transformer/zephon_loader.py`](chess_transformer/zephon_loader.py) wraps each bucket directory with `Dataset.from_path(..., fmt="parquet")` and feeds it into Zephon's `ScheduledMixtureWorkSource` (or `StaticMixtureWorkSource` for the uniform baseline).

For example, here is the `depth_anneal_puz15` curriculum — smoothly shifting from broad shallow/mid evals toward deep evals while holding a 15% puzzle floor through the end of training:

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

Under the hood, `ZephonChessLoader` uses parallel `.fetch()`, multi-process GIL isolation (`mtp_mode=True`), and in-worker NumPy collation to sustain ~11–12k positions/sec end-to-end on an A100, while saving deterministic `loader_state` inside every checkpoint.

---

## Part 1: Exploratory Mixture Sweeps (Rounds 1 & 2 — 8 Runs)

We started with **8 experiments** on Modal A100s comparing mixture schedules across three difficulty axes. Every run used the exact same 9.24M-parameter architecture, random seed (`42`), batch size (`1024`), optimizer (`AdamW`, cosine LR `1.5e-3 → 1.5e-4`), and compute budget (**30,000 steps = 30.72M positions**, ~45 minutes per run).

*Note on confounders:* In these exploratory runs, changing the schedule changed both **data ordering** and **cumulative bucket exposure** (six schedules requested more records than at least one bucket contained, so Zephon repeated rows). That motivated the strictly matched-exposure experiment in [Part 2](#part-2-isolating-pure-data-ordering-round-3--3-arm-matched-exposure-experiment) below.

### What Emerged Across Rounds 1 & 2

1. **Round 1 exposed a sharp tradeoff between value calibration and tactical skill.**
   Compared to the `uniform` baseline (52.36% Top-1, 71.33% puzzles), switching hard to 100% deep evals for the final 20% of training (`depth_2stage`) improved Policy Top-1 (52.68%) and dramatically improved value calibration (83.87% WDL accuracy, 0.0140 Brier). *However*, dropping puzzles to 0% caused **tactical forgetting**: searchless puzzle solve rate fell nearly 4 points to 67.58%. Smoothly annealing with a 5% puzzle floor (`depth_anneal`) recovered half that loss (69.25%), pointing directly to Round 2.

2. **Round 2 solved tactical forgetting: smooth depth annealing + a 15% puzzle floor (`depth_anneal_puz15`) won Policy Top-1 & Top-5 without sacrificing tactics.**
   Keeping 15% puzzles through the end of a smooth depth anneal achieved the highest overall Policy Top-1 (**52.79%**, +0.43% over `uniform`) and Top-5 (**91.15%**) while scoring **71.00%** on held-out searchless puzzles — including the best scores of all 8 runs on `1500–1800` (**92.0%**) and `1800–2100` (**73.5%**). Smooth annealing also outperformed a hard 2-stage switch at the same 15% puzzle floor (`52.79% / 71.00%` vs `52.20% / 69.50%`), though these runs alone cannot separate the transition shape from cumulative exposure.

3. **Why value calibration still favored 0% late puzzles — and the clear next step.**
   `depth_2stage` (0% puzzles late) kept the best value head (**83.87% WDL Acc**, **0.0140 Brier**, **85.5 cp MAE**) because Lichess puzzle records carry synthetic value labels (`cp=450` or `10000`) rather than Stockfish-calibrated evaluations. When puzzles remain at 15% late in training, those synthetic labels nudge the value head off-calibration. **Masking value loss (`wdl_loss` and `cp_loss`) on puzzle rows (`source == 1`)** is a clean next experiment to combine `depth_anneal_puz15`'s policy and tactics with `depth_2stage`'s value head.

4. **Alternative difficulty axes shape distinct strengths.**
   Neither `phase_easy_to_hard` nor `clarity_easy_to_hard` beat `depth_anneal_puz15` on Top-1, but both showed clear signal: `clarity_easy_to_hard` lifted WDL accuracy to **82.86%** (+1.56% over `uniform`), and `phase_easy_to_hard` tied `uniform` for the top score on tough `2100–2400` puzzles (**48.5%**).

### Round 1 & 2 Benchmark Tables

#### Held-out Stockfish Validation (`val_eval.bin`, 30,000 positions) & Searchless Puzzles (`n=1,200`)

*Policy metrics (`Top-1/3/5`, `Pol CE`) measure agreement with Stockfish's best move; Value metrics (`WDL Acc`, `Brier`, `CP MAE`) measure how accurately the value head predicts game outcome and centipawn advantage; `Puzzles` measures full multi-move tactical solves with zero search. Note: the checked-in R1/R2 puzzle evals below were run against `*_best.pt` (which coincided with step 30,000 for 7 of 8 runs; `depth_anneal` peaked at step 27,500 with 52.61% Top-1 vs 52.56% at step 30,000). `scripts/modal_train.py` now evaluates `*_latest.pt` and records `evaluated_step` in `puzzle_eval.json` for strict fixed-compute comparisons.*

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

#### Held-out Lichess Tactical Puzzles by Elo Bucket (Searchless Full Solve, `n=200`/bucket)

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

Raw training curves (`history_*.jsonl`) and puzzle evaluations (`puzzle_eval.json`) for Rounds 1 & 2 are checked into [`results/zephon_depth_source_30k/`](results/zephon_depth_source_30k/) and [`results/zephon_round2_30k/`](results/zephon_round2_30k/).

---

## Part 2: Isolating Pure Data Ordering (Round 3 — 3-Arm Matched-Exposure Experiment)

Rounds 1 and 2 left an important scientific question open: **did the *order* of positions actually matter, or were the gains just from upsampling `eval_deep`?**

To isolate pure ordering from cumulative exposure and row repetition, we built [`chess_transformer/order_experiment.py`](chess_transformer/order_experiment.py) and ran a strictly matched 3-arm sweep on Modal A100s (`--action order --run-prefix matched01`).

### Experimental Design
Every arm uses the exact same seed (`42`), initialization, optimizer, cosine LR schedule (`1.5e-3 → 1.5e-4`), validation schedule, and **30,000 batches of 1,024 records (30,720,000 total)**. Inside each bucket, Zephon traverses the same seeded shard permutation and takes the exact same prefix **without replacement** (`exhausted_policy="stop"`). Only the interleaving across steps changes:

| Arm | Mixture over time |
|---|---|
| `order_uniform` | Hold the natural corpus proportions constant (subject to integer chunk rounding). |
| `order_forward` | Linearly ramp `eval_deep` from ~5.5% to 85% while ending with 15% puzzles (seeing cleaner targets as LR decays). |
| `order_reverse` | Replay `order_forward`'s exact **chunk quotas** in reverse (seeing `eval_deep` early at high LR and finishing on shallow/mid evals). |

The planner allocates the 30.72M-row budget proportionally by largest remainder and rounds cumulative targets every 16 steps (`chunk_size=16384`). At delivery time, `OrderExperiment` checks every `(bucket, shard, row)` against a checkpointed bitmap and emits SHA-256 fingerprints of both the Parquet corpus and the exact set of selected rows. `verify_order_sweep()` rejects the sweep unless all three arms complete 30,000 steps with identical fingerprints. *(Note: distinct source rows can still encode the same chess board.)*

### Verified Exposure Fingerprint (Identical Across All 3 Arms)
- **`corpus_sha256`:** `a0799bc4564d8b8f30440356373caf09d909ab8a2232fd163c7f64ad36194a0f`
- **`rows_sha256`:** `ceb07b4e7a4b0cb46dbcc9d05b05d53ba1f034762f9efe11ba7c613eda8400a6`
- **Exact row counts per arm (`30,720,000` unique rows):** `eval_deep`: `13,900,757`, `eval_mid`: `9,421,941`, `eval_shallow`: `1,631,615`, `puzzles`: `5,765,687`

### Round 3 Results (All Evaluated on `*_latest.pt` at Step 30,000)

| Arm | Top-1 ↑ | Top-3 ↑ | Top-5 ↑ | Pol CE ↓ | WDL CE ↓ | WDL Acc ↑ | Brier ↓ | CP MAE ↓ | Puzzles ↑ | Raw Legal ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`order_forward`** | **52.49%** | 81.37% | 90.95% | **1.4375** | **0.7632** | **82.03%** | **0.0173** | 90.9 | **71.00%** | 100.00% |
| `order_uniform` | 52.41% | **81.51%** | **91.07%** | 1.4395 | 0.7645 | 81.18% | 0.0176 | **89.3** | 70.67% | 100.00% |
| `order_reverse` | 52.16% | 81.43% | 90.78% | 1.4495 | 0.7725 | 80.16% | 0.0191 | 90.8 | 70.92% | 100.00% |

#### Round 3 Puzzles by Elo Bucket (Searchless Full Solve, `n=200`/bucket)

| Arm | `<1200` | `1200–1500` | `1500–1800` | `1800–2100` | `2100–2400` | `2400+` | Overall |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`order_forward`** | **100.0%** | 95.5% | **90.0%** | 73.0% | 43.5% | **24.0%** | **71.0%** |
| `order_uniform` | **100.0%** | 96.0% | 89.5% | 72.5% | **44.5%** | 21.5% | 70.7% |
| `order_reverse` | **100.0%** | **97.0%** | **90.0%** | **74.0%** | 41.0% | 23.5% | 70.9% |

### Takeaways from the Matched-Exposure Test
- **Pure record ordering produces a clean monotonic effect (`forward > uniform > reverse`):**
  - **Policy Top-1:** `52.49%` vs `52.41%` vs `52.16%` (**+0.33%** forward over reverse)
  - **Policy CE:** `1.4375` vs `1.4395` vs `1.4495`
  - **Value calibration (WDL Acc / Brier):** `82.03% / 0.0173` vs `81.18% / 0.0176` vs `80.16% / 0.0191` (**+1.87%** WDL accuracy swing from reverse to forward)
  - **Searchless puzzles:** `order_forward` also finished first at **71.00%** with zero tactical forgetting.
- **Both ordering *and* exposure contribute:** Pure ordering accounts for a clean, reproducible gain (especially on value calibration as cleaner targets align with late cosine LR decay), while combining smooth annealing with upsampling `eval_deep` (as in Round 2's `depth_anneal_puz15` at **52.79%** Top-1) pushes policy accuracy further still.

Raw logs and SHA-256 `order_audit` records for all 3 matched arms are checked into [`results/zephon_order_matched_30k/`](results/zephon_order_matched_30k/).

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

Run a curriculum training job locally (supports `--device auto|cuda|mps|cpu`, deterministic continuation via `--resume`, and weight-only stage transfer via `--init-from`):

```bash
.venv/bin/python scripts/train.py \
  --loader zephon \
  --data-dir data \
  --parquet-dir data/parquet_depth \
  --curriculum depth_anneal_puz15 \
  --stage-name zephon_depth_anneal_puz15

# Resume deterministically from the latest checkpoint (restores model, EMA, optimizer, scaler, step/LR, RNG, and Zephon loader_state)
.venv/bin/python scripts/train.py \
  --loader zephon \
  --data-dir data \
  --parquet-dir data/parquet_depth \
  --curriculum depth_anneal_puz15 \
  --stage-name zephon_depth_anneal_puz15 \
  --resume checkpoints/zephon_depth_anneal_puz15_latest.pt
```

### Parallel Sweeps on Modal

To reproduce the multi-GPU sweeps without downloading 37M positions to your laptop:

```bash
uv pip install --python .venv/bin/python modal
.venv/bin/modal setup

# 1. One-time: pull all 36.94M positions from Hugging Face onto a Modal Volume & convert to Parquet
.venv/bin/modal run scripts/modal_train.py \
  --action prepare \
  --recipes depth_source,phase,clarity

# 2a. Run the 3-arm matched-exposure order experiment (use a fresh --run-prefix per sweep)
.venv/bin/modal run --detach scripts/modal_train.py \
  --action order \
  --run-prefix matched01

# 2b. Or fan out exploratory curricula in parallel on A100s (30k steps = 30.72M positions each, ~45 min)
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

- [`chess_transformer/zephon_loader.py`](chess_transformer/zephon_loader.py) — `ZephonChessLoader` with 12 built-in presets (9 exploratory curricula + 3 matched-exposure order arms), manifest row-count validation, and deterministic `loader_state` checkpointing.
- [`chess_transformer/order_experiment.py`](chess_transformer/order_experiment.py) — Exact cumulative `chunk_quotas()` planner and `OrderExperiment` bitmap/SHA-256 auditor for matched-exposure sweeps.
- [`scripts/convert_to_parquet.py`](scripts/convert_to_parquet.py) — Vectorized `.bin` → bucketed zstd Parquet converter with 5 bucketing recipes and atomic directory replacement.
- [`scripts/train.py`](scripts/train.py) — Adds `--loader zephon`, `--parquet-dir`, `--curriculum`, `--chunk-size`, full deterministic `--resume` vs. weight-only `--init-from`, and `--device auto|cuda|mps|cpu` portability while keeping the model, loss, optimizer, EMA, and validation loop identical.
- [`chess_transformer/dataset.py`](chess_transformer/dataset.py) & [`scripts/prepare_data.py`](scripts/prepare_data.py) — Backward-compatibly stores Lichess puzzle Elo `rating` (`uint16`) in 2 of the 4 unused padding bytes of `RECORD_DTYPE` and adds optional `--parquet-dir` / `--parquet-recipe` export.
- [`scripts/modal_train.py`](scripts/modal_train.py) — Modal Volume dataset prep, parallel GPU sweeps (`--action sweep` and `--action order` with `verify_order_sweep`), and automatic 6-bucket held-out puzzle evaluation on `*_latest.pt`.
- [`scripts/compare_runs.py`](scripts/compare_runs.py) — Prints a side-by-side summary table from `history_*.jsonl` and `puzzle_eval.json`.
- [`tests/`](tests/) — Unit and end-to-end tests covering matched-exposure row identity, deterministic Zephon checkpoint resume, and stale-shard protection.

# ChessTransformer (9.24M)

> **Zephon Curriculum Fork:** This fork adds [Zephon 0.3.0](https://github.com/datologyai/zephon) Parquet data loading, declarative `StepMixturePlan` / `ScheduledMixtureWorkSource` curriculum schedules, and parallel Modal A100 A/B sweeps. See **[CURRICULUM.md](CURRICULUM.md)** and the **[Datology blog post](https://www.datologyai.com/blog/zephon-curriculum)** for architecture, recipes, and benchmark results.

<p align="center">
  <a href="https://huggingface.co/azygod/chess-transformer-9m"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow" alt="Hugging Face Model"></a>
  <a href="https://huggingface.co/datasets/azygod/chess-transformer-37m"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset%20(37M)-blue" alt="Hugging Face Dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Params-9.24M-informational" alt="9.24M Parameters">
  <img src="https://img.shields.io/badge/Searchless-2000%20Elo%20(SF19)-orange" alt="Searchless 2000 Elo vs Stockfish 19">
  <img src="https://img.shields.io/badge/MCTS--400-2695%20Elo%20(SF19)-red" alt="MCTS-400 2695 Elo vs Stockfish 19">
</p>

A compact **9.24M-parameter** dual-head 64-square Board Transformer for chess, trained from scratch on **[36.94M public Lichess positions](https://huggingface.co/datasets/azygod/chess-transformer-37m)** (30.01M Stockfish cloud evaluations + 6.93M tactical puzzles) in 7 hours on a single NVIDIA Tesla T4 (`73.62M` position-steps).

Engineered to excel at **both**:
- **Searchless (0-search / 1-ply) play:** **~2,000 ± 94 Elo** vs. Stockfish 19, **100.0% raw unmasked legal move rate**, **70.2%** full solve rate on held-out Lichess tactical puzzles.
- **PUCT MCTS (Policy + WDL Value):** **~2,405 ± 119 Elo** at 100 simulations and **~2,695 ± 136 Elo** at 400 simulations vs. Stockfish 19 (including 7 draws in 10 games vs. SF19-2800).

<p align="center">
  <img src="assets/web_ui.png" alt="ChessTransformer 9.2M Interactive Web UI" width="820">
</p>

## Annotated Match Showcase (Stockfish 19 Full-Strength Review)

**ChessTransformer-9.2M (MCTS-400) vs. Stockfish 19 (2600 Elo) — 1–0 (Checkmate in 68 moves)**  
Reviewed by **Stockfish 19 (full strength, depth 20)**: **94.0% accuracy** for ChessTransformer-9.2M (`3 !! Brilliant`, `45 ★ Best`, `8 ✓ Excellent`, `0 ?? Blunders`) vs. **92.2%** for Stockfish 19 (2600).

<p align="center">
  <a href="https://huggingface.co/azygod/chess-transformer-9m/resolve/main/assets/chesstransformer_win_vs_sf19_2600.mp4">
    <img src="assets/sf19_showcase_preview.png" alt="ChessTransformer-9.2M vs Stockfish 19 (2600 Elo) — Checkmate Win (Click to watch 60fps MP4)" width="820">
  </a>
  <br>
  <em>Click the preview above to watch the 60fps 1080p Stockfish 19 annotated match video (<a href="https://huggingface.co/azygod/chess-transformer-9m/resolve/main/assets/chesstransformer_win_vs_sf19_2600.mp4">direct MP4</a>).</em>
</p>

---

## Links

| Resource | Link | License |
|---|---|---|
| **Pretrained Weights (Hugging Face)** | [azygod/chess-transformer-9m](https://huggingface.co/azygod/chess-transformer-9m) | MIT |
| **36.94M Dataset (Hugging Face)** | [azygod/chess-transformer-37m](https://huggingface.co/datasets/azygod/chess-transformer-37m) | CC0-1.0 |
| **Source Code & Web UI (GitHub)** | [azygoss/chess-transformer](https://github.com/azygoss/chess-transformer) | MIT |

---

## Architecture

| Component | Specification |
|---|---|
| Total Parameters | `9,241,158` (**9.241M**) |
| Input Representation | Canonical side-to-move 64-square token sequence (`piece_emb[0..12]` + `square_emb[0..63]` + `castling_proj[4]` + branchless `ep_emb[0..8]`) |
| Backbone | 12-layer Pre-RMSNorm Transformer (`d_model=256`, `n_heads=8`, `d_ff=640` SwiGLU) |
| Attention & Position | 2D Rotary Position Embeddings (2D RoPE) over `(rank, file)`, QK-Norm, Fused SDPA |
| Policy Head | LC0 BT4-style Bilinear Attention Policy Head (`d_policy=128`) over all `1,858` canonical chess moves (including all 66 underpromotions) |
| Value Head | 4-query Attention-Pooled WDL `[Win, Draw, Loss]` head + auxiliary scalar `tanh(cp / 600)` centipawn head |

---

## Benchmarks

### 1. Held-out Validation Set (`30,000` leak-free Stockfish positions)
| Metric | Value |
|---|---:|
| Policy Top-1 Accuracy | **54.30%** |
| Policy Top-3 Accuracy | **83.01%** |
| Policy Top-5 Accuracy | **91.99%** |
| Policy Cross-Entropy | **1.3740** |
| Raw Unmasked Legal Move Rate | **100.00%** (`1,200 / 1,200`) |
| WDL Accuracy | **85.13%** |
| Win-Prob Brier Score | **0.0123** |
| Centipawn MAE (non-mate) | **80.2 cp** |

### 2. Stockfish 19 Match Tournament (Balanced White/Black, 12 Standard Openings)
| Mode | Pooled Elo Estimate (95% CI) | Match Results (`+W =D -L`) |
|---|---:|---|
| **Searchless (1-ply)** | **2,000 ± 94** | SF19-1320: `+19=1-0`, SF19-1500: `+16=4-0`, SF19-1700: `+14=4-2`, SF19-1900: `+9=8-3`, SF19-2100: `+6=6-8` |
| **MCTS (100 sims)** | **2,405 ± 119** | SF19-1500: `+20=0-0`, SF19-1800: `+17=1-2`, SF19-2100: `+14=5-1`, SF19-2400: `+10=5-5` |
| **MCTS (400 sims)** | **2,695 ± 136** | SF19-1800: `+10=0-0`, SF19-2100: `+8=2-0`, SF19-2400: `+6=4-0`, SF19-2600: `+6=3-1`, SF19-2800: `+0=7-3` |

*Note: Evaluated against official **Stockfish 19** (`sf_19`) with `UCI_LimitStrength=true` (20 balanced games/level for Searchless & MCTS-100; 10 balanced games/level for MCTS-400).*

### 3. Open-Source Neural Chess Models Arena (Balanced White/Black)
| Opponent (Organization) | Our Mode | Record (`+W =D -L`) | Score |
|---|---|---:|---:|
| **Maia-2 Rapid 2000** (Microsoft Research / UofT) | Searchless (1-ply) | `+9 =3 -0` | **87.5%** |
| **Maia-2 Rapid 2000** (Microsoft Research / UofT) | MCTS-200 | `+11 =0 -1` | **91.7%** |
| **Searchless Chess 9M** (Google DeepMind) | Searchless (1-ply) | `+0 =9 -3` | **37.5%** |
| **Searchless Chess 9M** (Google DeepMind) | MCTS-200 | `+0 =11 -1` | **45.8%** |
| **Searchless Chess 270M** (Google DeepMind, 30× larger) | Searchless (1-ply) | `+0 =5 -3` | **31.2%** |
| **Searchless Chess 270M** (Google DeepMind, 30× larger) | MCTS-200 | `+0 =4 -4` | **25.0%** |

### 4. Frontier LLM Arena — Claude 5.5 (Balanced White/Black, 6 Games Each)
Evaluated in **Searchless (0 search, single forward pass)** mode against Anthropic's Claude 5.5 family with `thinking={"type": "adaptive"}` and `effort="low"` across 3 standard openings (3 White + 3 Black per model, legal-move list provided in prompt):

| Opponent (Anthropic API) | Record (`+W =D -L`) | Score | Avg Length (Plies) | Illegal Attempts | Opponent Latency | Our Latency |
|---|---:|---:|---:|---:|---:|---:|
| **Claude Haiku 5.5** (`claude-haiku-5-5`) | **`+6 =0 -0`** (6 mates) | **100.0%** | 40.8 | 2 | 5,105 ms/move | 22.5 ms/move |
| **Claude Sonnet 5.5** (`claude-sonnet-5-5`) | **`+6 =0 -0`** (6 mates) | **100.0%** | 49.5 | 0 | 5,543 ms/move | 18.9 ms/move |
| **Claude Opus 5.5** (`claude-opus-5-5`) | **`+6 =0 -0`** (6 mates) | **100.0%** | 87.5 | 0 | 4,160 ms/move | 17.8 ms/move |
| **Total (18 games)** | **`+18 =0 -0`** (18 checkmates) | **100.0%** | 59.3 | **2** | ~4.9 s/move | ~19.7 ms/move |

### 5. Held-out Lichess Tactical Puzzles (6 Rating Buckets)
| Rating Bucket | Searchless Full Solve (`n=200`) | Searchless 1st Move | MCTS-100 Full Solve (`n=40`) | MCTS-100 1st Move |
|---|---:|---:|---:|---:|
| `< 1200` | 99.0% | 99.0% | 100.0% | 100.0% |
| `1200–1500` | 92.0% | 94.5% | 95.0% | 95.0% |
| `1500–1800` | 84.5% | 89.0% | 95.0% | 97.5% |
| `1800–2100` | 70.0% | 84.5% | 82.5% | 87.5% |
| `2100–2400` | 49.0% | 65.5% | 70.0% | 80.0% |
| `2400+` | 26.5% | 70.0% | 35.0% | 82.5% |
| **Overall** | **70.2%** | **83.8%** | **79.6%** | **90.4%** |

### 6. Inference Speed (Tesla T4 FP16)
| Batch / Mode | Latency | Throughput |
|---|---:|---:|
| Batch 1 (Searchless) | `15.46 ms` | `64.7 pos/s` |
| Batch 8 | `15.12 ms` | `529.3 pos/s` |
| Batch 64 | `23.07 ms` | `2,774.1 pos/s` |
| Batch 512 | `173.03 ms` | `2,959.0 pos/s` |
| MCTS (200 sims) | `466.2 ms/move` | — |

---

## Quick Start

### Install
```bash
git clone https://github.com/azygoss/chess-transformer.git
cd chess-transformer
pip install -r requirements.txt
```

### Run Pretrained Weights Directly from Hugging Face
```python
import chess
import torch
from huggingface_hub import hf_hub_download
from chess_transformer.search import ChessEngine

weights = hf_hub_download("azygod/chess-transformer-9m", "model.safetensors")
config = hf_hub_download("azygod/chess-transformer-9m", "config.json")

device = "cuda" if torch.cuda.is_available() else "cpu"
engine = ChessEngine.from_safetensors(weights, config, device=device, use_fp16=(device == "cuda"))

board = chess.Board()
board.push_san("e4")

print("Searchless:", engine.searchless(board).best_move.uci())
print("MCTS-200:  ", engine.mcts(board, num_simulations=200).best_move.uci())
```

### Play via Interactive Web UI
```bash
python web/server.py --checkpoint /path/to/model.safetensors --port 8080
```

### Play via UCI (Arena, CuteChess, Nibbler, Lichess Bot)
```bash
python -m chess_transformer.uci --checkpoint /path/to/model.safetensors --mode mcts --simulations 200
```

### Reproduce Training & Benchmarks
```bash
# 1. Prepare 36.94M dataset (or download pre-sharded from Hugging Face: azygod/chess-transformer-37m)
python scripts/prepare_data.py --eval-positions 30000000 --max-puzzles 3000000

# 2. Stage 1 training (5.5h) + Stage 2 high-depth annealing (1.5h)
python scripts/train.py --stage-name stage1 --max-hours 5.5 --batch-size 1024 --lr 1.5e-3
python scripts/train.py --stage-name stage2 --init-from checkpoints/stage1_best.pt --shard-prefix train_eval_ --min-depth 24 --max-hours 1.5 --lr 2e-4 --min-lr 1e-5

# 3. Full benchmark suite (validation, puzzles, Stockfish 19 Elo, latency)
python scripts/benchmark.py --checkpoint checkpoints/stage2_latest.pt
```

---

## Repository Structure

```text
chess-transformer/
├── chess_transformer/
│   ├── encoding.py       # Canonical board encoder, exact 1,858-move vocabulary, WDL conversion
│   ├── model.py          # 9.24M 12L 2D-RoPE Board Transformer + Bilinear Policy & WDL Value heads
│   ├── dataset.py        # 80-byte memory-mapped shard format & high-throughput ShardBatchStream
│   ├── search.py         # Searchless evaluator & GPU-batched PUCT MCTS with transposition cache
│   └── uci.py            # UCI protocol interface (Searchless + MCTS)
├── scripts/
│   ├── prepare_data.py   # Lichess eval + puzzle streaming downloader & shard builder
│   ├── train.py          # FP16 torch.compile training loop with fused AdamW + EMA
│   ├── benchmark.py      # Validation, 6-bucket puzzle suite, Stockfish 19 tournament, throughput
│   ├── publish_hf.py     # Model export & Hugging Face Model Card publisher
│   └── publish_hf_dataset.py # Dataset Parquet + shard exporter & HF Dataset Card publisher
├── web/
│   ├── server.py         # FastAPI backend (/api/info, /api/legal, /api/push, /api/move)
│   └── static/index.html # Interactive dark-mode board with WDL bar & candidate moves
├── results/              # Saved benchmark JSON & dataset summary
├── assets/web_ui.png     # Web UI preview screenshot
└── LICENSE               # MIT License
```

---

## Citation

```bibtex
@misc{chesstransformer9m2026,
  title  = {ChessTransformer-9.2M: A Compact Dual-Head Board Transformer for Searchless and MCTS Chess},
  author = {Berk (azygoss / azygod)},
  year   = {2026},
  url    = {https://github.com/azygoss/chess-transformer}
}
```

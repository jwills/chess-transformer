"""Stream & pack massive public Lichess datasets into compact 80-byte binary shards.

Sources:
  1. Lichess Stockfish Cloud Evaluations (https://database.lichess.org/lichess_db_eval.jsonl.zst)
     - High-depth Stockfish best moves, MultiPV 2nd best moves, and calibrated WDL targets.
     - Deterministic 0.1% FEN-hash holdout -> val_eval.bin (100% leak-free).
  2. Lichess Tactical Puzzles (https://database.lichess.org/lichess_db_puzzle.csv.zst)
     - ~4.5M+ tactical puzzles (~8-10M sharp tactical positions).
     - Deterministic holdout of 5,000 puzzles -> puzzles_test.jsonl for Elo-bucketed benchmarking.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import multiprocessing as mp
import os
import sys
import time
import zlib
from typing import List, Optional, Tuple

import chess
import numpy as np
import requests
import zstandard as zstd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_transformer.dataset import RECORD_DTYPE
from chess_transformer.encoding import cp_or_mate_to_wdl, encode_board, encode_fen, move_to_index, uci_to_index

EVAL_URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
PUZZLE_URL = "https://database.lichess.org/lichess_db_puzzle.csv.zst"


def _parse_eval_chunk(lines: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Worker function: parse a batch of JSONL lines from lichess_db_eval."""
    train_buf = np.empty(len(lines), dtype=RECORD_DTYPE)
    val_buf = np.empty(max(64, len(lines) // 100 + 64), dtype=RECORD_DTYPE)
    n_train = 0
    n_val = 0

    for line in lines:
        try:
            obj = json.loads(line)
            fen = obj["fen"]
            evals = obj.get("evals")
            if not evals:
                continue

            # Pick the deepest evaluation
            best_ev = evals[0]
            best_depth = best_ev.get("depth", 0)
            for ev in evals[1:]:
                d = ev.get("depth", 0)
                if d > best_depth:
                    best_ev = ev
                    best_depth = d

            if best_depth < 12:
                continue

            pvs = best_ev.get("pvs")
            if not pvs:
                continue

            pv0 = pvs[0]
            line0 = pv0.get("line", "")
            if not line0:
                continue
            sp = line0.find(" ")
            uci0 = line0 if sp == -1 else line0[:sp]
            if len(uci0) < 4:
                continue

            board_arr, meta, is_black = encode_fen(fen)
            m1 = uci_to_index(uci0, is_black)

            cp0 = pv0.get("cp")
            mate0 = pv0.get("mate")
            w, d_prob, _, cp_clamped = cp_or_mate_to_wdl(cp0, mate0, is_black)

            # Optional 2nd PV move for soft policy distillation
            m2 = 65535
            m2_w = 0
            if len(pvs) >= 2 and mate0 is None and cp0 is not None:
                pv1 = pvs[1]
                cp1 = pv1.get("cp")
                line1 = pv1.get("line", "")
                if cp1 is not None and line1:
                    sp1 = line1.find(" ")
                    uci1 = line1 if sp1 == -1 else line1[:sp1]
                    if len(uci1) >= 4:
                        # Score difference from side-to-move perspective (always >= 0)
                        s0 = -cp0 if is_black else cp0
                        s1 = -cp1 if is_black else cp1
                        gap = s0 - s1
                        if 0 <= gap <= 120:
                            m2_cand = uci_to_index(uci1, is_black)
                            if m2_cand != m1:
                                # Softmax-like relative weight for 2nd move (max ~0.40 when gap==0)
                                rel = math.exp(-gap / 45.0)
                                w2 = rel / (1.0 + rel) * 0.80  # in (0, 0.40]
                                m2 = m2_cand
                                m2_w = int(round(w2 * 255.0))

            # Deterministic 0.1% validation split by FEN hash
            is_val = (zlib.crc32(fen.encode("ascii")) % 1000) == 0

            if is_val:
                if n_val >= len(val_buf):
                    val_buf = np.resize(val_buf, len(val_buf) * 2)
                rec = val_buf[n_val]
                n_val += 1
            else:
                rec = train_buf[n_train]
                n_train += 1

            rec["board"] = board_arr
            rec["meta"] = meta
            rec["source"] = 0
            rec["move1"] = m1
            rec["move2"] = m2
            rec["move2_w"] = m2_w
            rec["depth"] = min(255, best_depth)
            rec["wdl_w"] = int(round(w * 255.0))
            rec["wdl_d"] = int(round(d_prob * 255.0))
            rec["cp"] = cp_clamped
            rec["rating"] = 0
            rec["pad"] = 0
        except Exception:
            continue

    return train_buf[:n_train].copy(), val_buf[:n_val].copy()


def _flush_shard(buf: np.ndarray, count: int, out_dir: str, prefix: str, shard_idx: int, rng: np.random.Generator) -> str:
    data = buf[:count]
    perm = rng.permutation(count)
    shuffled = data[perm]
    path = os.path.join(out_dir, f"{prefix}{shard_idx:04d}.bin")
    shuffled.tofile(path)
    return path


def build_puzzles(out_dir: str, max_puzzles: int, shard_size: int) -> Tuple[int, int]:
    """Download lichess_db_puzzle.csv.zst, hold out 5,000 test puzzles, pack training positions."""
    zst_path = os.path.join(out_dir, "lichess_db_puzzle.csv.zst")
    if not os.path.exists(zst_path):
        print(f"[puzzles] Downloading {PUZZLE_URL} ...", flush=True)
        t0 = time.time()
        with requests.get(PUZZLE_URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(zst_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        print(f"[puzzles] Downloaded in {time.time() - t0:.1f}s ({os.path.getsize(zst_path)/1e6:.1f} MB)", flush=True)

    test_path = os.path.join(out_dir, "puzzles_test.jsonl")
    rng = np.random.default_rng(12345)
    shard_buf = np.empty(shard_size, dtype=RECORD_DTYPE)
    shard_cnt = 0
    shard_idx = 0
    total_train_pos = 0
    total_test_puzzles = 0
    bucket_counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    max_per_bucket = 1000  # 6 Elo buckets * 1000 = 6000 held-out test puzzles!

    t0 = time.time()
    dctx = zstd.ZstdDecompressor()
    with open(zst_path, "rb") as fh, open(test_path, "w", encoding="utf-8") as tf:
        with dctx.stream_reader(fh, read_size=1024 * 1024) as reader:
            text = io.TextIOWrapper(reader, encoding="utf-8")
            csv_reader = csv.reader(text)
            header = next(csv_reader, None)

            for p_idx, row in enumerate(csv_reader):
                if max_puzzles > 0 and p_idx >= max_puzzles:
                    break
                if len(row) < 8:
                    continue
                pid, fen, moves_str, rating_str, _, _, _, themes = row[:8]
                moves = moves_str.split(" ")
                if len(moves) < 2:
                    continue
                try:
                    rating = int(rating_str)
                except ValueError:
                    continue

                # Deterministic test holdout stratified across 6 Elo buckets
                h = zlib.crc32(pid.encode("ascii")) % 500
                if h == 0:
                    if rating < 1200:
                        b = 0
                    elif rating < 1500:
                        b = 1
                    elif rating < 1800:
                        b = 2
                    elif rating < 2100:
                        b = 3
                    elif rating < 2400:
                        b = 4
                    else:
                        b = 5
                    if bucket_counts[b] < max_per_bucket:
                        tf.write(json.dumps({
                            "id": pid,
                            "fen": fen,
                            "moves": moves,
                            "rating": rating,
                            "themes": themes,
                        }) + "\n")
                        bucket_counts[b] += 1
                        total_test_puzzles += 1
                    continue  # Never put held-out hash bucket into training!

                # Extract tactical positions from training puzzle
                try:
                    board = chess.Board(fen)
                    board.push_uci(moves[0])  # Opponent's setup move
                    is_mate = "mate" in themes
                    wdl_w = 255 if is_mate else 245
                    wdl_d = 0 if is_mate else 8
                    cp_val = 10000 if is_mate else 450

                    # Extract moves[1], moves[3], moves[5], ... (solver's winning tactical moves)
                    for step in range(1, len(moves), 2):
                        mv = chess.Move.from_uci(moves[step])
                        if mv not in board.legal_moves:
                            break
                        b_arr, meta = encode_board(board)
                        m_idx = move_to_index(mv, board.turn)

                        rec = shard_buf[shard_cnt]
                        rec["board"] = b_arr
                        rec["meta"] = meta
                        rec["source"] = 1
                        rec["move1"] = m_idx
                        rec["move2"] = 65535
                        rec["move2_w"] = 0
                        rec["depth"] = 255
                        rec["wdl_w"] = wdl_w
                        rec["wdl_d"] = wdl_d
                        rec["cp"] = cp_val
                        rec["rating"] = min(65535, max(0, rating))
                        rec["pad"] = 0
                        shard_cnt += 1
                        total_train_pos += 1

                        if shard_cnt == shard_size:
                            p = _flush_shard(shard_buf, shard_cnt, out_dir, "train_puzzle_", shard_idx, rng)
                            shard_idx += 1
                            shard_cnt = 0
                            print(f"[puzzles] Wrote {os.path.basename(p)} | total_pos={total_train_pos:,} ({time.time()-t0:.1f}s)", flush=True)

                        board.push(mv)
                        if step + 1 < len(moves):
                            opp_mv = chess.Move.from_uci(moves[step + 1])
                            if opp_mv not in board.legal_moves:
                                break
                            board.push(opp_mv)
                except Exception:
                    continue

    if shard_cnt > 0:
        p = _flush_shard(shard_buf, shard_cnt, out_dir, "train_puzzle_", shard_idx, rng)
        print(f"[puzzles] Wrote final {os.path.basename(p)} ({shard_cnt:,} pos)", flush=True)

    # Remove compressed archive to save disk
    try:
        os.remove(zst_path)
    except OSError:
        pass

    print(f"[puzzles] Done! train_pos={total_train_pos:,}, test_puzzles={total_test_puzzles:,}, buckets={bucket_counts} in {time.time()-t0:.1f}s", flush=True)
    return total_train_pos, total_test_puzzles


def build_evals(out_dir: str, target_positions: int, shard_size: int, num_workers: int) -> Tuple[int, int]:
    """Stream lichess_db_eval.jsonl.zst directly over HTTP and parse in parallel."""
    rng = np.random.default_rng(67890)
    shard_buf = np.empty(shard_size, dtype=RECORD_DTYPE)
    shard_cnt = 0
    shard_idx = 0
    val_chunks: List[np.ndarray] = []
    total_train = 0
    total_val = 0

    chunk_lines = 20000
    t0 = time.time()
    print(f"[evals] Streaming {EVAL_URL} -> target {target_positions:,} train positions ({num_workers} workers)...", flush=True)

    def _chunk_generator():
        batch: List[str] = []
        with requests.get(EVAL_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(r.raw, read_size=4 * 1024 * 1024) as reader:
                text = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
                for line in text:
                    batch.append(line)
                    if len(batch) >= chunk_lines:
                        yield batch
                        batch = []
                if batch:
                    yield batch

    with mp.Pool(processes=num_workers) as pool:
        for tr_arr, va_arr in pool.imap_unordered(_parse_eval_chunk, _chunk_generator(), chunksize=1):
            if len(va_arr) > 0:
                val_chunks.append(va_arr)
                total_val += len(va_arr)

            offset = 0
            n = len(tr_arr)
            while offset < n:
                space = shard_size - shard_cnt
                take = min(space, n - offset)
                shard_buf[shard_cnt : shard_cnt + take] = tr_arr[offset : offset + take]
                shard_cnt += take
                offset += take
                total_train += take

                if shard_cnt == shard_size:
                    p = _flush_shard(shard_buf, shard_cnt, out_dir, "train_eval_", shard_idx, rng)
                    shard_idx += 1
                    shard_cnt = 0
                    elapsed = time.time() - t0
                    rate = total_train / max(elapsed, 1e-3)
                    print(
                        f"[evals] Wrote {os.path.basename(p)} | total={total_train:,}/{target_positions:,} "
                        f"| val={total_val:,} | {rate:,.0f} pos/s ({elapsed:.0f}s)",
                        flush=True,
                    )

            if total_train >= target_positions:
                pool.terminate()
                break

    if shard_cnt > 0:
        p = _flush_shard(shard_buf, shard_cnt, out_dir, "train_eval_", shard_idx, rng)
        print(f"[evals] Wrote final {os.path.basename(p)} ({shard_cnt:,} pos)", flush=True)

    if val_chunks:
        val_all = np.concatenate(val_chunks, axis=0)
        val_path = os.path.join(out_dir, "val_eval.bin")
        val_all.tofile(val_path)
        print(f"[evals] Wrote val_eval.bin ({len(val_all):,} positions)", flush=True)

    print(f"[evals] Done! train={total_train:,}, val={total_val:,} in {time.time()-t0:.1f}s", flush=True)
    return total_train, total_val


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="/home/ubuntu/repos/chess-transformer/data")
    parser.add_argument("--eval-positions", type=int, default=25_000_000)
    parser.add_argument("--max-puzzles", type=int, default=3_000_000)
    parser.add_argument("--shard-size", type=int, default=1_000_000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-puzzles", action="store_true")
    parser.add_argument("--skip-evals", action="store_true")
    parser.add_argument(
        "--parquet-dir",
        type=str,
        default=None,
        help="Optional output directory to also write Zephon-ready bucketed Parquet shards.",
    )
    parser.add_argument(
        "--parquet-recipe",
        type=str,
        default="elo_depth",
        help="Bucketing recipe when --parquet-dir is set (default: elo_depth).",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    meta = {}

    if not args.skip_puzzles:
        p_tr, p_te = build_puzzles(args.out_dir, args.max_puzzles, args.shard_size)
        meta["puzzle_train_positions"] = p_tr
        meta["puzzle_test_count"] = p_te

    if not args.skip_evals:
        e_tr, e_va = build_evals(args.out_dir, args.eval_positions, args.shard_size, args.workers)
        meta["eval_train_positions"] = e_tr
        meta["eval_val_positions"] = e_va

    meta_path = os.path.join(args.out_dir, "dataset_summary.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[done] Summary saved to {meta_path}: {meta}", flush=True)

    if args.parquet_dir:
        from scripts.convert_to_parquet import convert_shards_to_parquet

        print(f"[parquet] Exporting bucketed Parquet ({args.parquet_recipe}) -> {args.parquet_dir}", flush=True)
        convert_shards_to_parquet(
            data_dir=args.out_dir,
            out_dir=args.parquet_dir,
            recipe=args.parquet_recipe,
        )


if __name__ == "__main__":
    main()

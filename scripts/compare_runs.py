"""Compare ChessTransformer training runs from history_*.jsonl and puzzle_eval.json files."""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Any, Dict, List


def load_runs(runs_dir: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for hpath in sorted(glob.glob(os.path.join(runs_dir, "**", "history_*.jsonl"), recursive=True)):
        run_dir = os.path.dirname(hpath)
        run_name = os.path.basename(hpath).removeprefix("history_").removesuffix(".jsonl")
        with open(hpath, "r", encoding="utf-8") as f:
            history = [json.loads(line) for line in f if line.strip()]
        if not history:
            continue
        last = history[-1]
        best_top1 = max(h.get("top1", 0.0) for h in history)
        puzzle_solve = None
        puz_path = os.path.join(run_dir, "puzzle_eval.json")
        if os.path.exists(puz_path):
            with open(puz_path, "r", encoding="utf-8") as pf:
                puz = json.load(pf)
            puzzle_solve = puz.get("searchless", {}).get("overall", {}).get("full_solve")
        rows.append({
            "run": run_name,
            "steps": last.get("step", 0),
            "pos_m": last.get("positions_seen", 0) / 1e6,
            "top1": last.get("top1", 0.0),
            "best_top1": best_top1,
            "top3": last.get("top3", 0.0),
            "top5": last.get("top5", 0.0),
            "wdl_acc": last.get("wdl_acc", 0.0),
            "brier": last.get("win_brier", 0.0),
            "cp_mae": last.get("cp_mae", 0.0),
            "puzzle_solve": puzzle_solve,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare training runs from history_*.jsonl logs.")
    parser.add_argument("--runs-dir", type=str, default="checkpoints", help="Directory containing run subdirs/logs.")
    args = parser.parse_args()

    rows = load_runs(args.runs_dir)
    if not rows:
        print(f"No history_*.jsonl files found under {args.runs_dir}")
        return

    header = (
        f"{'Run':24s} | {'Steps':>7s} | {'Pos(M)':>6s} | {'Top-1':>7s} | {'Best1':>7s} | "
        f"{'Top-5':>7s} | {'WDL Acc':>7s} | {'Brier':>7s} | {'CP MAE':>7s} | {'Puzzles':>7s}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        puz = f"{r['puzzle_solve'] * 100:6.2f}%" if isinstance(r["puzzle_solve"], (int, float)) else "    n/a"
        print(
            f"{r['run']:24s} | {r['steps']:7d} | {r['pos_m']:6.2f} | "
            f"{r['top1'] * 100:6.2f}% | {r['best_top1'] * 100:6.2f}% | "
            f"{r['top5'] * 100:6.2f}% | {r['wdl_acc'] * 100:6.2f}% | "
            f"{r['brier']:7.4f} | {r['cp_mae']:7.1f} | {puz}"
        )


if __name__ == "__main__":
    main()

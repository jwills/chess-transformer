"""High-throughput FP16 training for ChessTransformer (Stage 1 pretraining + Stage 2 annealing).

Features:
  - torch.compile(fullgraph=True) + FP16 GradScaler + fused AdamW (~3,200 pos/s on Tesla T4)
  - Soft MultiPV policy loss + WDL cross-entropy + auxiliary scalar tanh(cp/600) Huber loss
  - Exponential Moving Average (EMA) weights for stronger final policy & calibrated value
  - Periodic validation on leak-free held-out val_eval.bin (Top-1/3/5, WDL CE, Brier, CP MAE)
  - Wall-clock time budget (--max-hours) for clean stop & checkpointing
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chess_transformer.dataset import ShardBatchStream, ValidationShardDataset, list_shards
from chess_transformer.model import ChessTransformer, ChessTransformerConfig


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        # Ramp decay from 0.9 -> self.decay over first few thousand steps
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        for p_ema, p in zip(self.shadow.parameters(), model.parameters()):
            p_ema.lerp_(p.data, 1.0 - d)
        for b_ema, b in zip(self.shadow.buffers(), model.buffers()):
            b_ema.copy_(b)


def compute_loss(
    policy_logits: torch.Tensor,
    wdl_logits: torch.Tensor,
    cp_pred: torch.Tensor,
    move1: torch.Tensor,
    move2: torch.Tensor,
    move2_w: torch.Tensor,
    wdl_target: torch.Tensor,
    cp_target: torch.Tensor,
    wdl_weight: float = 1.0,
    cp_weight: float = 0.5,
):
    # Soft-target MultiPV policy cross-entropy
    log_probs = F.log_softmax(policy_logits.float(), dim=-1)
    nll1 = -log_probs.gather(1, move1.unsqueeze(1)).squeeze(1)

    has_m2 = (move2 < 1858) & (move2_w > 0)
    safe_m2 = torch.where(has_m2, move2, torch.zeros_like(move2))
    nll2 = -log_probs.gather(1, safe_m2.unsqueeze(1)).squeeze(1)
    w2 = torch.where(has_m2, move2_w, torch.zeros_like(move2_w))
    policy_loss = ((1.0 - w2) * nll1 + w2 * nll2).mean()

    # WDL cross-entropy (soft 3-class target [W, D, L])
    wdl_log_probs = F.log_softmax(wdl_logits.float(), dim=-1)
    wdl_loss = -(wdl_target.float() * wdl_log_probs).sum(dim=-1).mean()

    # Auxiliary scalar eval loss: tanh(cp / 600)
    cp_scaled = torch.tanh(cp_target.float() / 600.0)
    cp_loss = F.smooth_l1_loss(cp_pred.float(), cp_scaled)

    total = policy_loss + wdl_weight * wdl_loss + cp_weight * cp_loss
    return total, policy_loss.detach(), wdl_loss.detach(), cp_loss.detach()


def _amp_context(device: str):
    if device == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def _resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def evaluate_validation(
    model: nn.Module, val_ds: ValidationShardDataset, batch_size: int = 1024, device: str = "cuda"
) -> Dict[str, float]:
    model.eval()
    n = len(val_ds)
    top1 = 0
    top3 = 0
    top5 = 0
    pol_loss_sum = 0.0
    wdl_loss_sum = 0.0
    brier_sum = 0.0
    wdl_acc = 0
    cp_mae_sum = 0.0
    cp_cnt = 0

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        board, meta, move1, move2, move2_w, wdl_t, cp_t, _ = val_ds.get_batch(start, end)
        board = board.to(device, non_blocking=True)
        meta = meta.to(device, non_blocking=True)
        move1 = move1.to(device, non_blocking=True)
        move2 = move2.to(device, non_blocking=True)
        move2_w = move2_w.to(device, non_blocking=True)
        wdl_t = wdl_t.to(device, non_blocking=True)
        cp_t = cp_t.to(device, non_blocking=True)

        with _amp_context(device):
            p_logits, w_logits, cp_pred = model(board, meta)

        bs = board.size(0)
        _, p_l, w_l, _ = compute_loss(p_logits, w_logits, cp_pred, move1, move2, move2_w, wdl_t, cp_t)
        pol_loss_sum += p_l.item() * bs
        wdl_loss_sum += w_l.item() * bs

        # Policy Top-1 / Top-3 / Top-5
        top5_idx = p_logits.topk(5, dim=-1).indices
        m1_col = move1.unsqueeze(1)
        top1 += (top5_idx[:, :1] == m1_col).any(dim=-1).sum().item()
        top3 += (top5_idx[:, :3] == m1_col).any(dim=-1).sum().item()
        top5 += (top5_idx == m1_col).any(dim=-1).sum().item()

        # Value metrics
        w_probs = F.softmax(w_logits.float(), dim=-1)
        pred_exp = w_probs[:, 0] + 0.5 * w_probs[:, 1]
        true_exp = wdl_t[:, 0] + 0.5 * wdl_t[:, 1]
        brier_sum += ((pred_exp - true_exp) ** 2).sum().item()
        wdl_acc += (w_probs.argmax(dim=-1) == wdl_t.argmax(dim=-1)).sum().item()

        # Centipawn MAE on non-mate positions (|cp| <= 2000)
        non_mate = cp_t.abs() <= 2000
        if non_mate.any():
            # Invert tanh(cp/600) safely
            pred_cp = 600.0 * torch.atanh(cp_pred[non_mate].float().clamp(-0.995, 0.995))
            cp_mae_sum += (pred_cp - cp_t[non_mate].float()).abs().sum().item()
            cp_cnt += non_mate.sum().item()

    return {
        "val_n": n,
        "pol_loss": pol_loss_sum / n,
        "wdl_loss": wdl_loss_sum / n,
        "top1": top1 / n,
        "top3": top3 / n,
        "top5": top5 / n,
        "wdl_acc": wdl_acc / n,
        "win_brier": brier_sum / n,
        "cp_mae": cp_mae_sum / max(1, cp_cnt),
    }


def _capture_rng_state(device: str) -> Dict:
    state: Dict = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if device == "cuda" and torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    elif device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "get_rng_state"):
        state["mps"] = torch.mps.get_rng_state()
    return state


def _restore_rng_state(rng_state: Optional[Dict], device: str) -> None:
    if not rng_state:
        return
    if rng_state.get("python") is not None:
        random.setstate(rng_state["python"])
    if rng_state.get("numpy") is not None:
        np.random.set_state(rng_state["numpy"])
    if rng_state.get("torch") is not None:
        torch_state = rng_state["torch"]
        if isinstance(torch_state, torch.Tensor):
            torch_state = torch_state.detach().cpu().to(torch.uint8)
        torch.set_rng_state(torch_state)
    if device == "cuda" and torch.cuda.is_available() and rng_state.get("cuda") is not None:
        cuda_states = [
            s.detach().cpu().to(torch.uint8) if isinstance(s, torch.Tensor) else s
            for s in rng_state["cuda"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)
    elif (
        device == "mps"
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "set_rng_state")
        and rng_state.get("mps") is not None
    ):
        mps_state = rng_state["mps"]
        if isinstance(mps_state, torch.Tensor):
            mps_state = mps_state.detach().cpu().to(torch.uint8)
        torch.mps.set_rng_state(mps_state)


def save_checkpoint(
    path: str,
    model: ChessTransformer,
    ema: ModelEMA,
    optimizer: torch.optim.Optimizer,
    step: int,
    positions_seen: int,
    metrics: Dict,
    loader_state: Optional[Dict] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    best_top1: Optional[float] = None,
    rng_state: Optional[Dict] = None,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    payload = {
        "config": model.config.to_dict(),
        "model": model.state_dict(),
        "ema": ema.shadow.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "positions_seen": positions_seen,
        "metrics": metrics,
    }
    if best_top1 is not None:
        payload["best_top1"] = best_top1
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()
    if rng_state is not None:
        payload["rng_state"] = rng_state
    if loader_state is not None:
        payload["loader_state"] = loader_state
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Initialize model weights (EMA if present) from a checkpoint and start a fresh training stage.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume training from a checkpoint (restores model, EMA, optimizer, scaler, step/LR, RNG, and Zephon loader state).",
    )
    parser.add_argument("--stage-name", type=str, default="stage1")
    parser.add_argument("--loader", type=str, default="memmap", choices=["memmap", "zephon"])
    parser.add_argument(
        "--parquet-dir",
        type=str,
        default=None,
        help="Bucketed Parquet directory for --loader zephon (defaults to <data-dir>/parquet).",
    )
    parser.add_argument(
        "--curriculum",
        type=str,
        default="depth_anneal",
        help="Zephon curriculum preset (uniform, depth_anneal, depth_anneal_puz15, depth_2stage, depth_2stage_puz15, tactics_ramp, phase_easy_to_hard, clarity_easy_to_hard, elo_ladder, order_uniform, order_forward, order_reverse).",
    )
    parser.add_argument("--chunk-size", type=int, default=16384, help="Zephon work-source chunk size.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--min-lr", type=float, default=1.5e-4)
    parser.add_argument("--warmup-steps", type=int, default=1500)
    parser.add_argument("--max-steps", type=int, default=65000)
    parser.add_argument("--max-hours", type=float, default=5.0)
    parser.add_argument("--min-depth", type=int, default=0)
    parser.add_argument("--shard-prefix", type=str, default="train_")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--eval-every", type=int, default=2500)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()
    if args.init_from and args.resume:
        parser.error("--init-from and --resume are mutually exclusive.")

    os.makedirs(args.ckpt_dir, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = _resolve_device(args.device)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    print(f"[{args.stage_name}] Using device={device}, loader={args.loader}", flush=True)

    val_path = os.path.join(args.data_dir, "val_eval.bin")
    assert os.path.exists(val_path), f"Missing {val_path}"
    val_ds = ValidationShardDataset(val_path, max_samples=30000)
    print(f"[{args.stage_name}] Loaded {len(val_ds):,} held-out validation positions", flush=True)

    cfg = ChessTransformerConfig(d_model=256, n_layers=12, n_heads=8, d_ff=640, d_policy=128)
    model = ChessTransformer(cfg).to(device)
    n_params = model.count_parameters()
    print(f"[{args.stage_name}] Model params: {n_params:,} ({n_params/1e6:.3f}M)", flush=True)
    assert 5_000_000 <= n_params <= 10_000_000

    resume_ckpt = None
    if args.init_from:
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        state = ckpt.get("ema", ckpt["model"])
        model.load_state_dict(state)
        print(
            f"[{args.stage_name}] Initialized weights from {args.init_from} "
            f"(prior step={ckpt.get('step')})",
            flush=True,
        )
    elif args.resume:
        resume_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt["model"])

    ema = ModelEMA(model, decay=args.ema_decay)

    # Separate weight decay: apply to 2D weights, skip norms/biases/embeddings
    decay_params, no_decay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "emb" in name or "norm" in name or "bias" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=(device == "cuda"),
    )
    use_scaler = device == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    use_compile = (not args.no_compile) and (device == "cuda")
    train_model = torch.compile(model, fullgraph=True) if use_compile else model

    zephon_loader = None
    if args.loader == "zephon":
        from chess_transformer.zephon_loader import ZephonChessLoader

        parquet_dir = args.parquet_dir or os.path.join(args.data_dir, "parquet")
        zephon_loader = ZephonChessLoader(
            parquet_dir=parquet_dir,
            batch_size=args.batch_size,
            total_steps=args.max_steps,
            curriculum=args.curriculum,
            seed=args.seed,
            chunk_size=args.chunk_size,
            workers=args.workers,
        )
        print(f"[{args.stage_name}] {zephon_loader.describe()}", flush=True)
        loader = zephon_loader
    else:
        shards = list_shards(args.data_dir, prefix=args.shard_prefix)
        assert len(shards) > 0, f"No training shards in {args.data_dir}"
        print(f"[{args.stage_name}] Found {len(shards)} train shards, val={val_path}", flush=True)
        stream = ShardBatchStream(
            shard_paths=shards,
            batch_size=args.batch_size,
            seed=args.seed,
            min_depth=args.min_depth,
            infinite=True,
        )
        loader = DataLoader(
            stream,
            batch_size=None,
            num_workers=args.workers,
            pin_memory=(device == "cuda"),
            prefetch_factor=4 if args.workers > 0 else None,
        )

    experiment = zephon_loader.experiment if zephon_loader is not None else None

    def get_lr(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * (step + 1) / max(1, args.warmup_steps)
        progress = min(1.0, (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))

    start_step = 0
    positions_seen = 0
    best_top1 = 0.0
    if resume_ckpt is not None:
        ema_state = resume_ckpt.get("ema", resume_ckpt["model"])
        ema.shadow.load_state_dict(ema_state)
        if resume_ckpt.get("optimizer") is not None:
            optimizer.load_state_dict(resume_ckpt["optimizer"])
        if scaler is not None and resume_ckpt.get("scaler") is not None:
            scaler.load_state_dict(resume_ckpt["scaler"])
        start_step = int(resume_ckpt.get("step", 0))
        positions_seen = int(resume_ckpt.get("positions_seen", start_step * args.batch_size))
        best_top1 = float(resume_ckpt.get("best_top1", resume_ckpt.get("metrics", {}).get("top1", 0.0)))
        if experiment and not resume_ckpt.get("loader_state"):
            raise ValueError("Matched runs require a checkpoint with row audit state")
        if zephon_loader is not None:
            if resume_ckpt.get("loader_state") is not None:
                zephon_loader.restore(resume_ckpt["loader_state"])
            else:
                print(
                    f"[{args.stage_name}] WARNING: checkpoint {args.resume} has no loader_state; "
                    "Zephon loader will start from step 0.",
                    flush=True,
                )
        _restore_rng_state(resume_ckpt.get("rng_state"), device)
        print(
            f"[{args.stage_name}] Resumed from {args.resume} at step={start_step} "
            f"(positions_seen={positions_seen:,}, best_top1={best_top1*100:.2f}%)",
            flush=True,
        )

    if start_step >= args.max_steps:
        print(
            f"[{args.stage_name}] Already at step={start_step} >= max_steps={args.max_steps}; nothing to do.",
            flush=True,
        )
        return

    t_start = time.time()
    max_secs = args.max_hours * 3600.0
    history: List[Dict] = []
    history_path = os.path.join(args.ckpt_dir, f"history_{args.stage_name}.jsonl")

    running_pol = 0.0
    running_wdl = 0.0
    running_cp = 0.0
    running_steps = 0
    t_log = time.time()

    train_model.train()
    for step, batch in enumerate(loader, start=start_step + 1):
        lr = get_lr(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        board, meta, move1, move2, move2_w, wdl_t, cp_t, _ = batch
        board = board.to(device, non_blocking=True)
        meta = meta.to(device, non_blocking=True)
        move1 = move1.to(device, non_blocking=True)
        move2 = move2.to(device, non_blocking=True)
        move2_w = move2_w.to(device, non_blocking=True)
        wdl_t = wdl_t.to(device, non_blocking=True)
        cp_t = cp_t.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with _amp_context(device):
            p_logits, w_logits, cp_pred = train_model(board, meta)
            loss, p_l, w_l, c_l = compute_loss(
                p_logits, w_logits, cp_pred, move1, move2, move2_w, wdl_t, cp_t
            )

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        ema.update(model, step)
        positions_seen += board.size(0)

        running_pol += p_l.item()
        running_wdl += w_l.item()
        running_cp += c_l.item()
        running_steps += 1

        if step % args.log_every == 0:
            now = time.time()
            dt = now - t_log
            pos_s = (running_steps * args.batch_size) / max(dt, 1e-6)
            elapsed_h = (now - t_start) / 3600.0
            print(
                f"[{args.stage_name}] step={step:6d}/{args.max_steps} | pos={positions_seen/1e6:6.2f}M "
                f"| pol={running_pol/running_steps:.4f} wdl={running_wdl/running_steps:.4f} cp={running_cp/running_steps:.4f} "
                f"| lr={lr:.2e} | {pos_s:6.0f} pos/s | {elapsed_h:.2f}h/{args.max_hours:.2f}h",
                flush=True,
            )
            running_pol = running_wdl = running_cp = 0.0
            running_steps = 0
            t_log = now

        elapsed = time.time() - t_start
        done = (step >= args.max_steps) or (elapsed >= max_secs)

        if (step % args.eval_every == 0) or done:
            val_metrics = evaluate_validation(ema.shadow, val_ds, batch_size=1024, device=device)
            val_metrics["step"] = step
            val_metrics["positions_seen"] = positions_seen
            val_metrics["elapsed_sec"] = round(elapsed, 1)
            val_metrics["lr"] = lr
            if experiment and step == args.max_steps:
                val_metrics["order_audit"] = experiment.report()
            history.append(val_metrics)
            with open(history_path, "a", encoding="utf-8") as hf:
                hf.write(json.dumps(val_metrics) + "\n")

            print(
                f"  >>> VAL step={step} ({positions_seen/1e6:.2f}M pos): "
                f"Top1={val_metrics['top1']*100:.2f}% Top3={val_metrics['top3']*100:.2f}% Top5={val_metrics['top5']*100:.2f}% | "
                f"PolCE={val_metrics['pol_loss']:.4f} WDL_CE={val_metrics['wdl_loss']:.4f} "
                f"WDL_Acc={val_metrics['wdl_acc']*100:.2f}% Brier={val_metrics['win_brier']:.4f} CP_MAE={val_metrics['cp_mae']:.1f}",
                flush=True,
            )

            is_new_best = val_metrics["top1"] >= best_top1
            if is_new_best:
                best_top1 = val_metrics["top1"]

            loader_state = zephon_loader.checkpoint() if zephon_loader is not None else None
            rng_state = _capture_rng_state(device)
            latest_path = os.path.join(args.ckpt_dir, f"{args.stage_name}_latest.pt")
            save_checkpoint(
                latest_path,
                model,
                ema,
                optimizer,
                step,
                positions_seen,
                val_metrics,
                loader_state=loader_state,
                scaler=scaler,
                best_top1=best_top1,
                rng_state=rng_state,
            )
            if is_new_best:
                best_path = os.path.join(args.ckpt_dir, f"{args.stage_name}_best.pt")
                save_checkpoint(
                    best_path,
                    model,
                    ema,
                    optimizer,
                    step,
                    positions_seen,
                    val_metrics,
                    loader_state=loader_state,
                    scaler=scaler,
                    best_top1=best_top1,
                    rng_state=rng_state,
                )
                print(f"  >>> Saved new best checkpoint ({best_top1*100:.2f}% Top-1) -> {best_path}", flush=True)

            train_model.train()

        if done:
            print(f"[{args.stage_name}] Finished at step={step}, elapsed={elapsed/3600:.2f}h, best_top1={best_top1*100:.2f}%", flush=True)
            break

    if experiment and positions_seen != args.max_steps * args.batch_size:
        raise RuntimeError(f"Order experiment incomplete after {positions_seen:,} positions")


if __name__ == "__main__":
    main()

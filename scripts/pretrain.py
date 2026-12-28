"""
Stage 1: Causal Language Model Pretraining from scratch.
Teaches Lolo English grammar, phrasing, facts, and world intuition before chat fine-tuning.

Features:
  - Mixed precision (bfloat16/float16) on CUDA for fast Kaggle T4/P100 training
  - AdamW with cosine learning-rate decay + linear warmup
  - Gradient accumulation & gradient clipping
  - Periodic validation loss + checkpoint saving

Example:
    python scripts/pretrain.py \
        --preset mini \
        --data data/pretrain_corpus.txt \
        --tokenizer artifacts/tokenizer.json \
        --out artifacts/pretrain_ckpt.pt \
        --steps 3000
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lolo.config import PRESETS
from lolo.dataset import PretrainDataset
from lolo.model import LoloTransformer
from lolo.tokenizer import LoloTokenizer


def get_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def evaluate(model: LoloTransformer, loader: DataLoader, device: torch.device, max_batches: int = 20) -> float:
    model.eval()
    losses = []
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss, _ = model(x, targets=y)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(1, len(losses))


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 pretraining for Lolo Mini-LLM")
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="mini")
    ap.add_argument("--data", required=True, help="UTF-8 plain text corpus for pretraining")
    ap.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    ap.add_argument("--out", default="artifacts/pretrain_ckpt.pt")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    # T4 has no native bf16; enable bf16 only on Ampere+ (compute capability >= 8)
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.get_device_capability()[0] >= 8)
        else torch.float16
    )

    tok = LoloTokenizer.load(args.tokenizer)
    cfg = PRESETS[args.preset]
    cfg.vocab_size = tok.vocab_size

    print(f"[Pretrain] Device: {device} | AMP: {use_amp} ({amp_dtype if use_amp else 'fp32'})")
    print(f"[Pretrain] Config: {args.preset} | vocab={cfg.vocab_size} | est_params={cfg.estimate_params():,}")

    text = Path(args.data).read_text(encoding="utf-8", errors="ignore")
    print(f"[Pretrain] Encoding {len(text):,} characters...")
    all_ids = np.array(tok.encode(text, allow_special=False), dtype=np.uint16)
    print(f"[Pretrain] Total tokens: {len(all_ids):,}")

    split = int(len(all_ids) * 0.95)
    train_ds = PretrainDataset(all_ids[:split], cfg.block_size)
    val_ds = PretrainDataset(all_ids[split:], cfg.block_size)
    if len(train_ds) < 1 or len(val_ds) < 1:
        raise ValueError("Corpus is too small for the chosen block_size. Add more text or use --preset toy.")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    model = LoloTransformer(cfg).to(device)
    print(f"[Pretrain] Actual trainable params: {model.count_parameters():,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    warmup_steps = max(20, int(args.steps * 0.05))
    min_lr = args.lr * 0.1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    train_iter = iter(train_loader)
    best_val = float("inf")
    t0 = time.time()

    model.train()
    for step in range(args.steps):
        lr = get_lr(step, args.steps, warmup_steps, args.lr, min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for _ in range(args.grad_accum):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss, _ = model(x, targets=y)
                loss = loss / args.grad_accum
            scaler.scale(loss).backward()
            running_loss += float(loss.item())

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if (step + 1) % 25 == 0 or step == 0:
            elapsed = time.time() - t0
            print(f"step {step + 1:>5}/{args.steps} | loss={running_loss:.4f} | lr={lr:.2e} | {elapsed:.1f}s")

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            val_loss = evaluate(model, val_loader, device)
            print(f"  --> [Eval] step {step + 1}: val_loss={val_loss:.4f} (best={best_val:.4f})")
            if val_loss < best_val:
                best_val = val_loss
                torch.save(
                    {
                        "config": cfg.to_dict(),
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                        "step": step + 1,
                        "val_loss": val_loss,
                    },
                    out_path,
                )
                print(f"  --> Saved best checkpoint to {out_path}")


if __name__ == "__main__":
    main()

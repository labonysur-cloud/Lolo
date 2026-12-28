"""
Stage 2: Supervised Fine-Tuning (SFT) on Lolo / Labony Sur chat conversations.
Computes cross-entropy loss ONLY on `<|assistant|> ... <|end|>` tokens!

Example:
    python scripts/finetune.py \
        --init artifacts/pretrain_ckpt.pt \
        --data data/labony_sft.jsonl \
        --tokenizer artifacts/tokenizer.json \
        --out artifacts/lolo_sft_ckpt.pt \
        --epochs 6
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lolo.config import LoloConfig
from lolo.dataset import ChatSFTDataset
from lolo.model import LoloTransformer
from lolo.tokenizer import LoloTokenizer


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2 SFT chat fine-tuning for Lolo")
    ap.add_argument("--init", required=True, help="Path to Stage 1 pretrained checkpoint (.pt)")
    ap.add_argument("--data", default="data/labony_sft.jsonl", help="SFT JSONL file")
    ap.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    ap.add_argument("--out", default="artifacts/lolo_sft_ckpt.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.get_device_capability()[0] >= 8)
        else torch.float16
    )

    tok = LoloTokenizer.load(args.tokenizer)
    ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
    cfg = LoloConfig.from_dict(ckpt["config"])

    model = LoloTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model"])

    ds = ChatSFTDataset(args.data, tok, cfg.block_size)
    if len(ds) == 0:
        raise ValueError(f"No valid chat examples loaded from {args.data}")
    loader = DataLoader(ds, batch_size=min(args.batch_size, len(ds)), shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    print(f"[SFT] Loaded {len(ds)} chat samples | device={device} | epochs={args.epochs} | lr={args.lr}")

    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss, _ = model(x, targets=y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())

        avg = total_loss / max(1, len(loader))
        print(f"[SFT] Epoch {epoch:>2}/{args.epochs} | avg_loss={avg:.4f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg.to_dict(), "model": model.state_dict()}, out_path)
    print(f"[SFT] Saved fine-tuned Lolo model to {out_path}")


if __name__ == "__main__":
    main()

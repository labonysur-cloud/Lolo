"""
Interactive terminal chat with your scratch-built Lolo Mini-LLM!

Example:
    python scripts/chat_cli.py --checkpoint artifacts/lolo_sft_ckpt.pt --tokenizer artifacts/tokenizer.json
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lolo.config import LoloConfig
from lolo.generate import DEFAULT_SYSTEM_PROMPT, generate_reply_stream
from lolo.model import LoloTransformer
from lolo.tokenizer import LoloTokenizer


def main() -> None:
    ap = argparse.ArgumentParser(description="Chat with Lolo in the terminal")
    ap.add_argument("--checkpoint", default="artifacts/lolo_sft_ckpt.pt")
    ap.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=160)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = LoloTokenizer.load(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = LoloConfig.from_dict(ckpt["config"])

    model = LoloTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    print("=" * 60)
    print(f"  Lolo Mini-LLM Ready! ({model.count_parameters():,} params on {device})")
    print("  Type 'exit' to quit, 'reset' to clear conversation history.")
    print("=" * 60)

    history = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            print("Lolo: Bye! Come chat again soon.")
            break
        if user_text.lower() == "reset":
            history = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
            print("[History cleared]")
            continue

        history.append({"role": "user", "content": user_text})
        print("Lolo: ", end="", flush=True)
        reply_parts = []
        for chunk in generate_reply_stream(
            model,
            tok,
            history,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            device=device,
        ):
            print(chunk, end="", flush=True)
            reply_parts.append(chunk)
        print()
        history.append({"role": "assistant", "content": "".join(reply_parts).strip()})


if __name__ == "__main__":
    main()

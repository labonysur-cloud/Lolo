"""
Train Lolo's Byte-Level BPE Tokenizer from scratch.

Example:
    python scripts/train_tokenizer.py \
        --inputs data/labony_corpus.txt \
        --vocab-size 4096 \
        --out artifacts/tokenizer.json
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lolo.tokenizer import LoloTokenizer


def main() -> None:
    ap = argparse.ArgumentParser(description="Train scratch Byte-Level BPE tokenizer for Lolo")
    ap.add_argument("--inputs", nargs="+", required=True, help="One or more UTF-8 text files")
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--min-freq", type=int, default=2)
    ap.add_argument("--max-chars", type=int, default=2_000_000, help="Cap chars per file for fast BPE learning")
    ap.add_argument("--out", default="artifacts/tokenizer.json")
    args = ap.parse_args()

    texts = []
    for inp in args.inputs:
        p = Path(inp)
        if not p.exists():
            raise FileNotFoundError(f"Input file not found: {p}")
        content = p.read_text(encoding="utf-8", errors="ignore")[: args.max_chars]
        texts.append(content)

    tok = LoloTokenizer()
    tok.train(texts, vocab_size=args.vocab_size, min_pair_freq=args.min_freq, verbose=True)
    tok.save(args.out)

    # Quick round-trip sanity check (including English + Bangla + emoji)
    sample = "Hi! I'm Lolo ✨ আমি লাবণ্য শূরের মিনি এআই।"
    encoded = tok.encode(sample)
    decoded = tok.decode(encoded)
    assert decoded == sample, f"Round-trip failed: {decoded!r} != {sample!r}"
    print(f"[Sanity] Round-trip OK ({len(sample)} chars -> {len(encoded)} tokens): {sample}")


if __name__ == "__main__":
    main()

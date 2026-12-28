"""
Validate, inspect, and optionally extract plain text from Lolo's SFT dataset.
Usage:
    python data/build_dataset.py
"""

from __future__ import annotations

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
SFT_PATH = DATA_DIR / "labony_sft.jsonl"
PLAIN_OUT = DATA_DIR / "labony_corpus.txt"


def validate_sft(path: Path = SFT_PATH) -> int:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    corpus_parts = []
    valid = 0
    for i, line in enumerate(lines, start=1):
        rec = json.loads(line)
        assert "messages" in rec and isinstance(rec["messages"], list), f"Line {i}: missing messages list"
        roles = [m["role"] for m in rec["messages"]]
        assert "user" in roles and "assistant" in roles, f"Line {i}: needs user and assistant roles"
        for m in rec["messages"]:
            assert isinstance(m.get("content"), str) and m["content"].strip(), f"Line {i}: empty content"
            if m["role"] in ("user", "assistant"):
                corpus_parts.append(m["content"].strip())
        valid += 1

    PLAIN_OUT.write_text("\n".join(corpus_parts) + "\n", encoding="utf-8")
    print(f"[Dataset] Validated {valid} chat examples in {path.name}.")
    print(f"[Dataset] Wrote plain text corpus ({len(corpus_parts)} turns) to {PLAIN_OUT.name}.")
    return valid


if __name__ == "__main__":
    validate_sft()

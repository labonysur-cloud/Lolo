"""
Run the MIRAGE-inspired RAG-1 through RAG-6 ablation experiment locally!
Usage:
    python scripts/eval_rag.py
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lolo.sillyrag import SillyRAG
from lolo.sillyrag.eval import format_ablation_table, run_ablation


def main() -> None:
    rag = SillyRAG().load(
        ROOT / "data" / "knowledge_base.jsonl",
        ROOT / "data" / "triplets.jsonl",
    )
    print(
        f"[SillyRAG] Loaded {len(rag.docs)} docs | "
        f"{len(rag.chunks)} hierarchical chunks | "
        f"{len(rag.graph.triplets)} triplets\n"
    )
    rows = run_ablation(rag, ROOT / "data" / "eval_queries.jsonl")
    print(format_ablation_table(rows))


if __name__ == "__main__":
    main()

"""
Custom Portfolio Retrieval Evaluation Metrics & RAG-1..RAG-6 Ablation Runner.

Note: Metrics (Recall@K, Precision@K, MRR@K, nDCG@K) are inspired by MIRAGE
(NAACL 2025 Findings), evaluated on Labony's custom portfolio query set
(`data/eval_queries.jsonl`). This is NOT a reproduction of the official MIRAGE
Wikipedia benchmark.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Set

from .pipeline import SillyRAG


MODES = [
    ("rag1_bm25", "BM25 (Fixed/Section)"),
    ("rag2_tfidf", "TF-IDF (Fixed/Section)"),
    ("rag3_rrf", "RRF Hybrid (Section)"),
    ("rag4_hier", "Hierarchical + Entropy RRF"),
    ("rag5_hier_graph", "Hier + Graph RRF + Triplets"),
    ("rag6_adaptive", "Full Adaptive SillyRAG"),
]


def _dcg(retrieved: List[str], relevant: Set[str], k: int) -> float:
    score = 0.0
    for i, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in relevant:
            score += 1.0 / math.log2(i + 1)
    return score


def score_single(retrieved: List[str], relevant: Set[str], k: int = 5) -> Dict[str, float]:
    top3 = retrieved[:3]
    top = retrieved[:k]
    hits3 = sum(1 for d in top3 if d in relevant)
    hits = sum(1 for d in top if d in relevant)
    recall3 = hits3 / max(1, len(relevant))
    recall = hits / max(1, len(relevant))
    precision3 = hits3 / 3.0
    precision = hits / max(1, k)

    rr = 0.0
    for rank, d in enumerate(retrieved[:10], start=1):
        if d in relevant:
            rr = 1.0 / rank
            break

    dcg = _dcg(retrieved, relevant, k=10)
    ideal_hits = min(len(relevant), 10)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "recall@3": recall3,
        "precision@3": precision3,
        "recall@5": recall,
        "precision@5": precision,
        "mrr@10": rr,
        "ndcg@10": ndcg,
    }


def run_ablation(
    rag: SillyRAG,
    eval_path: str | Path,
) -> List[Dict]:
    items = [
        json.loads(line)
        for line in Path(eval_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Separate retrieval queries (have relevant_ids) from sensitive/abstention guards
    retrieval_items = [it for it in items if it.get("relevant_ids")]
    rows: List[Dict] = []
    for mode_id, label in MODES:
        totals = {
            "recall@3": 0.0,
            "precision@3": 0.0,
            "recall@5": 0.0,
            "precision@5": 0.0,
            "mrr@10": 0.0,
            "ndcg@10": 0.0,
            "latency_ms": 0.0,
        }
        for item in retrieval_items:
            q = item["query"]
            rel = set(item["relevant_ids"])
            res = rag.retrieve_mode(q, mode=mode_id, top_k=10)
            m = score_single(res.doc_ids, rel, k=5)
            for k in ("recall@3", "precision@3", "recall@5", "precision@5", "mrr@10", "ndcg@10"):
                totals[k] += m[k]
            totals["latency_ms"] += res.latency_ms
        n = max(1, len(retrieval_items))
        rows.append(
            {
                "mode": mode_id,
                "label": label,
                "n_queries": len(retrieval_items),
                "recall@3": round(totals["recall@3"] / n, 4),
                "precision@3": round(totals["precision@3"] / n, 4),
                "recall@5": round(totals["recall@5"] / n, 4),
                "precision@5": round(totals["precision@5"] / n, 4),
                "mrr@10": round(totals["mrr@10"] / n, 4),
                "ndcg@10": round(totals["ndcg@10"] / n, 4),
                "latency_ms": round(totals["latency_ms"] / n, 3),
            }
        )
    return rows


def format_ablation_table(rows: List[Dict]) -> str:
    header = f"{'Experiment':<28} {'R@3':>6} {'P@3':>6} {'R@5':>6} {'P@5':>6} {'MRR@10':>8} {'nDCG@10':>8} {'Lat(ms)':>8}"
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"{r['label']:<28} {r['recall@3']:>6.3f} {r['precision@3']:>6.3f} "
            f"{r['recall@5']:>6.3f} {r['precision@5']:>6.3f} "
            f"{r['mrr@10']:>8.3f} {r['ndcg@10']:>8.3f} {r['latency_ms']:>8.3f}"
        )
    return "\n".join(lines)

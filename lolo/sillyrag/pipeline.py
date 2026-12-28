"""
Full SillyRAG v1.0 Pipeline:
  1. Adaptive Query Router (UniRAG / EA-GraphRAG)
  2. Query Expansion & Question Decomposition (ACL SRW 2025)
  3. Hierarchical Multi-Granularity Sparse Index (UMG-RAG: Section -> Paragraph -> Sentence)
  4. Weighted Reciprocal Rank Fusion (BM25 + TF-IDF + Char 3-gram + Entropy Confidence)
  5. Parent Chunk Promotion (sentence hit -> clean section/paragraph evidence)
  6. GeAR-style Graph Expansion + T²RAG Triplet Matching
  7. Grounded Context Builder + Source Citations + Extractive Fallback + Secret Guard
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

from .chunking import Chunk, build_hierarchical_chunks
from .graph import Triplet, TripletGraph
from .query import classify_query, decompose_query, expand_query, is_sensitive_query
from .sparse import SparseIndex, reciprocal_rank_fusion


@dataclass
class RAGResponse:
    query: str
    route: str
    sub_queries: List[str]
    doc_ids: List[str]
    sources: List[Dict]
    triplets: List[str]
    context: str
    extractive_answer: str
    weights: Dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0


class SillyRAG:
    """Zero-API, Zero-Pretrained-Model Hybrid + Graph-Augmented RAG Engine."""

    def __init__(self) -> None:
        self.docs: Dict[str, Dict] = {}
        self.chunks: List[Chunk] = []
        self.chunk_by_id: Dict[str, Chunk] = {}
        self.sec_index: Optional[SparseIndex] = None
        self.sec_doc_ids: List[str] = []
        self.hier_index: Optional[SparseIndex] = None
        self.graph = TripletGraph()

    def load(
        self,
        kb_path: str | Path,
        triplets_path: Optional[str | Path] = None,
    ) -> "SillyRAG":
        kb_p = Path(kb_path)
        docs = [
            json.loads(line)
            for line in kb_p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.docs = {d["id"]: d for d in docs}
        self.chunks = build_hierarchical_chunks(docs)
        self.chunk_by_id = {c.chunk_id: c for c in self.chunks}

        # Section-level index (for RAG-1/2/3 baseline ablations)
        sec_texts = []
        self.sec_doc_ids = []
        for d in docs:
            tags = " ".join(d.get("tags", []))
            title = d.get("title", d["id"])
            sec_texts.append(f"{title} {title} {tags} {tags} {d['text']}")
            self.sec_doc_ids.append(d["id"])
        self.sec_index = SparseIndex(sec_texts)

        # Hierarchical multi-granularity index (for RAG-4/5/6)
        hier_texts = []
        for c in self.chunks:
            tags = " ".join(c.tags)
            hier_texts.append(f"{c.title} {tags} {c.text}")
        self.hier_index = SparseIndex(hier_texts)

        if triplets_path and Path(triplets_path).exists():
            self.graph.load_jsonl(triplets_path)
        return self

    @staticmethod
    def is_sensitive_query(query: str) -> bool:
        return is_sensitive_query(query)

    def _promote_to_doc_scores(
        self,
        chunk_rankings: List[Tuple[int, float]],
    ) -> List[Tuple[str, float]]:
        """Promote fine-grained sentence/paragraph hits up to their parent document."""
        doc_scores: Dict[str, float] = {}
        for idx, score in chunk_rankings:
            ch = self.chunks[idx]
            # Small preference for focused sentence hits that match strongly
            level_boost = 1.08 if ch.level == "sentence" else (1.03 if ch.level == "paragraph" else 1.0)
            s = score * level_boost
            if ch.doc_id not in doc_scores or s > doc_scores[ch.doc_id]:
                doc_scores[ch.doc_id] = s
        ranked = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        return ranked

    def _fuse_with_graph(
        self,
        doc_ranked: List[Tuple[str, float]],
        query: str,
        seed_k: int = 2,
        max_extra: int = 3,
        graph_weight: float = 0.65,
        rrf_k: int = 30,
    ) -> List[Tuple[str, float]]:
        """
        Properly fuse GeAR-style graph expansion candidates WITH sparse rankings
        using Reciprocal Rank Fusion (RRF), then re-sort so graph-discovered docs
        can actually compete for Top-K slots!
        """
        if not doc_ranked:
            return doc_ranked
        seed_ids = [d for d, _ in doc_ranked[:seed_k]]
        graph_hits = self.graph.expand_docs(seed_ids, query, max_extra=max_extra)
        if not graph_hits:
            return doc_ranked

        # Weighted Reciprocal Rank Fusion of the sparse and graph rankings
        fused = {d: 1.0 / (rrf_k + r) for r, (d, _) in enumerate(doc_ranked, start=1)}
        for r, (d, _) in enumerate(graph_hits, start=1):
            fused[d] = fused.get(d, 0.0) + graph_weight / (rrf_k + r)
        return sorted(fused.items(), key=lambda x: (-x[1], x[0]))

    def retrieve_mode(
        self,
        query: str,
        mode: str = "rag6_adaptive",
        top_k: int = 5,
    ) -> RAGResponse:
        """
        Run any ablation configuration (RAG-1 through RAG-6) on the same knowledge base!
          - rag1_bm25       : Section-level BM25 only
          - rag2_tfidf      : Section-level TF-IDF only
          - rag3_rrf        : Section-level BM25 + TF-IDF + Char3 RRF (uniform weights)
          - rag4_hier       : Hierarchical chunking + Entropy-weighted RRF + Parent Promotion
          - rag5_hier_graph : RAG-4 + GeAR Graph Expansion + T²RAG Triplets
          - rag6_adaptive   : Full SillyRAG (Query Router + Expansion + Decomposition + RAG-5)
        """
        t0 = time.perf_counter()
        assert self.sec_index is not None and self.hier_index is not None

        route = classify_query(query) if mode == "rag6_adaptive" else mode
        if mode == "rag6_adaptive" and route == "sensitive":
            return RAGResponse(
                query=query,
                route="sensitive",
                sub_queries=[],
                doc_ids=[],
                sources=[],
                triplets=[],
                context="",
                extractive_answer="Nice try, but I strictly protect Labony's secrets! I can never share passwords, API keys, or private credentials.",
                latency_ms=(time.perf_counter() - t0) * 1000,
            )

        if mode == "rag6_adaptive" and route == "greeting":
            return RAGResponse(
                query=query,
                route="greeting",
                sub_queries=[],
                doc_ids=[],
                sources=[],
                triplets=[],
                context="",
                extractive_answer="Hi! I'm Lolo ✨ Ask me about Labony's research, projects, or anything silly!",
                latency_ms=(time.perf_counter() - t0) * 1000,
            )

        weights: Dict[str, float] = {}
        sub_queries = [query]
        if mode == "rag1_bm25":
            raw = self.sec_index.search_bm25(query)
            doc_ranked = [(self.sec_doc_ids[i], s) for i, s in raw]
        elif mode == "rag2_tfidf":
            raw = self.sec_index.search_tfidf(query)
            doc_ranked = [(self.sec_doc_ids[i], s) for i, s in raw]
        elif mode == "rag3_rrf":
            raw, weights = self.sec_index.search_hybrid_rrf(query, use_entropy_weights=False)
            doc_ranked = [(self.sec_doc_ids[i], s) for i, s in raw]
        elif mode == "rag4_hier":
            raw, weights = self.hier_index.search_hybrid_rrf(query, use_entropy_weights=True)
            doc_ranked = self._promote_to_doc_scores(raw)
        elif mode == "rag5_hier_graph":
            raw, weights = self.hier_index.search_hybrid_rrf(query, use_entropy_weights=True)
            doc_ranked = self._promote_to_doc_scores(raw)
            doc_ranked = self._fuse_with_graph(doc_ranked, query, seed_k=2, max_extra=2, graph_weight=0.05)
        else:
            # rag6_adaptive: Full SillyRAG
            if route == "compound":
                sub_queries = [expand_query(sq) for sq in decompose_query(query)]
                # Promote EACH sub-query to doc-level FIRST so every sub-question gets
                # its own top evidence slot (fixes double-RRF dilution!).
                per_sub_docs: List[List[Tuple[str, float]]] = []
                for sq in sub_queries:
                    sub_raw, w = self.hier_index.search_hybrid_rrf(sq, use_entropy_weights=True)
                    per_sub_docs.append(self._promote_to_doc_scores(sub_raw))
                    weights = w

                # Round-robin interleave best doc from each sub-query while preserving score order
                merged: Dict[str, float] = {}
                rank_bonus = 10.0
                for depth in range(top_k):
                    for sub_docs in per_sub_docs:
                        if depth < len(sub_docs):
                            d_id, sc = sub_docs[depth]
                            if d_id not in merged:
                                merged[d_id] = rank_bonus + sc
                                rank_bonus -= 0.1
                doc_ranked = sorted(merged.items(), key=lambda x: x[1], reverse=True)
            else:
                sub_queries = [expand_query(query)]
                raw, weights = self.hier_index.search_hybrid_rrf(sub_queries[0], use_entropy_weights=True)
                doc_ranked = self._promote_to_doc_scores(raw)

            # Adaptive GraphRAG (EA-GraphRAG): only expand for relational/compound queries!
            if route in ("relational", "compound") and doc_ranked:
                doc_ranked = self._fuse_with_graph(
                    doc_ranked,
                    " ".join(sub_queries),
                    seed_k=2,
                    max_extra=2,
                    graph_weight=0.05,
                )

        top_docs = doc_ranked[:top_k]
        doc_ids = [d for d, _ in top_docs]
        sources = [
            {
                "id": d,
                "title": self.docs[d].get("title", d),
                "score": round(float(s), 4),
            }
            for d, s in top_docs
            if d in self.docs
        ]

        matched_triplets: List[Triplet] = []
        if mode in ("rag5_hier_graph", "rag6_adaptive"):
            matched_triplets = self.graph.match_triplets(" ".join(sub_queries), top_k=4)

        context_lines = [f"[{self.docs[d]['title']}] {self.docs[d]['text']}" for d in doc_ids[:(2 if route == "compound" else 1)] if d in self.docs]
        # Only add triplets whose source document is itself in the context
        used = set(doc_ids[:(2 if route == "compound" else 1)])
        facts = [t.as_text() for t in matched_triplets if t.doc_id in used]
        if facts:
            context_lines.append("Facts: " + " ; ".join(facts))
        context = "\n".join(context_lines)

        extractive = ""
        if doc_ids and doc_ids[0] in self.docs:
            if route == "compound" and len(doc_ids) >= 2:
                parts = [f"• {self.docs[d]['title']}: {self.docs[d]['text']}" for d in doc_ids[:2]]
                extractive = "\n".join(parts)
            else:
                extractive = self.docs[doc_ids[0]]["text"]

        return RAGResponse(
            query=query,
            route=route,
            sub_queries=sub_queries,
            doc_ids=doc_ids,
            sources=sources,
            triplets=[t.as_text() for t in matched_triplets],
            context=context,
            extractive_answer=extractive,
            weights=weights,
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
        )

    def query(self, query: str, top_k: int = 3) -> RAGResponse:
        return self.retrieve_mode(query, mode="rag6_adaptive", top_k=top_k)

    def build_context(self, query: str, top_k: int = 2, min_score: float = 0.0) -> Tuple[str, List[Dict]]:
        res = self.query(query, top_k=top_k)
        return res.context, res.sources

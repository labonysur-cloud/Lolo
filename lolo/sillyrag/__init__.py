"""
SillyRAG v1.0 — A Lightweight, Pretrained-Model-Free Hybrid & Graph-Augmented RAG System.
100% From Scratch in Pure Python (zero APIs, zero pretrained embeddings).

Research-inspired components:
  - UMG-RAG (EMNLP 2026 sparse adaptation): Hierarchical chunking + entropy-aware confidence + parent promotion
  - RRF: Reciprocal Rank Fusion over BM25 + TF-IDF + Char 3-gram Cosine
  - GeAR (ACL 2025 Findings): BM25-seeded Graph Expansion over linked entities
  - T²RAG (ACL 2026 Findings): Subject-Relation-Object atomic triplets
  - UniRAG (ACL 2025) & EA-GraphRAG (2026): Adaptive Query Router (simple vs relational vs compound)
  - Question Decomposition (ACL SRW 2025): Rule-based sub-query splitting & aggregation
  - MIRAGE-style Evaluation: Recall@K, Precision@K, MRR@K, nDCG@K, latency
"""

from .pipeline import SillyRAG, RAGResponse

__all__ = ["SillyRAG", "RAGResponse"]

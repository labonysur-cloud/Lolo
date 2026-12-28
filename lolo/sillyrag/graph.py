"""
Lightweight Local Knowledge Graph + Triplets (GeAR + T²RAG inspired, zero NetworkX needed!).

Stores:
  1. Directed subject --[relation]--> object triplets from `data/triplets.jsonl`
  2. Entity -> linked `doc_id` adjacency map for 1-hop / 2-hop **GeAR-style graph expansion**
     seeded by BM25/RRF results!
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple

from .sparse import tokenize_words


@dataclass
class Triplet:
    subject: str
    relation: str
    obj: str
    doc_id: str

    def as_text(self) -> str:
        rel_clean = self.relation.replace("_", " ")
        return f"({self.subject}, {rel_clean}, {self.obj})"


class TripletGraph:
    """Zero-dependency local Knowledge Graph for multi-hop expansion & triplet matching."""

    def __init__(self) -> None:
        self.triplets: List[Triplet] = []
        self.doc_to_entities: Dict[str, Set[str]] = {}
        self.entity_to_docs: Dict[str, Set[str]] = {}
        self.adj: Dict[str, List[Triplet]] = {}

    def load_jsonl(self, path: str | Path) -> "TripletGraph":
        p = Path(path)
        if not p.exists():
            return self
        triplets: List[Triplet] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            triplets.append(
                Triplet(
                    subject=r["subject"],
                    relation=r["relation"],
                    obj=r["object"],
                    doc_id=r["doc_id"],
                )
            )
        self.build(triplets)
        return self

    def build(self, triplets: List[Triplet]) -> None:
        self.triplets = triplets
        self.doc_to_entities = {}
        self.entity_to_docs = {}
        self.adj = {}
        for t in triplets:
            s_key = t.subject.lower()
            o_key = t.obj.lower()
            self.doc_to_entities.setdefault(t.doc_id, set()).add(s_key)
            self.entity_to_docs.setdefault(s_key, set()).add(t.doc_id)
            self.entity_to_docs.setdefault(o_key, set()).add(t.doc_id)
            self.adj.setdefault(s_key, []).append(t)

    def match_triplets(self, query: str, top_k: int = 4) -> List[Triplet]:
        """Score triplets directly against query tokens (T²RAG inspired atomic matching)."""
        q_toks = set(tokenize_words(query))
        if not q_toks:
            return []
        scored: List[Tuple[Triplet, int]] = []
        for t in self.triplets:
            t_toks = set(tokenize_words(f"{t.subject} {t.relation.replace('_', ' ')} {t.obj}"))
            overlap = len(q_toks & t_toks)
            if overlap > 0:
                scored.append((t, overlap))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [t for t, _ in scored[:top_k]]

    def expand_docs(
        self,
        seed_doc_ids: List[str],
        query: str,
        max_extra: int = 2,
    ) -> List[Tuple[str, float]]:
        """
        GeAR-style graph expansion:
          Given seed documents retrieved by BM25/RRF, traverse linked entities
          to discover neighbor documents that share query relevance!
        """
        if not seed_doc_ids:
            return []
        seed_set = set(seed_doc_ids)
        q_toks = set(tokenize_words(query))
        candidate_scores: Dict[str, float] = {}

        # 1. Direct query-matching triplets point to relevant neighbor docs
        for t in self.triplets:
            if t.doc_id in seed_set:
                continue
            t_toks = set(tokenize_words(f"{t.subject} {t.relation.replace('_', ' ')} {t.obj}"))
            overlap = len(q_toks & t_toks)
            if overlap > 0:
                candidate_scores[t.doc_id] = candidate_scores.get(t.doc_id, 0.0) + overlap

        # 2. Entities shared with seed docs (1-hop expansion)
        for doc_id in seed_doc_ids[:2]:
            for ent in self.doc_to_entities.get(doc_id, set()):
                for neighbor_doc in self.entity_to_docs.get(ent, set()):
                    if neighbor_doc not in seed_set:
                        # Small boost if entity itself is mentioned in the query
                        ent_toks = set(tokenize_words(ent))
                        bonus = 0.6 if (q_toks & ent_toks) else 0.15
                        candidate_scores[neighbor_doc] = candidate_scores.get(neighbor_doc, 0.0) + bonus

        ranked = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
        return [(d, s) for d, s in ranked[:max_extra] if s >= 0.5]

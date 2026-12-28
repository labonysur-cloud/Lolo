"""
Pure-Python Sparse Retrieval Engine:
  - BM25 (Okapi BM25 from scratch)
  - TF-IDF Cosine Similarity (sublinear TF + smooth IDF from scratch)
  - Character 3-gram Cosine Similarity (catches typos, Banglish & Bangla!)
  - Reciprocal Rank Fusion (RRF): RRF(d) = sum_r 1 / (k + rank_r(d))
  - Entropy-based Retrieval Confidence (UMG-RAG inspired reliability weight!)
"""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Dict, List, Sequence, Tuple


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "to", "for", "on", "with", "at", "by", "from", "as", "it",
    "this", "that", "and", "or", "but", "if", "so", "do", "does", "did",
    "me", "my", "you", "your", "her", "she", "he", "his", "they", "them",
    "what", "who", "where", "when", "why", "how", "can", "could", "would",
    "tell", "about", "please", "give", "know", "some", "any", "all",
}

TOKEN_RE = re.compile(r"[\w\u0980-\u09FF]+", re.UNICODE)


def tokenize_words(text: str) -> List[str]:
    tokens = [t.lower() for t in TOKEN_RE.findall(text)]
    filtered = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return filtered if filtered else tokens


def char_ngrams(text: str, n: int = 3) -> Counter:
    cleaned = re.sub(r"\s+", " ", text.lower().strip())
    if len(cleaned) < n:
        return Counter([cleaned]) if cleaned else Counter()
    return Counter(cleaned[i : i + n] for i in range(len(cleaned) - n + 1))


def cosine_sparse(a: Dict[str, float] | Counter, b: Dict[str, float] | Counter) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(val * b.get(k, 0.0) for k, val in a.items())
    if dot == 0.0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb + 1e-12)


def ranking_confidence(scores: Sequence[float]) -> float:
    """
    UMG-RAG inspired entropy-based confidence in [0, 1].
    Sharp score peak -> low entropy -> HIGH confidence (1.0).
    Flat/uniform scores -> high entropy -> LOW confidence (0.0).
    """
    pos = [max(0.0, float(s)) for s in scores]
    total = sum(pos)
    n = len(pos)
    if total <= 1e-12 or n <= 1:
        return 0.0
    probs = [s / total for s in pos if s > 0]
    if len(probs) <= 1:
        return 1.0
    entropy = -sum(p * math.log(p + 1e-12) for p in probs)
    max_entropy = math.log(n)
    return max(0.0, min(1.0, 1.0 - (entropy / max_entropy)))


def reciprocal_rank_fusion(
    rankings: List[Tuple[List[Tuple[int, float]], float]],
    k: int = 60,
) -> Dict[int, float]:
    """
    Combine multiple ranked lists via weighted Reciprocal Rank Fusion (RRF):
      RRF(d) = sum_r weight_r * (1 / (k + rank_r(d)))
    Each entry in `rankings` is `(sorted_list_of_(doc_idx, score), weight)`.
    """
    fused: Dict[int, float] = {}
    for ranked_list, weight in rankings:
        if weight <= 0:
            continue
        for rank, (doc_idx, score) in enumerate(ranked_list, start=1):
            if score <= 0:
                continue
            fused[doc_idx] = fused.get(doc_idx, 0.0) + weight / (k + rank)
    return fused


class SparseIndex:
    """From-scratch BM25 + TF-IDF + Char 3-gram index over a list of strings."""

    def __init__(self, texts: List[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.texts = texts
        self.k1 = k1
        self.b = b
        self.n_docs = len(texts)

        self.doc_tfs: List[Counter] = []
        self.doc_lens: List[int] = []
        self.doc_ngrams: List[Counter] = []
        df: Counter = Counter()

        for text in texts:
            toks = tokenize_words(text)
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            self.doc_lens.append(len(toks))
            self.doc_ngrams.append(char_ngrams(text, n=3))
            for term in tf:
                df[term] += 1

        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        # Okapi BM25 smoothed IDF
        self.bm25_idf: Dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        # Standard smooth TF-IDF IDF
        self.tfidf_idf: Dict[str, float] = {
            term: math.log((1.0 + self.n_docs) / (1.0 + freq)) + 1.0
            for term, freq in df.items()
        }
        self.tfidf_vecs: List[Dict[str, float]] = [
            {term: (1.0 + math.log(cnt)) * self.tfidf_idf[term] for term, cnt in tf.items()}
            for tf in self.doc_tfs
        ]

    def search_bm25(self, query: str) -> List[Tuple[int, float]]:
        q_toks = tokenize_words(query)
        scored: List[Tuple[int, float]] = []
        for i in range(self.n_docs):
            tf = self.doc_tfs[i]
            dl = self.doc_lens[i]
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / max(1e-6, self.avgdl)))
            score = 0.0
            for q in q_toks:
                f = tf.get(q, 0)
                if f > 0:
                    score += self.bm25_idf[q] * (f * (self.k1 + 1.0)) / (f + denom_base)
            if score > 0:
                scored.append((i, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def search_tfidf(self, query: str) -> List[Tuple[int, float]]:
        q_tf = Counter(tokenize_words(query))
        q_vec = {
            term: (1.0 + math.log(cnt)) * self.tfidf_idf.get(term, 0.0)
            for term, cnt in q_tf.items()
            if term in self.tfidf_idf
        }
        scored: List[Tuple[int, float]] = []
        for i, d_vec in enumerate(self.tfidf_vecs):
            sim = cosine_sparse(q_vec, d_vec)
            if sim > 0:
                scored.append((i, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def search_char_ngrams(self, query: str) -> List[Tuple[int, float]]:
        q_ng = char_ngrams(query, n=3)
        scored: List[Tuple[int, float]] = []
        for i, d_ng in enumerate(self.doc_ngrams):
            sim = cosine_sparse(q_ng, d_ng)
            if sim > 0:
                scored.append((i, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def search_hybrid_rrf(
        self,
        query: str,
        use_entropy_weights: bool = True,
        k: int = 30,
    ) -> Tuple[List[Tuple[int, float]], Dict[str, float]]:
        bm25_res = self.search_bm25(query)
        tfidf_res = self.search_tfidf(query)
        ngram_res = self.search_char_ngrams(query)

        if use_entropy_weights:
            w_bm25 = 0.5 + ranking_confidence([s for _, s in bm25_res[:10]])
            w_tfidf = 0.4 + ranking_confidence([s for _, s in tfidf_res[:10]])
            w_ngram = 0.25 + 0.5 * ranking_confidence([s for _, s in ngram_res[:10]])
        else:
            w_bm25, w_tfidf, w_ngram = 1.0, 1.0, 0.5

        fused = reciprocal_rank_fusion(
            [(bm25_res, w_bm25), (tfidf_res, w_tfidf), (ngram_res, w_ngram)],
            k=k,
        )
        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        weights = {
            "bm25": round(w_bm25, 3),
            "tfidf": round(w_tfidf, 3),
            "char_ngram": round(w_ngram, 3),
        }
        return ranked, weights

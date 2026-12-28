"""
Adaptive Query Intelligence (UniRAG + EA-GraphRAG + Question Decomposition inspired).

Deterministic rule-based router (zero LLM overhead, zero APIs!):
  - sensitive  : API keys, passwords, .env -> refuse immediately
  - greeting   : "Hi", "Hello", "Hey"      -> snappy reply, skip retrieval
  - compound   : "A and B?", multi-question -> decompose into sub-queries!
  - relational : university/degree/thesis/author/link questions -> trigger GraphRAG expansion
  - simple     : straightforward single-topic lookup -> fast Hybrid Sparse RRF
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple


SENSITIVE_TERMS = (
    "api key", "apikey", "groq_api_key", "password", "secret",
    ".env", "private key", "access token", "credential",
)

GREETING_SET = {
    "hi", "hello", "hey", "hey lolo", "hi lolo", "yo",
    "assalamu alaikum", "nomoskar", "নমস্কার", "হ্যালো", "হাই",
}

RELATIONAL_CUES = (
    "where does", "study", "degree", "university", "published",
    "doi", "author", "thesis", "contact", "email", "github",
    "linkedin", "which tech", "what stack", "built with",
    "does she eat", "does labony", "how are they", "both",
)

SYNONYM_MAP: Dict[str, str] = {
    "uni": "university diu daffodil",
    "varsity": "university diu daffodil",
    "paper": "banglavoice publication elsevier journal",
    "resume": "cv academic pdf",
    "cg": "cgpa gpa",
    "food": "favorite food eat khichuri fish",
    "khabar": "favorite food eat khichuri fish chingri ilish",
    "drink": "coffee dudh cha tea",
    "paniyo": "coffee dudh cha tea drink",
    "color": "favorite colors pink white black",
    "colour": "favorite colors pink white black",
    "rong": "favorite colors pink white black",
    "flower": "shiuli beli joba yellow rose",
    "ful": "shiuli beli joba yellow rose flower",
    "porashona": "education study university diu cse",
    "cancer": "histopathology lc25000 bglc-kg nsclc",
    "compiler": "kotha c99 flex bison vm",
}


def is_sensitive_query(query: str) -> bool:
    q = query.lower()
    return any(term in q for term in SENSITIVE_TERMS)


def is_greeting(query: str) -> bool:
    return query.lower().strip("!?.,। ") in GREETING_SET


def classify_query(query: str) -> str:
    """Route query to the right retrieval strategy (EA-GraphRAG / UniRAG style)."""
    if is_sensitive_query(query):
        return "sensitive"
    if is_greeting(query):
        return "greeting"
    q_low = query.lower()
    # Multiple questions or explicit conjunction of two topics
    if q_low.count("?") >= 2 or re.search(r"\b(and also|and what|and which|and her|and tell|vs\.?)\b", q_low):
        return "compound"
    if any(cue in q_low for cue in RELATIONAL_CUES):
        return "relational"
    return "simple"


def expand_query(query: str) -> str:
    """Lightweight deterministic query expansion for domain synonyms."""
    q_low = query.lower()
    extras: List[str] = []
    for key, expansion in SYNONYM_MAP.items():
        if re.search(rf"\b{re.escape(key)}\b", q_low):
            extras.append(expansion)
    return f"{query} {' '.join(extras)}".strip() if extras else query


def decompose_query(query: str) -> List[str]:
    """Rule-based Question Decomposition (ACL SRW 2025 inspired)."""
    cleaned = query.strip()
    # Split on '?' first
    if cleaned.count("?") >= 2:
        parts = [p.strip() for p in cleaned.split("?") if len(p.strip()) > 3]
        if len(parts) >= 2:
            return parts[:3]

    # Split on conjunction phrases
    parts = re.split(r"\b(?:and also|and what is|and which|and what|and tell me about|and her|and)\b", cleaned, flags=re.IGNORECASE)
    parts = [p.strip(" ?.,") for p in parts if len(p.strip(" ?.,")) > 5]
    if len(parts) >= 2:
        return parts[:3]

    return [cleaned]

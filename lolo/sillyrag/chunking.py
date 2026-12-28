"""
Hierarchical Multi-Granularity Chunking (UMG-RAG sparse adaptation).

Splits each knowledge entry into 3 linked levels:
  - section   (the whole entry, e.g. "BanglaVoice (Published Elsevier Paper)")
  - paragraph (logical blocks inside the entry)
  - sentence  (fine-grained facts, e.g. exact DOI or accuracy number)

During retrieval, a fine-grained sentence hit can be *promoted* to its parent
paragraph/section so the LLM never loses surrounding context!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, List


SENT_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    level: str  # "section" | "paragraph" | "sentence"
    parent_id: str | None = None
    tags: List[str] = field(default_factory=list)


def build_hierarchical_chunks(docs: List[Dict]) -> List[Chunk]:
    """Build Section -> Paragraph -> Sentence hierarchy from JSONL knowledge docs."""
    chunks: List[Chunk] = []
    for doc in docs:
        doc_id = doc["id"]
        title = doc.get("title", doc_id)
        tags = list(doc.get("tags", []))
        full_text = doc["text"].strip()

        sec_id = f"{doc_id}::sec"
        chunks.append(
            Chunk(
                chunk_id=sec_id,
                doc_id=doc_id,
                title=title,
                text=full_text,
                level="section",
                parent_id=None,
                tags=tags,
            )
        )

        # Paragraphs (split by newline or semicolon-delimited long sections)
        raw_paras = [p.strip() for p in re.split(r"\n+", full_text) if p.strip()]
        if len(raw_paras) == 1:   # no newlines: group sentences in pairs
            parts = [s.strip() for s in SENT_SPLIT_RE.split(raw_paras[0]) if s.strip()]
            if len(parts) >= 3:
                raw_paras = [" ".join(parts[i:i + 2]) for i in range(0, len(parts), 2)]
        for p_idx, para in enumerate(raw_paras):
            para_id = f"{doc_id}::p{p_idx}"
            if len(raw_paras) > 1:
                chunks.append(
                    Chunk(
                        chunk_id=para_id,
                        doc_id=doc_id,
                        title=title,
                        text=para,
                        level="paragraph",
                        parent_id=sec_id,
                        tags=tags,
                    )
                )
                parent_for_sent = para_id
            else:
                parent_for_sent = sec_id

            # Sentences (English & Bangla danda `।`)
            sents = [s.strip() for s in SENT_SPLIT_RE.split(para) if len(s.strip()) > 12]
            if len(sents) > 1:
                for s_idx, sent in enumerate(sents):
                    chunks.append(
                        Chunk(
                            chunk_id=f"{doc_id}::s{p_idx}_{s_idx}",
                            doc_id=doc_id,
                            title=title,
                            text=sent,
                            level="sentence",
                            parent_id=parent_for_sent,
                            tags=tags,
                        )
                    )
    return chunks

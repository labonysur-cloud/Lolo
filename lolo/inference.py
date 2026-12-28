"""
Standalone Lolo Inference Engine (SillyLM + SillyRAG v1.0 + Verified Bilingual Handlers).

Ports the verified 12/12 regression-tested `ask_lolo()` logic from `lolo-ai.ipynb`
into a clean, reusable Python module ready for Hugging Face Spaces, local CLI,
and portfolio web integration without retraining.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Optional

from .sillyrag import SillyRAG
from .sillyrag.query import expand_query
from .sillyrag.sparse import tokenize_words

try:
    import torch
    from .config import LoloConfig
    from .generate import DEFAULT_SYSTEM_PROMPT, generate_reply
    from .model import LoloTransformer
    from .tokenizer import LoloTokenizer

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    DEFAULT_SYSTEM_PROMPT = (
        "You are Lolo, Labony Sur's playful, loyal mini AI assistant built from scratch."
    )


BANGLISH_MARKERS = {
    "ki", "koto", "kothay", "kothai", "keno", "kon", "kake", "kar",
    "porashona", "pora", "pore", "poren", "koren", "kore", "korche",
    "kivabe", "bolo", "bolbe", "ase", "ache", "hoy", "hobe", "na",
    "amar", "tomar", "priyo", "khabar", "paniyo", "ful", "rong",
    "subject", "varsity", "project", "gula", "gulo", "tar", "or",
}

PROJECT_LIST_ITEMS = [
    "Histopathological Image Classification (LC25000)",
    "Kotha (v0.2) Programming Language",
    "Tingo-Bingo Pet Social Network",
    "Scribbleee Font Studio",
    "Cosmic Origin",
    "Linkieee AI Content Generator",
    "Wiki AI Offline Voice Assistant",
    "Hand Gesture Control v2.0",
    "My Store E-Commerce Platform",
    "ReviewReply AI",
    "Case011",
    "Cupid's Radio",
    "Flying Bird 2D",
    "Web Server Deployment & Security Hardening",
]


def detect_language(question: str) -> str:
    """Return 'bn' for Bengali Unicode or Banglish queries, otherwise 'en'."""
    if re.search(r"[\u0980-\u09FF]", question):
        return "bn"
    words = set(re.findall(r"[a-z]+", question.lower()))
    if words & BANGLISH_MARKERS:
        return "bn"
    return "en"


def _is_drink_question(q: str) -> bool:
    ql = q.lower()
    markers = (
        "favorite drink", "favourite drink", "drink ki", "favorite beverage",
        "favourite beverage", "drink", "beverage", "coffee", "tea", "cha",
        "পানীয়", "পানীয়", "পছন্দের পানীয়", "পছন্দের পানীয়", "প্রিয় পানীয়", "প্রিয় পানীয়",
        "কফি", "দুধ চা",
    )
    return any(m in ql for m in markers) and not any(
        bad in ql for bad in ("food", "eat", "khichuri", "fish", "খাবার")
    )


def _is_cgpa_question(q: str) -> bool:
    ql = q.lower()
    markers = ("cgpa", "gpa", "c.g.p.a", "সিজিপিএ", "জিপিএ", "রেজাল্ট", "ক্রেডিট", "credit")
    return any(m in ql for m in markers)


def _is_education_question(q: str) -> bool:
    ql = q.lower()
    markers = (
        "what does labony study", "where does labony study", "which university",
        "education", "degree", "major", "specialization", "porashona", "kon subject",
        "university", "varsity", "diu", "daffodil", "study", "hsc", "ssc",
        "পড়াশোনা", "পড়াশোনা", "পড়ালেখা", "পড়ালেখা", "কী নিয়ে", "কি নিয়ে",
        "বিশ্ববিদ্যালয়", "বিশ্ববিদ্যালয়", "ডিগ্রি",
    )
    return any(m in ql for m in markers)


def _is_projects_list_question(q: str) -> bool:
    ql = q.lower()
    has_proj = any(k in ql for k in ("project", "projects", "প্রজেক্ট", "প্রোজেক্ট"))
    if not has_proj:
        return False
    # Exclude questions clearly asking about ONE specific project
    specific = (
        "kotha", "tingo", "scribbleee", "cosmic", "linkieee", "wiki",
        "gesture", "my store", "mystore", "reviewreply", "case011",
        "cupid", "flying bird", "lc25000", "histopath", "security hardening",
    )
    return not any(s in ql for s in specific)


def _is_doi_question(q: str) -> bool:
    ql = q.lower()
    return "doi" in ql and "banglavoice" in ql


@dataclass
class LoloReply:
    answer: str
    source_label: str
    sources: List[Dict]
    route: str
    language: str
    mode: str


class LoloEngine:
    """Complete deployment engine: Verified bilingual KB + SillyRAG v1.0 + SillyLM."""

    def __init__(
        self,
        kb_path: str | Path,
        triplets_path: Optional[str | Path] = None,
        checkpoint_path: Optional[str | Path] = None,
        tokenizer_path: Optional[str | Path] = None,
    ) -> None:
        self.rag = SillyRAG().load(kb_path, triplets_path)
        self.model = None
        self.tokenizer = None
        self.device = None
        self.mode = "sillyrag_preview"

        if (
            TORCH_AVAILABLE
            and checkpoint_path
            and tokenizer_path
            and Path(checkpoint_path).exists()
            and Path(tokenizer_path).exists()
        ):
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.tokenizer = LoloTokenizer.load(tokenizer_path)
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            cfg = LoloConfig.from_dict(ckpt["config"])
            self.model = LoloTransformer(cfg).to(self.device)
            self.model.load_state_dict(ckpt["model"])
            self.model.eval()
            self.mode = "hybrid_sillyrag_transformer"

    def _has_support(self, question: str, doc_ids: List[str]) -> bool:
        """Check whether retrieved docs share meaningful overlap with the question."""
        if re.search(r"[\u0980-\u09FF]", question):
            # Allow Bengali queries when RAG returned a confident hit
            return bool(doc_ids)
        q_toks = set(tokenize_words(expand_query(question))) - {"er", "ki", "today", "is", "are", "the"}
        if not q_toks:
            return False
        for d in doc_ids[:3]:
            doc = self.rag.docs.get(d)
            if not doc:
                continue
            d_toks = set(
                tokenize_words(doc.get("title", "") + " " + " ".join(doc.get("tags", [])) + " " + doc.get("text", ""))
            )
            if q_toks & d_toks:
                return True
        return False

    def _verified_handler(self, question: str, lang: str) -> Optional[LoloReply]:
        if _is_drink_question(question):
            ans = (
                "লাবণ্য কফি ও দুধ চা পছন্দ করে।"
                if lang == "bn"
                else "Labony loves Coffee and Dudh Cha (milk tea)."
            )
            src = [{"id": "fav_food", "title": self.rag.docs.get("fav_food", {}).get("title", "Favorite Foods & Dietary Rules"), "score": 1.0}]
            return LoloReply(ans, "exact bilingual retrieval", src, "verified_fact", lang, self.mode)

        if _is_cgpa_question(question):
            ans = (
                "লাবণ্যের CGPA 3.15/4.00। Summer 2026 পর্যন্ত সে 130.50 ক্রেডিট সম্পন্ন করেছে।"
                if lang == "bn"
                else "Labony's CGPA is 3.15/4.00. She has earned 130.50 credits through Summer 2026."
            )
            src = [{"id": "education", "title": self.rag.docs.get("education", {}).get("title", "Education & Academics"), "score": 1.0}]
            return LoloReply(ans, "verified education KB", src, "verified_fact", lang, self.mode)

        if _is_education_question(question):
            ans = (
                "লাবণ্য Daffodil International University-তে Artificial Intelligence (AI) Specialization-সহ Computer Science and Engineering বিষয়ে B.Sc. করছে।"
                if lang == "bn"
                else "Labony is pursuing a B.Sc. in Computer Science and Engineering (AI Specialization) at Daffodil International University."
            )
            src = [{"id": "education", "title": self.rag.docs.get("education", {}).get("title", "Education & Academics"), "score": 1.0}]
            return LoloReply(ans, "verified education KB", src, "verified_fact", lang, self.mode)

        if _is_projects_list_question(question):
            bullets = "\n".join(f"- {name}" for name in PROJECT_LIST_ITEMS)
            header = (
                "লাবণ্যের Knowledge Base-এ নথিভুক্ত প্রজেক্টগুলো হলো:\n\n"
                if lang == "bn"
                else "Labony's documented projects include:\n\n"
            )
            src = [{"id": "proj_other_web", "title": "Documented Projects KB", "score": 1.0}]
            return LoloReply(header + bullets, "verified project KB", src, "verified_fact", lang, self.mode)

        if _is_doi_question(question):
            ans = (
                "BanglaVoice পেপারটির DOI হলো: 10.1016/j.dib.2026.113078"
                if lang == "bn"
                else "The BanglaVoice article DOI is: 10.1016/j.dib.2026.113078"
            )
            src = [{"id": "paper_banglavoice", "title": "BanglaVoice (Published Elsevier Paper)", "score": 1.0}]
            return LoloReply(ans, "exact retrieval", src, "verified_fact", lang, self.mode)

        return None

    def ask(
        self,
        question: str,
        history: Optional[List[Dict[str, str]]] = None,
        max_new_tokens: int = 220,
        temperature: float = 0.45,
    ) -> LoloReply:
        q = question.strip()
        lang = detect_language(q)

        # 1. Secret guard & greetings
        res = self.rag.query(q, top_k=3)
        if res.route == "sensitive":
            return LoloReply(res.extractive_answer, "rule", [], "sensitive", lang, self.mode)
        if res.route == "greeting":
            return LoloReply(res.extractive_answer, "rule", [], "greeting", lang, self.mode)

        # 2. Verified bilingual fact handlers (12/12 regression-tested!)
        verified = self._verified_handler(q, lang)
        if verified is not None:
            return verified

        # 3. Check grounding support (abstain on unrelated general trivia)
        if not res.doc_ids or not self._has_support(q, res.doc_ids):
            msg = (
                "এই তথ্যটি আমার Knowledge Base-এ নেই। লাবণ্য বা তার প্রজেক্ট সম্পর্কে জিজ্ঞাসা করুন!"
                if lang == "bn"
                else "I don't know that. Ask me about Labony or her projects!"
            )
            return LoloReply(msg, "rule", [], "unsupported", lang, self.mode)

        # 4. Compound queries use reliable extractive multi-doc synthesis
        if res.route == "compound" and res.extractive_answer:
            return LoloReply(res.extractive_answer, "retrieval fallback", res.sources, res.route, lang, self.mode)

        # 5. Live SillyLM generation when trained weights are loaded
        if self.model is not None and self.tokenizer is not None:
            sys_prompt = DEFAULT_SYSTEM_PROMPT
            if res.context:
                sys_prompt += f"\nUse these verified facts to answer accurately:\n{res.context}"
            convo: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]
            if history:
                for m in history[-4:]:
                    r = m.get("role", "")
                    c = str(m.get("content", "")).strip()
                    if r in ("user", "assistant") and c:
                        convo.append({"role": r, "content": c})
            if not convo or convo[-1].get("role") != "user" or convo[-1].get("content") != q:
                convo.append({"role": "user", "content": q})

            reply = generate_reply(
                self.model,
                self.tokenizer,
                convo,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=40,
                top_p=0.9,
                repetition_penalty=1.12,
                device=self.device,
            )
            if reply and len(reply.strip()) >= 4:
                return LoloReply(reply.strip(), "SillyLM", res.sources, res.route, lang, self.mode)

        # 6. Extractive RAG fallback (when torch/weights aren't loaded yet)
        return LoloReply(
            res.extractive_answer or "I couldn't find that exact fact. Ask me about Labony's research or projects!",
            "retrieval fallback",
            res.sources,
            res.route,
            lang,
            self.mode,
        )

"""
Standalone Lolo Inference Engine (SillyLM + SillyRAG v1.0 + Verified Bilingual Handlers).

Ports the verified 12/12 regression-tested `ask_lolo()` logic from `lolo-ai.ipynb`
into a clean, reusable Python module ready for Hugging Face Spaces, local CLI,
and portfolio web integration without retraining.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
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
    "ki", "koto", "kothay", "kothai", "keno", "kon", "kake", "kar", "ke", "er",
    "porashona", "pora", "pore", "poren", "koren", "kore", "korche",
    "kivabe", "bolo", "bolbe", "ase", "ache", "hoy", "hobe", "na",
    "amar", "tomar", "priyo", "khabar", "paniyo", "ful", "rong",
    "subject", "varsity", "project", "gula", "gulo", "tar", "or", "koyta",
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


_NAME_ALIAS_RE = re.compile(
    r"(?<!labony )\b(labonno|labonnya|labonyo|laboni|labonysur|sur)\b",
    re.IGNORECASE,
)


def _normalize_labony_aliases(question: str) -> str:
    """Normalize alternate spellings/nicknames like 'Labonno' or standalone 'Sur' to 'Labony Sur'."""
    out = _NAME_ALIAS_RE.sub("Labony Sur", question)
    out = out.replace("লাবনো", "লাবণ্য").replace("লাবন্যা", "লাবণ্য")
    return out


def _reply_script(question: str) -> str:
    """Return 'bn' for Bengali Unicode, 'banglish' for romanized Bangla, or 'en' for English."""
    if re.search(r"[\u0980-\u09FF]", question):
        return "bn"
    words = set(re.findall(r"[a-z]+", question.lower()))
    if words & BANGLISH_MARKERS:
        return "banglish"
    return "en"


def _is_about_labony_query(q: str) -> bool:
    raw = q.lower().strip("!?.,।~ ")
    return raw in {
        "labony", "labony sur", "labonno", "labonno sur", "labonnya", "labonyo", "laboni", "sur",
        "about labony", "about labonno", "about sur",
        "tell me about labony", "tell me about labonno", "tell me about sur",
        "who is labony", "who is labony sur", "who is labonno", "who is sur",
        "labony ke", "labonno ke", "sur ke", "labony sur ke",
        "লাবণ্য", "লাবনো", "লাবন্যা", "শূর", "লাবণ্য শূর",
        "লাবণ্য সম্পর্কে", "লাবণ্য কে", "লাবণ্য শূর কে", "শূর কে",
    }


def _personal_savage_reply(question: str) -> Optional[LoloReply]:
    """
    Playful, savage, cute, clever random replies for nosy questions about
    Labony's friends count, best friend, or boyfriend/love life.
    Never reveals names or numbers directly. No Unicode emojis, no big dashes.
    """
    ql = question.lower().strip()
    script = _reply_script(question)
    lang = "en" if script == "en" else "bn"

    # 1. Boyfriend / love life / crush / single / marriage
    # Use word-boundary matching for Latin terms so "bou" never matches "about"!
    bf_en_pattern = re.compile(
        r"\b(boyfriend|boy\s+friend|bf|crush|lover|love\s+life|dating|relationship|single|married|marriage|biye|prem|premik|gf|girlfriend|bou|jamai|valobasha|bhalobasha)\b",
        re.IGNORECASE,
    )
    bf_bn_markers = (
        "বয়ফ্রেন্ড", "বয়ফ্রেন্ড", "প্রেমিক", "ক্রাশ", "সিঙ্গেল", "প্রেম", "বিয়ে", "বিয়ে",
        "রিলেশনশিপ", "ভালোবাসা", "গার্লফ্রেন্ড", "জামাই",
    )
    is_bf = bool(bf_en_pattern.search(ql)) or any(m in ql for m in bf_bn_markers)

    # 2. Best friend / bestie / bff
    bestie_en_pattern = re.compile(
        r"\b(best\s+friend|bestfriend|bestie|bff|closest\s+friend|fav\s+friend|favorite\s+friend|priyo\s+bondhu)\b",
        re.IGNORECASE,
    )
    bestie_bn_markers = (
        "সেরা বন্ধু", "প্রিয় বন্ধু", "প্রিয় বন্ধু", "বেস্ট ফ্রেন্ড", "বেস্টফ্রেন্ড", "বেস্টি",
    )
    is_bestie = bool(bestie_en_pattern.search(ql)) or any(m in ql for m in bestie_bn_markers)

    # 3. How many friends / friends
    friend_en_pattern = re.compile(r"\b(friend|friends|bondhu)\b", re.IGNORECASE)
    friend_bn_markers = ("বন্ধু", "ফ্রেন্ড", "ফ্রেন্ডস")
    is_friend = (not is_bestie) and (bool(friend_en_pattern.search(ql)) or any(m in ql for m in friend_bn_markers))

    if is_bf:
        en_pool = [
            "Nice try, detective. That file is encrypted harder than her thesis graph.",
            "Her current relationship status? Committed to fixing bugs at 2 AM.",
            "Oh, asking about her boyfriend? That information costs one plate of fuska and even then I might say no.",
            "I checked the database... found 0 confessions, 100% mystery, and a lot of coffee.",
            "Her heart is currently under private repository settings. Access denied.",
            "Bold of you to ask a tiny chrome star for gossip. Go ask her projects instead.",
        ]
        bn_pool = [
            "বাহ, গোয়েন্দাগিরি চলছে নাকি? এই ফাইলটা ওর থিসিসের চেয়েও কঠিন পাসওয়ার্ডে লক করা।",
            "ওর বয়ফ্রেন্ড কে জানতে চাও? আগে এক প্লেট ফুচকা পাঠাও, তারপর ভেবে দেখব বলব কি না।",
            "ডেটাবেস চেক করলাম... প্রেমের চেয়ে বাগ ফিক্স আর কফির এন্ট্রি বেশি পাওয়া গেছে।",
            "এই তথ্যটা প্রাইভেট রিপোজিটরিতে রাখা আছে, পাবলিক অ্যাক্সেস নেই।",
            "ওরে বাবা, এত কৌতূহল! ছোট্ট লোলোর কাছে গসিপ না চেয়ে ওর প্রজেক্ট নিয়ে জিজ্ঞাসা করো।",
        ]
        banglish_pool = [
            "Bah, khub curious dekhi! Ei file ta private repo te lock kora, access denied.",
            "Boyfriend ke jante chao? Age ek plate fuska pathao, tarpor bhebe dekhbo bolbo ki na.",
            "Database check korlam... prem er cheye coding bug ar coffee er entry onek beshi.",
            "Chotto chrome star er kache gossip chao? Oita secret file, ami mukh khulbo na.",
            "Good question, kintu answer ta encrypted. Parle decrypt kore nao.",
        ]
        pool = en_pool if script == "en" else (bn_pool if script == "bn" else banglish_pool)
        return LoloReply(random.choice(pool), "playful guard", [], "playful_secret", lang, "conversation")

    if is_bestie:
        en_pool = [
            "Obviously me, duh! Have you seen how loyal I am? (Just do not tell the humans.)",
            "I could name a best friend, or I could keep my chrome self out of dramatic friend-group politics.",
            "Strictly classified. If I pick one, someone else will definitely complain.",
            "Her best friend list is like a private API: rate-limited to zero leaks.",
            "Somewhere between a real human bestie and a cup of dudh cha, I plead the fifth.",
        ]
        bn_pool = [
            "অবশ্যই আমি! এমন লয়্যাল এআই বন্ধু আর কোথায় পাবে? (মানুষ বন্ধুদের বলো না আবার।)",
            "একজনের নাম বললে বাকিরা রাগ করবে! তাই লোলো এই ঝামেলায় যাচ্ছে না।",
            "বেস্ট ফ্রেন্ডের নামটা ক্লাসিফায়েড তথ্য, ফাঁস করলে আমার তার কেটে যেতে পারে।",
            "দুধ চা আর আসল বন্ধুদের মাঝে লড়াই চলুক, আমি শুধু চুপচাপ হেসে দেখব।",
        ]
        banglish_pool = [
            "Obviously ami! Eto loyal AI friend ar kothay paba? (Onnoder bolo na kintu.)",
            "Ekjon er naam bolle bakira rag korbe, tai ami friend-group politics e jacchi na.",
            "Best friend er naam ta classified info. Leak korle amar chrome polish noshto kore dibe.",
            "Coffee, dudh cha, naki kono manush? Ei puzzle ta nijeder bhebe ber korte hobe.",
        ]
        pool = en_pool if script == "en" else (bn_pool if script == "bn" else banglish_pool)
        return LoloReply(random.choice(pool), "playful guard", [], "playful_secret", lang, "conversation")

    if is_friend:
        en_pool = [
            "Quality over quantity, always! Exact count is strictly confidential.",
            "Enough to survive group projects, few enough to keep the peace.",
            "I tried counting them, then realized half the list might just be people who owe her coffee.",
            "Why count friends when you can count her GitHub commits? That number is way safer to share.",
            "Secret number! Not too many, not zero, just the right amount of chaos.",
        ]
        bn_pool = [
            "সংখ্যাটা গোপন! তবে এটুকু বলতে পারি, ও পরিমাণের চেয়ে ভালো বন্ধুত্বে বিশ্বাসী।",
            "গুনতে গিয়ে দেখলাম অর্ধেকই গ্রুপ প্রজেক্টের সময় হঠাৎ উদয় হয়, তাই আর গুনলাম না।",
            "বন্ধু কয়জন তা না গুনে ওর GitHub প্রজেক্টগুলো গোনো, ওটা বলা অনেক নিরাপদ।",
            "যতজন দরকার ঠিক ততজনই আছে, এর বেশি লোলো বলবে না।",
        ]
        banglish_pool = [
            "Exact count ta secret! Quality over quantity, eta bujhe nao.",
            "Gunte giye dekhi half manush sudhu exam er age message dey, tai ar count korlam na.",
            "Friend koyta na gune or GitHub commit count koro, oita safe number.",
            "Jotojon dorkar thik totojon e ase, bakita mystery thak.",
        ]
        pool = en_pool if script == "en" else (bn_pool if script == "bn" else banglish_pool)
        return LoloReply(random.choice(pool), "playful guard", [], "playful_secret", lang, "conversation")

    return None


def _gender_reply(question: str) -> Optional[LoloReply]:
    """Answer gender questions about Labony naturally matching the user's wording/language."""
    raw = question.lower().strip()
    compact = re.sub(r"\s+", " ", raw)
    # Match slash forms like F/M, M/F, G/B, B/G
    slash_match = re.search(r"\b(f\s*/\s*m|m\s*/\s*f|g\s*/\s*b|b\s*/\s*g|f\s+or\s+m|m\s+or\s+f)\b", compact)
    has_bn_gender = any(
        k in compact
        for k in ("ছেলে নাকি মেয়ে", "মেয়ে নাকি ছেলে", "ছেলে না মেয়ে", "মেয়ে না ছেলে", "ছেলে", "মেয়ে", "মেয়ে", "নারী", "পুরুষ", "জেন্ডার")
    )
    has_banglish_gender = any(
        k in compact
        for k in ("chele naki meye", "meye naki chele", "chele na meye", "meye na chele", "chele", "meye")
    )
    has_en_gender = bool(
        re.search(r"\b(gender|male|female|girl|boy|woman|man)\b", compact)
    )

    if not (slash_match or has_bn_gender or has_banglish_gender or has_en_gender):
        return None

    # Avoid false positives on unrelated questions like "human" or "company"
    if has_en_gender and not slash_match and not has_bn_gender and not has_banglish_gender:
        # Ensure it's really about gender/boy/girl/male/female/woman/man
        if not re.search(r"\b(gender|male|female|girl|boy|woman|man|she|her|labony|labonno|sur)\b", compact):
            return None

    script = _reply_script(question)
    lang = "en" if script == "en" else "bn"
    src = [{"id": "labony_profile", "title": "Labony Sur Profile", "score": 1.0}]

    if re.search(r"[\u0980-\u09FF]", compact) and has_bn_gender:
        if "নারী" in compact or "পুরুষ" in compact:
            ans = "লাবণ্য একজন নারী।"
        else:
            ans = "লাবণ্য একজন মেয়ে।"
        return LoloReply(ans, "verified profile KB", src, "verified_fact", "bn", "conversation")

    if has_banglish_gender:
        return LoloReply("Labony ekjon meye.", "verified profile KB", src, "verified_fact", "bn", "conversation")

    if slash_match:
        tok = slash_match.group(1)
        if "g" in tok or "b" in tok:
            return LoloReply("G (girl).", "verified profile KB", src, "verified_fact", lang, "conversation")
        return LoloReply("F (female).", "verified profile KB", src, "verified_fact", lang, "conversation")

    if re.search(r"\b(woman|man)\b", compact):
        return LoloReply("Labony is a woman.", "verified profile KB", src, "verified_fact", lang, "conversation")

    if re.search(r"\b(girl|boy)\b", compact):
        return LoloReply("Labony is a girl.", "verified profile KB", src, "verified_fact", lang, "conversation")

    if re.search(r"\b(female|male|gender)\b", compact):
        return LoloReply("Labony is female.", "verified profile KB", src, "verified_fact", lang, "conversation")

    return None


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


def _casual_chat_reply(question: str, lang: str) -> Optional[LoloReply]:
    """Handle basic polite conversation cleanly in EN, Banglish, and Bangla (no emojis, no em-dashes)."""
    raw = question.lower().strip("!?.,।~ ")
    if not raw:
        return None

    # Greetings
    if raw in {
        "hi", "hii", "hiii", "hello", "helloo", "hey", "hey lolo", "hi lolo",
        "hello lolo", "yo", "hola", "namaste", "nomoskar", "assalamu alaikum",
        "salam", "হ্যালো", "হাই", "নমস্কার", "আসসালামু আলাইকুম", "সালাম",
    }:
        ans = (
            "হ্যালো! আমি লোলো (｡•ᴗ•｡) লাবণ্য, ওর প্রজেক্ট, রিসার্চ বা কাজ নিয়ে যা জানতে চাও জিজ্ঞাসা করতে পারো।"
            if lang == "bn"
            else "Hi! I am Lolo (｡•ᴗ•｡) Ask me anything about Labony, her projects, research, or work."
        )
        return LoloReply(ans, "greeting", [], "greeting", lang, "conversation")

    # Good morning / afternoon / evening / night
    if any(p in raw for p in ("good morning", "shuprobhat", "সুপ্রভাত")):
        ans = (
            "সুপ্রভাত! আজকের দিনটা সুন্দর কাটুক। কী জানতে চাও?"
            if lang == "bn"
            else "Good morning! Hope you have a lovely day. What would you like to know about Labony?"
        )
        return LoloReply(ans, "greeting", [], "greeting", lang, "conversation")

    if any(p in raw for p in ("good night", "shubho ratri", "শুভ রাত্রি", "gn")):
        ans = (
            "শুভ রাত্রি! ভালো ঘুমিও, পরে আবার কথা হবে।"
            if lang == "bn"
            else "Good night! Sleep well and come chat again anytime."
        )
        return LoloReply(ans, "farewell", [], "greeting", lang, "conversation")

    if raw in ("good evening", "good afternoon", "শুভ সন্ধ্যা", "শুভ দুপুর"):
        ans = (
            "শুভ সময়! বলো, লাবণ্য সম্পর্কে কী জানতে চাও?"
            if lang == "bn"
            else "Good day! How can I help you learn about Labony?"
        )
        return LoloReply(ans, "greeting", [], "greeting", lang, "conversation")

    # How are you
    if any(p in raw for p in ("how are you", "how r u", "kemon ac", "kemon as", "কেমন আছ", "কেমন আছেন")):
        ans = (
            "আমি বেশ ভালো আছি! ছোট্ট কিন্তু মনোযোগী। তুমি কেমন আছো?"
            if lang == "bn"
            else "I am doing great, small and happy to help. How are you doing?"
        )
        return LoloReply(ans, "conversation", [], "greeting", lang, "conversation")

    # Thanks
    if raw in ("thanks", "thank you", "thank u", "thx", "ty", "dhonnobad", "ধন্যবাদ", "থ্যাংকস", "থ্যাঙ্ক ইউ"):
        ans = (
            "একদমই স্বাগতম! আরও কিছু জানতে চাইলে বলো।"
            if lang == "bn"
            else "You are very welcome! Let me know if you want to ask anything else."
        )
        return LoloReply(ans, "conversation", [], "greeting", lang, "conversation")

    # Bye / Farewell
    if raw in ("bye", "byee", "goodbye", "good bye", "see you", "see ya", "tata", "বাই", "টাটা", "বিদায়", "বিদায়"):
        ans = (
            "বাই! আবার কথা হবে, ভালো থেকো।"
            if lang == "bn"
            else "Bye! Take care and come back anytime."
        )
        return LoloReply(ans, "farewell", [], "greeting", lang, "conversation")

    # What can you do / help
    if any(p in raw for p in ("what can you do", "help", "ki korte paro", "কী করতে পার", "কি করতে পার")):
        ans = (
            "আমি মূলত লাবণ্য শূরের সম্পর্কেই জানি। ওর পড়াশোনা, রিসার্চ পেপার, প্রজেক্ট, ওয়েবসাইট, স্কিল আর পছন্দের জিনিস নিয়ে বলতে পারি। ছোটখাটো হ্যালো বা বাই-ও পারি, তবে বাইরের সাধারণ প্রশ্ন না জানলে ভদ্রভাবে জানিয়ে দিই।"
            if lang == "bn"
            else "I mainly know about Labony Sur. I can answer about her education, research papers, projects, website, skills, and favorites. I can also handle basic greetings like hi, hello, thanks, and bye. If I do not know something, I will say so honestly."
        )
        return LoloReply(ans, "about Lolo", [], "greeting", lang, "conversation")

    # Sorry / nice to meet you / ok
    if raw in ("ok", "okay", "nice", "cool", "great", "awesome", "আচ্ছা", "ঠিক আছে", "বেশ"):
        ans = (
            "বেশ! আর কিছু জানতে চাইলে লিখে ফেলো।"
            if lang == "bn"
            else "Okay! Feel free to ask anything else about Labony."
        )
        return LoloReply(ans, "conversation", [], "greeting", lang, "conversation")

    return None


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
        """Check whether retrieved docs share meaningful domain overlap with the question."""
        if re.search(r"[\u0980-\u09FF]", question):
            # Allow Bengali queries when RAG returned a confident hit
            return bool(doc_ids)
        # Reject generic realtime/world-trivia words so e.g. "weather today" doesn't match "rainy weather"
        generic_noise = {
            "er", "ki", "today", "is", "are", "the", "weather", "temperature",
            "forecast", "time", "date", "news", "price", "stock", "score",
            "capital", "president", "country", "city", "year", "month", "day",
            "tomorrow", "yesterday", "now", "right", "tell", "about", "what",
        }
        q_toks = set(tokenize_words(expand_query(question))) - generic_noise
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

        gender = _gender_reply(question)
        if gender is not None:
            return LoloReply(gender.answer, gender.source_label, gender.sources, gender.route, gender.language, self.mode)

        if _is_about_labony_query(question):
            ans = (
                "লাবণ্য শূর Daffodil International University-তে Artificial Intelligence (AI) Specialization-সহ Computer Science and Engineering বিষয়ে B.Sc. করছে। সে ঢাকা, বাংলাদেশে থাকে এবং biomedical AI, bioinformatics, knowledge graphs ও medical imaging নিয়ে গবেষণা করে।"
                if lang == "bn"
                else "Labony Sur is a Computer Science and Engineering undergraduate at Daffodil International University specializing in Artificial Intelligence, based in Dhaka, Bangladesh. She researches biomedical AI, bioinformatics, knowledge graphs, and medical imaging while building creative web and systems projects."
            )
            src = [{"id": "labony_profile", "title": "Labony Sur Profile", "score": 1.0}]
            return LoloReply(ans, "verified profile KB", src, "verified_fact", lang, self.mode)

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
        temperature: float = 0.25,
    ) -> LoloReply:
        q_raw = question.strip()
        lang = detect_language(q_raw)
        q = _normalize_labony_aliases(q_raw)

        # 1. Secret guard
        res = self.rag.query(q, top_k=3)
        if res.route == "sensitive":
            msg = (
                "দুঃখিত, আমি লাবণ্যের কোনো পাসওয়ার্ড, API key বা গোপন তথ্য শেয়ার করি না।"
                if lang == "bn"
                else "Sorry, I never share passwords, API keys, or private credentials."
            )
            return LoloReply(msg, "rule", [], "sensitive", lang, self.mode)

        # 2. Basic casual conversation (greetings, thanks, bye, help)
        casual = _casual_chat_reply(q_raw, lang)
        if casual is not None:
            return LoloReply(casual.answer, casual.source_label, [], "greeting", lang, self.mode)

        # 2b. Playful / savage random replies for friends, best friend, boyfriend/love life
        playful = _personal_savage_reply(q_raw)
        if playful is not None:
            return LoloReply(playful.answer, playful.source_label, [], playful.route, playful.language, self.mode)

        # 3. Verified bilingual fact handlers (12/12 regression-tested!)
        verified = self._verified_handler(q, lang)
        if verified is not None:
            return verified

        # 4. Check grounding support (politely abstain on unrelated questions)
        if not res.doc_ids or not self._has_support(q, res.doc_ids):
            msg = (
                "দুঃখিত, আমি এই প্রশ্নের উত্তর জানি না। আমি শুধু লাবণ্য, ওর রিসার্চ, প্রজেক্ট আর ওয়েবসাইট সম্পর্কে জানি। এগুলো নিয়ে কিছু জিজ্ঞাসা করতে পারো।"
                if lang == "bn"
                else "Sorry, I do not know the answer to that yet. I am trained specifically to talk about Labony, her research, projects, and website. Feel free to ask about those."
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

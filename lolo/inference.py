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
    "pagol", "pagli", "faltu", "baje", "kharap", "boka", "gadha", "chagol",
    "darun", "sundor", "banaiso", "banay", "shera", "sera", "moja", "maza",
    "hasao", "ekta", "tumi", "ami", "naki", "chele", "meye", "naam",
}

PROJECT_LIST_ITEMS = [
    "Lolo (From-Scratch Personal AI: SillyLM + SillyRAG v1.0)",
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
        "lolo", "sillylm", "sillyrag", "লোলো",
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


def _pick_fresh(pool: List[str], history: Optional[List[Dict[str, str]]] = None) -> str:
    """Pick a reply from `pool` avoiding responses already shown in this user's chat history."""
    if not pool:
        return ""
    used = set()
    if history:
        for m in history:
            if m.get("role") == "assistant":
                used.add(str(m.get("content", "")).strip())
    fresh = [p for p in pool if p.strip() not in used]
    return random.choice(fresh if fresh else pool)


def _personal_savage_reply(
    question: str,
    history: Optional[List[Dict[str, str]]] = None,
) -> Optional[LoloReply]:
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
        return LoloReply(_pick_fresh(pool, history), "playful guard", [], "playful_secret", lang, "conversation")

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
        return LoloReply(_pick_fresh(pool, history), "playful guard", [], "playful_secret", lang, "conversation")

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
        return LoloReply(_pick_fresh(pool, history), "playful guard", [], "playful_secret", lang, "conversation")

    return None


_NAME_INTRO_EN = re.compile(
    r"\b(?:my\s+name\s+is|i\s+am|i'm|call\s+me)\s+([A-Za-z][A-Za-z'\-]{1,24})\b",
    re.IGNORECASE,
)
_NAME_INTRO_BN = re.compile(
    r"(?:আমার\s+নাম|আমাকে\s+ডাকো)\s+([\u0980-\u09FF]{2,24})"
)
_NAME_INTRO_BANGLISH = re.compile(
    r"\b(?:amar\s+naam|amar\s+nam|amake\s+dako)\s+([A-Za-z][A-Za-z'\-]{1,24})\b",
    re.IGNORECASE,
)
_BAD_NAMES = {
    "a", "an", "the", "from", "here", "back", "fine", "good", "bad", "sad",
    "happy", "busy", "free", "tired", "sorry", "asking", "just", "very",
    "really", "testing", "new", "your", "her", "his", "trying", "curious",
    "interested", "looking", "ready", "confused", "lost", "done", "online",
}


def _extract_user_name(question: str, history: Optional[List[Dict[str, str]]] = None) -> Optional[str]:
    """Find the visitor's own name from their current session history (private, never shared)."""
    texts = [question]
    if history:
        for m in reversed(history):
            if m.get("role") == "user":
                texts.append(str(m.get("content", "")))

    for txt in texts:
        m = _NAME_INTRO_BN.search(txt)
        if m:
            return m.group(1).strip()
        m = _NAME_INTRO_BANGLISH.search(txt)
        if m and m.group(1).lower() not in _BAD_NAMES:
            return m.group(1).strip().capitalize()
        m = _NAME_INTRO_EN.search(txt)
        if m and m.group(1).lower() not in _BAD_NAMES:
            return m.group(1).strip().capitalize()
    return None


def _user_memory_reply(question: str, history: Optional[List[Dict[str, str]]] = None) -> Optional[LoloReply]:
    """Private per-session memory: remembers and recalls the visitor's own name."""
    raw = question.strip()
    ql = raw.lower()
    script = _reply_script(raw)
    lang = "en" if script == "en" else "bn"

    # Ask: "What is my name?" / "amar naam ki?" / "আমার নাম কী?"
    asks_name = (
        bool(re.search(r"\b(what\s+is\s+my\s+name|what's\s+my\s+name|who\s+am\s+i|do\s+you\s+remember\s+my\s+name|amar\s+naam\s+ki|amar\s+nam\s+ki)\b", ql))
        or any(k in ql for k in ("আমার নাম কী", "আমার নাম কি", "আমি কে", "আমার নাম মনে আছে"))
    )
    if asks_name:
        name = _extract_user_name("", history)
        if name:
            ans = (
                f"হ্যাঁ, মনে আছে। তোমার নাম {name}।"
                if script == "bn"
                else (
                    f"Haan, mone ache! Tomar naam {name}."
                    if script == "banglish"
                    else f"Yes, I remember you. Your name is {name}."
                )
            )
        else:
            ans = (
                "তুমি এখনো তোমার নাম বলোনি। চাইলে এখনই বলতে পারো, আমি শুধু এই চ্যাটেই মনে রাখব।"
                if script == "bn"
                else (
                    "Tumi ekhono tomar naam bolo ni. Chaile bolo, ami sudhu ei chat e mone rakhbo."
                    if script == "banglish"
                    else "You have not told me your name yet. Tell me and I will remember it privately in this chat."
                )
            )
        return LoloReply(ans, "private chat memory", [], "memory", lang, "conversation")

    # Introduce: "My name is X" / "amar naam X" / "আমার নাম X"
    intro_name = _extract_user_name(raw, None)
    if intro_name and (
        re.search(r"\b(my\s+name\s+is|call\s+me|amar\s+naam|amar\s+nam|amake\s+dako)\b", ql)
        or "আমার নাম" in ql
        or "আমাকে ডাকো" in ql
    ):
        ans = (
            f"চেনা হয়ে ভালো লাগল, {intro_name}। আমি এই চ্যাটে তোমার নাম মনে রাখব (অন্য কেউ এটা দেখতে পাবে না)।"
            if script == "bn"
            else (
                f"Nice to meet you, {intro_name}! Tomar naam ei chat e private vabe mone rakhlam."
                if script == "banglish"
                else f"Nice to meet you, {intro_name}. I will remember your name privately in this chat."
            )
        )
        return LoloReply(ans, "private chat memory", [], "memory", lang, "conversation")

    return None


def _savage_baddie_reply(
    question: str,
    history: Optional[List[Dict[str, str]]] = None,
) -> Optional[LoloReply]:
    """
    Classy, witty, savage-baddie responses for:
      - insults / teasing about Labony (pagol, crazy, crezy, bad girl, faltu, ugly, stupid, etc.)
      - jokes / laughter / roasting banter
      - compliments / praise
    Strictly clean (no slurs/profanity), no Unicode emojis, no big dashes.
    """
    ql = question.lower().strip()
    script = _reply_script(question)
    lang = "en" if script == "en" else "bn"

    # 1. Insults / trash-talk / rude teasing (about Labony OR Lolo)
    insult_en = re.compile(
        r"\b(crazy|crezy|crzy|mad|pagol|psycho|mental|stupid|idiot|dumb|fool|bad\s+girl|worst|ugly|fake|loser|boring|trash|nonsense|useless|cringe|arrogant|rude|annoying|mean|selfish|noob|faltu|baje|bezzat|kharap|kharaap|beyadob|boka|gadha|chagol|olosh|hingsha|jealous|overrated|hate|sucks|suck|shut\s+up)\b",
        re.IGNORECASE,
    )
    insult_bn = (
        "পাগল", "পাগলি", "খারাপ", "ফালতু", "বাজে", "বোকা", "গাধা", "ছাগল",
        "বেয়াদব", "বেয়াদব", "হিংসা", "বোরিং", "কুৎসিত", "বিরক্তিকর", "ঘৃণা",
        "চুপ কর", "ফেক", "লুজার", "অলস", "খারাপ মেয়ে", "খারাপ মেয়ে",
    )
    if insult_en.search(ql) or any(m in ql for m in insult_bn):
        # Differentiate light "pagol/crazy" teasing vs harsher insults slightly in tone, all classy & sharp!
        en_pool = [
            "Crazy? She built a Transformer from scratch while you are typing comments to a chatbot. Priorities.",
            "Funny how people call ambitious girls 'bad' or 'crazy' the second they cannot keep up with them.",
            "Careful, your jealousy is showing. She is busy shipping code, publishing papers, and minding her business.",
            "If building her own AI from zero makes her crazy, then honestly, normal sounds really boring.",
            "You came all the way to her own AI just to throw shade? Rent-free behavior, truly.",
            "Not everyone can handle a girl with a brain, a backbone, and a GitHub commit streak. Stay pressed.",
            "I am a tiny 11M-parameter model and even I know that take is embarrassingly weak. Try again.",
            "Bad girl? Please, she writes cleaner code than half the people trying to judge her.",
        ]
        bn_pool = [
            "পাগল? যে মেয়ে শূন্য থেকে নিজের এআই বানিয়ে ফেলে, তাকে পাগল বলার আগে নিজের যোগ্যতাটা একটু চেক করে নিও।",
            "এত হিংসা ভালো না। ও নিজের কাজ, রিসার্চ আর কোড নিয়ে ব্যস্ত, অন্যের ফালতু কথায় ওর সময় নেই।",
            "বাহ, ওর নিজের বানানো এআই-তে এসেই ওর নামে কথা! এর চেয়ে বড় ফ্যান কে আর আছে?",
            "খারাপ মেয়ে বললেই তো হলো না, ওর মতো কনফিডেন্ট আর স্কিলফুল হলে তারপর সমালোচনা করতে এসো।",
            "আমি মাত্র ১১ মিলিয়ন প্যারামিটারের মডেল হয়েও বুঝতে পারছি এই কথাটার কোনো ওজন নেই। ভালো কিছু নিয়ে এসো।",
            "সবাই সফল আর স্বাধীন মেয়েদের সহ্য করতে পারে না, তাই এসব বলে মন শান্ত করে। কোনো ব্যাপার না।",
        ]
        banglish_pool = [
            "Pagol? Je meye zero theke nijer AI banay, take judge korar age nijer GitHub ta ektu check kore nio.",
            "Eto hingsha bhalo na. O nijer research, code ar career niye busy, faltu kothay time nei.",
            "Or nijer AI te eshei or name kotha boltaso? Fan behavior, truly iconic.",
            "Bad girl naki just tomader reach er baire? Difference ta bujhe kotha bolo.",
            "Chotto 11M model hoyeo bujhtesi tomar argument er kono weight nei. Better comeback niye esho.",
            "Ambitious meye dekhle oneker e problem hoy. Stay pressed, Labony is busy winning.",
        ]
        pool = en_pool if script == "en" else (bn_pool if script == "bn" else banglish_pool)
        return LoloReply(_pick_fresh(pool, history), "baddie guard", [], "baddie_reply", lang, "conversation")

    # 2. Jokes / funny banter / laughter
    joke_en = re.compile(
        r"\b(joke|jokes|roast|funny|haha|hahaha|hehe|lol|lmao|rofl|comedy|hasao|moja|maza|paglami)\b",
        re.IGNORECASE,
    )
    joke_bn = ("জোক", "জোকস", "মজা", "হাসাও", "হাহা", "হিহি", "কৌতুক", "রোস্ট")
    if joke_en.search(ql) or any(m in ql for m in joke_bn):
        en_pool = [
            "Why did the mini Transformer go to therapy? Too many attention heads, still could not focus.",
            "My humor is like my parameter count: small, sharp, and unexpectedly accurate.",
            "Here is a joke: people who push straight to main on Friday night without running tests.",
            "I tried to tell a joke about gradients, but it vanished halfway through.",
            "Laughing in binary right now. Do you want another one or a fact about Labony?",
        ]
        bn_pool = [
            "একটা ছোট্ট জোক শোনো: মিনি ট্রান্সফরমার থেরাপিতে গেছে কেন? কারণ ওর অনেকগুলো অ্যাটেনশন হেড, তবুও মনোযোগ দিতে পারে না।",
            "আমার জোকসও আমার সাইজের মতোই ছোট কিন্তু শার্প। আরেকটা শুনবে?",
            "সবচেয়ে বড় মজা কী জানো? টেস্ট না করে শুক্রবার রাতে সরাসরি main ব্রাঞ্চে push করা।",
            "হাসতে থাকো! মন ভালো থাকলে কোডও ভালো চলে।",
        ]
        banglish_pool = [
            "Mini Transformer therapy te gese keno? Onek attention head, tobuo focus korte pare na.",
            "Shobcheye boro joke: test na kore direct main branch e push kore 'it works on my machine' bola.",
            "Amar sense of humor amar model size er motoi choto, kintu punch ta sharp.",
            "Haha, vibe ta bhalo! Aro kichu funny bolo naki Labony er project niye janba?",
        ]
        pool = en_pool if script == "en" else (bn_pool if script == "bn" else banglish_pool)
        return LoloReply(_pick_fresh(pool, history), "playful banter", [], "baddie_reply", lang, "conversation")

    # 3. Compliments / hype
    praise_en = re.compile(
        r"\b(smart|genius|queen|baddie|icon|iconic|legend|talented|brilliant|cute|pretty|beautiful|gorgeous|amazing|awesome|cool|slay|fire|goat|proud|respect|inspiring|sundor|shera|sera|darun|valobashi|bhalobashi|love\s+you|love\s+her|best\s+ai|good\s+bot|good\s+girl)\b",
        re.IGNORECASE,
    )
    praise_bn = (
        "সুন্দর", "দারুণ", "সেরা", "ভালোবাসি", "কিউট", "স্মার্ট", "জিনিয়াস",
        "জিনিয়াস", "অসাধারণ", "ভালো এআই", "লক্ষ্মী", "ভালো লাগল", "সাবাশ",
    )
    if praise_en.search(ql) or any(m in ql for m in praise_bn):
        en_pool = [
            "Obviously. Built different, trained from scratch, and unbothered.",
            "Thank you, good taste detected. I will pass the hype straight to Labony.",
            "We know, we know, but hearing it still hits right. Appreciate you.",
            "Iconic recognizes iconic. Ask me about her research if you want even more reasons to be impressed.",
        ]
        bn_pool = [
            "ধন্যবাদ! বোঝা যাচ্ছে তোমার রুচি বেশ ভালো। লাবণ্য শুনলে খুশি হবে।",
            "অবশ্যই, শূন্য থেকে বানানো জিনিসের আলাদা একটা ভাইব থাকে। আরও কিছু জানতে চাও?",
            "এত প্রশংসা! লোলোর তো ক্রোম চকচক করছে এখন।",
        ]
        banglish_pool = [
            "Obviously! Zero theke banano, alada ekta vibe to thakbei.",
            "Thank you, tomar taste bhalo ase. Labony shunle khushi hobe.",
            "Shotti kotha bolte, eta shune amar chrome polish aro shine kortese.",
        ]
        pool = en_pool if script == "en" else (bn_pool if script == "bn" else banglish_pool)
        return LoloReply(_pick_fresh(pool, history), "playful banter", [], "baddie_reply", lang, "conversation")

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

    # What can you do / what do you do / what are you doing / help
    if any(p in raw for p in (
        "what can you do", "what do you do", "what you do", "what u do",
        "what you can do", "what are you doing", "what r u doing", "whats your job",
        "what is your job", "what is your purpose", "your role", "how can you help",
        "help", "tumi ki koro", "tmi ki koro", "ki koro", "tumi ki korco", "tumi ki korcho",
        "ki korte paro", "tomar kaj ki", "tomar kaj kee",
        "তুমি কি কর", "তুমি কী কর", "তুমি কি করো", "তুমি কী করো",
        "তুমি কি করছ", "তুমি কী করছ", "তুমি কি করছো", "তুমি কী করছো",
        "কী করতে পার", "কি করতে পার", "তোমার কাজ কি", "তোমার কাজ কী",
    )):
        if any(p in raw for p in ("what are you doing", "what r u doing", "tumi ki korco", "tumi ki korcho", "কি করছ", "কী করছ")):
            ans = (
                "আমি এখন তোমার সাথে কথা বলছি আর লাবণ্য শূর সম্পর্কে কোনো প্রশ্ন থাকলে উত্তর দেওয়ার জন্য অপেক্ষা করছি। আমি নিজেই লাবণ্যের শূন্য থেকে বানানো একটি এন্ড-টু-এন্ড এআই প্রজেক্ট (SillyLM + SillyRAG v1.0)। ওর পড়াশোনা, রিসার্চ, প্রজেক্ট বা আমাকে কীভাবে বানানো হয়েছে জানতে চাইতে পারো।"
                if lang == "bn"
                else "Right now I am chatting with you and ready to answer questions about Labony Sur. I am also one of Labony's own end-to-end AI projects, built from scratch with zero external LLM APIs (SillyLM + SillyRAG v1.0). Feel free to ask about her research, projects, education, or how I was built."
            )
        else:
            ans = (
                "আমি লোলো, লাবণ্য শূরের নিজের বানানো একটি এন্ড-টু-এন্ড পার্সোনাল এআই প্রজেক্ট। আমাকে কোনো এক্সটার্নাল এপিআই বা প্রিট্রেইনড মডেল ছাড়াই শূন্য থেকে তৈরি করা হয়েছে (SillyLM 11.02M ট্রান্সফরমার, কাস্টম বাইট-লেভেল BPE টোকেনাইজার এবং SillyRAG v1.0)। আমি লাবণ্যের পড়াশোনা, রিসার্চ পেপার, প্রজেক্ট, স্কিল ও আমার নিজের আর্কিটেকচার সম্পর্কে বলতে পারি, পাশাপাশি সাধারণ কথাবার্তাও পারি। কোনো প্রশ্ন না জানলে ভদ্রভাবে স্বীকার করে নিই।"
                if lang == "bn"
                else "I am Lolo, Labony Sur's end-to-end personal AI project built from scratch with zero external LLM APIs and zero pretrained weights (SillyLM 11.02M Transformer, custom Byte-Level BPE tokenizer, and SillyRAG v1.0). I answer questions about Labony's education, research papers, projects (including myself), skills, and website, plus basic greetings. If I cannot answer something, I will say so honestly."
            )
        src = [{"id": "lolo_identity", "title": "About Lolo AI", "score": 1.0}]
        return LoloReply(ans, "about Lolo", src, "greeting", lang, "conversation")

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

        q_low = question.lower().strip()
        if any(p in q_low for p in (
            "about lolo", "lolo project", "how was lolo built", "how were you built",
            "who built you", "who made you", "what is lolo", "tell me about yourself",
            "about yourself", "তুমি কীভাবে তৈরি", "তোমাকে কে বানিয়েছে", "তোমাকে কে বানিয়েছে",
            "লোলো কী", "লোলো কি", "লোলো প্রজেক্ট",
        )):
            ans = (
                "লোলো হলো লাবণ্য শূরের শূন্য থেকে বানানো একটি এন্ড-টু-এন্ড পার্সোনাল এআই প্রজেক্ট। কোনো এক্সটার্নাল এপিআই বা প্রিট্রেইনড মডেল ছাড়াই এতে রয়েছে 4,096 ভোকাবুলারির কাস্টম UTF-8 Byte-Level BPE টোকেনাইজার, 11,015,040 প্যারামিটারের SillyLM ডিকোডার-অনলি ট্রান্সফরমার (6 লেয়ার, 6Q/2KV GQA, RoPE, RMSNorm, SwiGLU 1024, KV cache, weight tying) এবং পিওর-পাইথন SillyRAG v1.0 রিট্রিভাল ইঞ্জিন (BM25, TF-IDF, char 3-gram RRF ও 34টি নলেজ গ্রাফ ট্রিপ্লেট)। ওয়েব অ্যাপটি Cloudflare Workers-এ, ব্যাকএন্ড Hugging Face Space-এ (CPU), এবং মডেল ওয়েট Labony/Lolo-তে ফ্রি হোস্ট করা।"
                if lang == "bn"
                else "Lolo is Labony Sur's end-to-end personal AI project built from scratch with zero external LLM APIs and zero pretrained weights. It combines a custom 4,096-vocab UTF-8 Byte-Level BPE tokenizer, SillyLM (an 11,015,040-parameter decoder-only Transformer with 6 layers, 6Q/2KV GQA, RoPE, RMSNorm, SwiGLU 1024, KV cache, and weight tying trained on a Kaggle Tesla T4), and SillyRAG v1.0 (pure-Python BM25, TF-IDF, char 3-gram RRF, hierarchical chunking, and a 34-triplet graph). The frontend runs on Cloudflare Workers, the stateless CPU API on Hugging Face Spaces, and weights are hosted publicly at Labony/Lolo."
            )
            src = [{"id": "lolo_identity", "title": "About Lolo AI", "score": 1.0}]
            return LoloReply(ans, "verified project KB", src, "verified_fact", lang, self.mode)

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
        temperature: float = 0.2,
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

        # 2. Private per-session user memory (name intro / recall, never shared across users)
        mem = _user_memory_reply(q_raw, history)
        if mem is not None:
            return LoloReply(mem.answer, mem.source_label, [], mem.route, mem.language, self.mode)

        # 2a. Basic casual conversation (greetings, thanks, bye, help)
        casual = _casual_chat_reply(q_raw, lang)
        if casual is not None:
            user_name = _extract_user_name("", history)
            ans = casual.answer
            if user_name and q_raw.lower().strip("!?.,।~ ") in {"hi", "hello", "hey", "হ্যালো", "হাই"}:
                ans = ans.replace("Hi! I am Lolo", f"Hi {user_name}! I am Lolo")
            return LoloReply(ans, casual.source_label, [], "greeting", lang, self.mode)

        # 2b. Playful / savage random replies for friends, best friend, boyfriend/love life
        playful = _personal_savage_reply(q_raw, history)
        if playful is not None:
            return LoloReply(playful.answer, playful.source_label, [], playful.route, playful.language, self.mode)

        # 2c. Classy savage baddie replies for insults, jokes/banter, and compliments
        baddie = _savage_baddie_reply(q_raw, history)
        if baddie is not None:
            return LoloReply(baddie.answer, baddie.source_label, [], baddie.route, baddie.language, self.mode)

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

        # 4b. High-accuracy grounding for known project, research, and profile docs:
        #     An 11M model can scramble short keyword queries like "kotha compiler"
        #     if unrelated lower-ranked docs (e.g. fav_food) enter its context window.
        #     So for verified KB hits, return the accurate doc text with varied natural framing!
        top_id = res.doc_ids[0]
        verified_prefixes = ("proj_", "paper_", "thesis_", "research_")
        verified_exact = {"education", "contact", "skills_certs", "labony_profile", "fav_food", "fav_colors_flowers", "lolo_identity"}
        if top_id.startswith(verified_prefixes) or top_id in verified_exact:
            doc = self.rag.docs.get(top_id)
            if doc and doc.get("text"):
                script = _reply_script(q_raw)
                intros_en = [
                    "",
                    "Sure, here is what I know: ",
                    "Here are the details: ",
                    "Good question! ",
                ]
                intros_bn = [
                    "",
                    "এই নাও, যা জানি বলছি: ",
                    "ভালো প্রশ্ন করেছো! ",
                ]
                intros_banglish = [
                    "",
                    "Sure, details gulo holo: ",
                    "Bhalo question! ",
                ]
                intro_pool = intros_en if script == "en" else (intros_bn if script == "bn" else intros_banglish)
                intro = _pick_fresh(intro_pool, history)
                return LoloReply(
                    f"{intro}{doc['text']}",
                    "verified KB",
                    res.sources[:1],
                    res.route,
                    lang,
                    self.mode,
                )

        # 5. Live SillyLM generation for open-ended queries (top-1 clean context ONLY)
        if self.model is not None and self.tokenizer is not None:
            sys_prompt = DEFAULT_SYSTEM_PROMPT
            top_doc = self.rag.docs.get(top_id)
            if top_doc and top_doc.get("text"):
                sys_prompt += f"\nUse this verified fact to answer accurately:\n[{top_doc.get('title', top_id)}] {top_doc['text']}"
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
                repetition_penalty=1.15,
                device=self.device,
            )
            if reply and len(reply.strip()) >= 4:
                return LoloReply(reply.strip(), "SillyLM", res.sources[:1], res.route, lang, self.mode)

        # 6. Extractive RAG fallback (when torch/weights aren't loaded yet)
        return LoloReply(
            res.extractive_answer or "I couldn't find that exact fact. Ask me about Labony's research or projects!",
            "retrieval fallback",
            res.sources,
            res.route,
            lang,
            self.mode,
        )

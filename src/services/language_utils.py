"""Language detection utilities for English, Hinglish, and Hindi caller turns."""

from __future__ import annotations

import re
from typing import Optional

HINGLISH_MARKERS = {
    "hai", "hain", "ho", "hun", "hoon", "kar", "karo", "karke", "kijiye",
    "karoon", "karunga", "karungi", "kya", "kaise", "kaun", "kaunsa", "kitne",
    "kitni", "kitna", "kab", "kahan", "nahi", "nhi", "haan", "han", "hanji",
    "haanji", "ji", "mera", "mere", "meri", "mujhe", "hum", "hamara", "aap",
    "aapka", "aapki", "aapke", "paas", "nazdeek", "chahiye", "bimaar", "bimari",
    "tabiyat", "takleef", "dard", "bukhar", "saans", "khoon", "behosh",
    "madad", "batayein", "batao", "bataiye", "khula", "khuli", "bhej", "bhejo",
    "namaste", "namaskar", "suniye", "ruko", "mein", "par", "se", "ko", "ka",
    "ki", "ke", "aur", "ya", "abhi", "turant", "accha", "theek", "thik",
    "bohut", "bahut", "teekha", "tej", "pasina", "ghabrahat", "sine", "chhati",
    "papa", "mummy", "beta", "beti", "patni", "dikhana", "mila", "milega",
    "chalta", "raha", "rahi", "rahe", "gaya", "gayi", "gaye", "hogaya",
}

NEUTRAL_GREETINGS = {"hi", "hello", "hey", "hii", "hlo", "good morning", "good afternoon", "good evening"}


def detect_user_language(
    text: str,
    preferred_language: Optional[str] = None,
    fallback: str = "en",
) -> str:
    """Detect `'en'` vs `'hinglish'` from text and optional user/session preference."""
    pref = (preferred_language or "").strip().lower()
    if pref in {"en", "en-in", "en-us", "english"}:
        return "en"
    if pref in {"hi", "hi-in", "hindi", "hinglish"}:
        return "hinglish"

    raw = (text or "").strip()
    if not raw:
        return fallback
    if re.search(r"[\u0900-\u097f]", raw):
        return "hinglish"

    cleaned = re.sub(r"[^a-z0-9\s]", " ", raw.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned in NEUTRAL_GREETINGS:
        return "en"

    tokens = set(cleaned.split())
    if tokens & HINGLISH_MARKERS:
        return "hinglish"
    return "en"

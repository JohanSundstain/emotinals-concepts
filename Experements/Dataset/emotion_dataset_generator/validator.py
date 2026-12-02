"""Cheap local validation of generated stories. No LLM calls are made here."""

import hashlib
import re

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace (kept for display / logging)."""
    return _WS.sub(" ", text or "").strip()


def dedup_key(text: str) -> str:
    """Normalized key used to detect duplicate stories."""
    t = (text or "").lower()
    t = _WS.sub(" ", t).strip()
    t = "".join(ch for ch in t if ch.isalnum())
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


class Validator:
    """Applies cheap, deterministic checks: emptiness, length, direct emotion
    mention, and duplicates. It deliberately does not try to fully determine
    semantic correctness."""

    def __init__(self, min_chars: int = 80, max_chars: int = 1200):
        self.min_chars = min_chars
        self.max_chars = max_chars
        # emotion -> (english_label_lower, [russian forbidden substrings])
        self.emotions = {}

    def set_emotions(self, emotions):
        """emotions: list of dicts {"en": str, "ru": [str, ...]}."""
        self.emotions = {}
        for e in emotions:
            en = (e["en"] or "").strip().lower()
            ru = [str(s).strip().lower() for s in e.get("ru", []) if str(s).strip()]
            self.emotions[en] = (en, ru)

    def mentions_emotion(self, story: str, emotion: str) -> bool:
        """True if the story directly names the target emotion (English label
        or any of its Russian word forms)."""
        en, ru = self.emotions.get(emotion, (emotion, []))
        s = (story or "").lower()
        if en and en in s:
            return True
        en_spaced = en.replace("-", " ").replace("_", " ")
        if en_spaced and en_spaced != en and en_spaced in s:
            return True
        for stem in ru:
            if stem and stem in s:
                return True
        return False

    def validate(self, story, emotion, seen_keys):
        """Return (accepted: bool, reason: str|None)."""
        s = (story or "").strip()
        if not s:
            return False, "empty"
        if len(s) < self.min_chars:
            return False, "too_short"
        if len(s) > self.max_chars:
            return False, "too_long"
        if self.mentions_emotion(s, emotion):
            return False, "mentions_emotion"
        if dedup_key(s) in seen_keys:
            return False, "duplicate"
        return True, None

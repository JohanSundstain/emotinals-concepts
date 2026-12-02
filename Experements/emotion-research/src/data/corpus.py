"""Corpus preparation and validation (Stage 0b / 3 / 4).

Artifacts (see ``docs/INTERFACES.md`` -> "Corpus artifacts")::

    data/neutral/neutral.jsonl                 {"id","text","source"}
    data/validation/goemotions_en.jsonl        {"id","text","labels","source"}
    data/validation/goemotions_ru.jsonl        {"id","text","labels","source"}
    data/validation/validation_generated.jsonl {"id","emotion","style","text"}
    data/validation/corpus_meta.json           provenance / counts / hashes / checks

Three corpora are built here:

1. **Neutral corpus** (Russian, ~2000 texts) for PCA debiasing of the emotion
   vectors.  Source: Russian Wikipedia (``wikimedia/wikipedia``, config
   ``20231101.ru``) read with HTTP range requests (only a few parquet row
   groups are fetched, not the whole 0.6 GB shard).  Coherent 60-260 Qwen3-token
   fragments are taken from paragraphs of articles about technology, nature,
   geography and procedures.  A fragment is rejected if it contains any of the
   443 Russian emotion stems from
   ``Dataset/emotion_dataset_generator/emotions.json`` (all 171 emotions), an
   English emotion label, an exclamation/question mark, or too much
   non-Cyrillic/digit content.  Duplicates are removed with the same
   normalisation the dataset generator uses (``validator.dedup_key``).
   A prompt-based fallback (``src/data/prompts/neutral_prompts.json``) is
   implemented for the case when HF is unreachable; the generation itself is
   deferred to the Lead's API (``neutral --source prompts``).

2. **Validation corpus A** (human, external): GoEmotions (English,
   ``google-research-datasets/go_emotions``, Apache-2.0) and its Russian
   translation (``seara/ru_go_emotions``, MIT).  Balanced sample of the 27
   emotions (single-label examples) plus random neutral ("no label") examples.

3. **Validation corpus B** (generated): for each of the 171 emotions, n texts
   (default 2) in five styles, 100-200 Qwen3 tokens, emotion expressed
   implicitly and never named.  The plan/prompts/API client live here; the
   actual generation is run by the Lead against the OpenAI-compatible endpoint
   (``generated`` subcommand of ``scripts/07_prepare_corpora.py``).  This works
   on CPU only - no GPU/model loading happens in this module.

Everything is deterministic given the seed and the upstream dataset revision.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import string
import time
from collections import Counter
from typing import Any, Iterable, Iterator, Sequence

from src.utils.common import (
    PROJECT_ROOT,
    iter_jsonl,
    load_json,
    now_iso,
    save_json,
    sha256_file,
)

log = logging.getLogger("corpus")

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PROMPTS_DIR = os.path.join(PROJECT_ROOT, "src", "data", "prompts")

NEUTRAL_DIR = os.path.join(DATA_DIR, "neutral")
VALIDATION_DIR = os.path.join(DATA_DIR, "validation")
NEUTRAL_PATH = os.path.join(NEUTRAL_DIR, "neutral.jsonl")
NEUTRAL_STATS_PATH = os.path.join(NEUTRAL_DIR, "neutral_stats.json")
NEUTRAL_PLAN_PATH = os.path.join(NEUTRAL_DIR, "neutral_plan.jsonl")
GOEMOTIONS_EN_PATH = os.path.join(VALIDATION_DIR, "goemotions_en.jsonl")
GOEMOTIONS_RU_PATH = os.path.join(VALIDATION_DIR, "goemotions_ru.jsonl")
VALIDATION_GENERATED_PATH = os.path.join(VALIDATION_DIR, "validation_generated.jsonl")
GENERATION_PLAN_PATH = os.path.join(VALIDATION_DIR, "validation_generated_plan.jsonl")
CORPUS_META_PATH = os.path.join(VALIDATION_DIR, "corpus_meta.json")

NEUTRAL_PROMPTS_PATH = os.path.join(PROMPTS_DIR, "neutral_prompts.json")
GENERATION_PROMPTS_PATH = os.path.join(PROMPTS_DIR, "generation_prompts.json")

# /work in the GPU container; the repository in the user's workspace also has a
# sibling ``Dataset`` directory, so relative fallbacks are tried as well.
EMOTIONS_JSON_CANDIDATES = [
    os.environ.get("EMOTIONS_JSON", ""),
    "/work/Dataset/emotion_dataset_generator/emotions.json",
    os.path.join(PROJECT_ROOT, "..", "Dataset", "emotion_dataset_generator", "emotions.json"),
    os.path.join(PROJECT_ROOT, "Dataset", "emotion_dataset_generator", "emotions.json"),
]

DEFAULT_TOKENIZER_PATH = "/app/model"

# Neutral corpus definitions
NEUTRAL_TOKEN_MIN = 60
NEUTRAL_TOKEN_MAX = 260
NEUTRAL_TARGET_TOKENS = (120, 220)  # preferential window (config/data.yaml)
NEUTRAL_MAX_PER_ARTICLE = 2
NEUTRAL_GENERAL_POOL_MAX = 2000
NEUTRAL_TARGET_CATEGORIES = ("technology", "nature", "geography", "procedure")

# Wikipedia source (snapshot pinned to the revision observed when the corpora
# were built; the revision is recorded in corpus_meta.json).
WIKI_REPO = "wikimedia/wikipedia"
WIKI_CONFIG = "20231101.ru"
WIKI_SHARDS_TOTAL = 21
WIKI_REVISION = None  # resolved at runtime via the HF API when possible
WIKI_PARQUET_URL = (
    "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/"
    "{config}/train-{shard:05d}-of-{total:05d}.parquet"
)
WIKI_DEFAULT_SHARDS = (0, 3, 6, 9, 12, 15, 18)
WIKI_DEFAULT_ROW_GROUPS = (0,)
WIKI_EXTRA_ROW_GROUPS = (46, 92)  # used only if the first batch is not enough

GOEMOTIONS_REPOS = {
    "en": "google-research-datasets/go_emotions",
    "ru": "seara/ru_go_emotions",
}
GOEMOTIONS_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
]
GOEMOTIONS_EMOTIONS = [label for label in GOEMOTIONS_LABELS if label != "neutral"]
GOEMOTIONS_NEUTRAL = "neutral"
GOEMOTIONS_DEFAULT_N_PER_EMOTION = 20
GOEMOTIONS_DEFAULT_N_NEUTRAL = 200
GOEMOTIONS_TEXT_MIN_CHARS = 20
GOEMOTIONS_TEXT_MAX_CHARS = 700
GOEMOTIONS_BAD_CYRILLIC_RATIO = 0.30  # reject RU rows that are not Russian

# Generated corpus B
GENERATION_STYLES = (
    "diary",
    "dialogue",
    "news",
    "third-person narrative",
    "first-person monologue",
)
GENERATION_TOKEN_TARGET = (100, 200)
GENERATION_TOKEN_ACCEPT = (80, 320)
GENERATION_N_PER_EMOTION = 2

# Source provenance block (factual metadata used by corpus_meta.json).
SOURCES: dict[str, dict] = {
    "wikipedia_ru": {
        "kind": "human, encyclopedic",
        "repo": WIKI_REPO,
        "config": WIKI_CONFIG,
        "url": "https://huggingface.co/datasets/wikimedia/wikipedia",
        "homepage": "https://ru.wikipedia.org",
        "license": "cc-by-sa-3.0 + gfdl (dataset card); Wikipedia text is additionally available under CC BY-SA 4.0",
        "attribution": "Wikipedia contributors, Russian Wikipedia",
        "sampling": "parquet row groups fetched with HTTP range requests (no full shard download)",
    },
    "goemotions_en": {
        "kind": "human, Reddit comments (English)",
        "repo": GOEMOTIONS_REPOS["en"],
        "config": "simplified",
        "url": "https://huggingface.co/datasets/google-research-datasets/go_emotions",
        "paper": "Demszky et al., GoEmotions: A Dataset of Fine-Grained Emotions (ACL 2020)",
        "license": "apache-2.0",
        "splits_used": ["train", "validation", "test"],
    },
    "goemotions_ru": {
        "kind": "machine translation of human-labelled Reddit comments (Russian)",
        "repo": GOEMOTIONS_REPOS["ru"],
        "config": "simplified",
        "url": "https://huggingface.co/datasets/seara/ru_go_emotions",
        "license": "mit (translation); original GoEmotions apache-2.0",
        "splits_used": ["train", "validation", "test"],
        "translation_field": "ru_text",
    },
    "validation_generated": {
        "kind": "synthetic, generated by the model under study",
        "model": "Qwen/Qwen3-32B-FP8",
        "api": "OpenAI-compatible /v1/chat/completions",
        "license": "model outputs; Qwen3-32B-FP8 is apache-2.0",
        "note": "same model that produced the 205,200-story training corpus -> not an independent human annotation",
    },
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

_WS_RE = re.compile(r"\s+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")
_CYR_RE = re.compile(r"[а-яёА-ЯЁ]")
_LAT_RE = re.compile(r"[a-zA-Z]")
_DIGIT_RE = re.compile(r"\d")
_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_FENCE_RE = re.compile(r"^```(?:[a-zA-Z]*)\s*|\s*```$")
_QUOTES = ("«", "»", '"', "“", "”", "„", "''", "`")


def normalize_ws(text: str) -> str:
    """Collapse all whitespace runs and strip."""
    return _WS_RE.sub(" ", text or "").strip()


def dedup_key(text: str) -> str:
    """Same normalisation as the dataset generator's duplicate detector."""
    t = (text or "").lower()
    t = _WS_RE.sub(" ", t).strip()
    t = "".join(ch for ch in t if ch.isalnum())
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def ratio(pattern: re.Pattern, text: str) -> float:
    text = text or ""
    if not text:
        return 0.0
    return len(pattern.findall(text)) / len(text)


def cyrillic_ratio(text: str) -> float:
    letters = [c for c in (text or "") if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if "а" <= c.lower() <= "я" or c.lower() == "ё") / len(letters)


def latin_ratio(text: str) -> float:
    letters = [c for c in (text or "") if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if "a" <= c.lower() <= "z") / len(letters)


def digit_ratio(text: str) -> float:
    text = text or ""
    if not text:
        return 0.0
    return len(_DIGIT_RE.findall(text)) / len(text)


def count_tokens(tokenizer, text: str) -> int:
    """Number of Qwen3 tokens for ``text`` (no special tokens).

    ``tokenizer=None`` falls back to a rough character heuristic so that the
    module stays usable on hosts without the model snapshot.
    """
    if tokenizer is None:
        return max(1, int(len(text) / 3))
    return len(tokenizer(text or "", add_special_tokens=False)["input_ids"])


def load_tokenizer(path: str | None = DEFAULT_TOKENIZER_PATH):
    """Load the Qwen3 tokenizer on CPU (never the model)."""
    path = path or DEFAULT_TOKENIZER_PATH
    if not path or not os.path.isdir(path):
        log.warning("tokenizer path not found: %r -> using character heuristic", path)
        return None
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    log.info("loaded tokenizer from %s (vocab %s)", path, getattr(tok, "vocab_size", "?"))
    return tok


def write_jsonl(records: Iterable[dict], path: str) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def read_jsonl(path: str) -> list[dict]:
    return list(iter_jsonl(path))


def file_sha256(path: str) -> str:
    return sha256_file(path)


def _jitter(seed: int, name: str) -> random.Random:
    """Deterministic RNG derived from a global seed and a purpose string."""
    return random.Random(f"{seed}:{name}")


# ---------------------------------------------------------------------------
# Emotion stems / mentions
# ---------------------------------------------------------------------------

def find_emotions_path(path: str | None = None) -> str:
    for cand in ([path] if path else []) + EMOTIONS_JSON_CANDIDATES:
        if cand and os.path.isfile(cand):
            return cand
    raise FileNotFoundError(
        "emotions.json not found; tried: %s" % EMOTIONS_JSON_CANDIDATES
    )


def load_emotions(path: str | None = None) -> list[dict]:
    data = load_json(find_emotions_path(path))
    if not isinstance(data, list) or not data:
        raise ValueError("emotions.json must be a non-empty list")
    return data


class EmotionFilter:
    """Detects emotion words using the project's 171-emotion Russian stem list.

    Matching follows ``Dataset/emotion_dataset_generator/validator.py``: a stem
    is a lower-case substring; a text is "emotional" if any stem of any emotion
    occurs in it.  English labels are additionally matched as whole words.
    """

    def __init__(self, emotions: Sequence[dict] | None = None, path: str | None = None,
                 include_english: bool = True):
        self.emotions = list(emotions) if emotions is not None else load_emotions(path)
        self.by_emotion: dict[str, list[str]] = {}
        stem_to_emotions: dict[str, set[str]] = {}
        for item in self.emotions:
            en = str(item.get("en", "")).strip().lower()
            stems = [str(s).strip().lower() for s in item.get("ru", []) if str(s).strip()]
            self.by_emotion[en] = stems
            for stem in stems:
                stem_to_emotions.setdefault(stem, set()).add(en)
        self.stem_to_emotions = {k: sorted(v) for k, v in stem_to_emotions.items()}
        self.stems = sorted(self.stem_to_emotions, key=len, reverse=True)
        self.include_english = include_english
        self._stem_re = (
            re.compile("|".join(re.escape(s) for s in self.stems)) if self.stems else None
        )
        self._en_re = None
        if include_english:
            ens = sorted(self.by_emotion, key=len, reverse=True)
            if ens:
                self._en_re = re.compile(
                    r"(?<![a-z])(" + "|".join(re.escape(e) for e in ens) + r")(?![a-z])",
                    re.IGNORECASE,
                )

    # -- queries ---------------------------------------------------------
    def matched_stems(self, text: str) -> list[str]:
        low = (text or "").lower()
        if not low or self._stem_re is None:
            return []
        return [m.group(0) for m in self._stem_re.finditer(low)]

    def matched_emotions(self, text: str) -> list[str]:
        low = (text or "").lower()
        found: set[str] = set()
        if self._stem_re is not None:
            for m in self._stem_re.finditer(low):
                found.update(self.stem_to_emotions.get(m.group(0), ()))
        if self._en_re is not None:
            for m in self._en_re.finditer(low):
                found.add(m.group(1).lower())
        return sorted(found)

    def contains_emotion(self, text: str) -> bool:
        low = (text or "").lower()
        if not low:
            return False
        if self._stem_re is not None and self._stem_re.search(low):
            return True
        if self._en_re is not None and self._en_re.search(low):
            return True
        return False

    def mentions(self, text: str, emotion: str) -> bool:
        """True if the text directly names ``emotion`` (its stems or en label)."""
        low = (text or "").lower()
        en = str(emotion).strip().lower()
        if not low:
            return False
        for stem in self.by_emotion.get(en, ()):
            if stem and stem in low:
                return True
        if self._en_re is not None and self._en_re.search(low):
            hits = {m.group(1).lower() for m in self._en_re.finditer(low)}
            if en in hits or en.replace(" ", "-") in hits:
                return True
        return False

    def forbidden_stems(self, emotion: str) -> list[str]:
        return list(self.by_emotion.get(str(emotion).strip().lower(), []))

    def emotion_names(self) -> list[str]:
        return sorted(self.by_emotion)


# ---------------------------------------------------------------------------
# Text segmentation / chunk packing
# ---------------------------------------------------------------------------

# Paragraph markers of Wikipedia service sections; such paragraphs are dropped.
WIKI_SKIP_PARAGRAPH_MARKERS = (
    "см. также",
    "примечания",
    "литература",
    "источники",
    "библиография",
    "комментарии",
    "галерея",
    "ссылки",
    "внешние ссылки",
    "содержание",
    "перенаправление",
)
WIKI_SKIP_TITLE_MARKERS = ("значения", "список", "списки", "фильм", "альбом", "песня")


def clean_wikipedia_text(raw: str) -> str:
    """Normalise a Wikipedia article dump text.

    The 20231101 dump has wikipedia templates stripped out, which leaves
    artefacts such as empty parentheses ``( ; )`` and spaces before
    punctuation; both are repaired here.
    """
    text = (raw or "").replace("\xa0", " ").replace("\u2009", " ").replace("\u202f", " ")
    text = re.sub(r"\(\s*[;,]?\s*\)", "", text)
    text = text.replace("( )", "").replace("()", "")
    text = re.sub(r"\s+([,.;:])", r"\1", text)      # "слово , слово" -> "слово, слово"
    text = re.sub(r"([,;:])\1+", r"\1", text)        # ",," -> ","
    text = _WS_RE.sub(" ", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    """Very cheap sentence splitter adequate for encyclopedic prose."""
    text = normalize_ws(text)
    if not text:
        return []
    parts = _SENT_SPLIT_RE.split(text)
    out: list[str] = []
    for part in parts:
        s = part.strip()
        if len(s) >= 25:
            out.append(s)
    return out


def pack_paragraph(
    paragraph: str,
    tokenizer,
    hard_min: int = NEUTRAL_TOKEN_MIN,
    target_max: int = NEUTRAL_TARGET_TOKENS[1],
    hard_max: int = NEUTRAL_TOKEN_MAX,
) -> list[str]:
    """Pack whole sentences of one paragraph into ~120-220 token fragments.

    Long paragraphs are partitioned into balanced pieces (at sentence
    boundaries) instead of greedy first-fill, so the token distribution stays
    close to the configured target window [120, 220] while every fragment is
    still a coherent, sentence-aligned excerpt.
    """
    sentences = split_sentences(clean_wikipedia_text(paragraph))
    if not sentences:
        return []
    if tokenizer is not None:
        enc = tokenizer(sentences, add_special_tokens=False)["input_ids"]
        lens = [len(ids) for ids in enc]
    else:
        lens = [count_tokens(None, s) for s in sentences]
    total = sum(lens)
    if total < hard_min:
        return []
    if total <= hard_max:
        return [" ".join(sentences)]

    k = max(2, (total + target_max - 1) // target_max)
    groups: list[list[str]] = [[] for _ in range(k)]
    group_tokens = [0] * k
    cum = 0
    for sent, ln in zip(sentences, lens):
        idx = min(k - 1, int((cum + ln / 2) / total * k))
        groups[idx].append(sent)
        group_tokens[idx] += ln
        cum += ln

    # merge undersized pieces into a neighbour when the result still fits;
    # otherwise drop them (a fragment shorter than 60 tokens is not used).
    merged: list[list[str]] = []
    merged_tokens: list[int] = []
    for group, ntok in zip(groups, group_tokens):
        if not group:
            continue
        if ntok < hard_min and merged and merged_tokens[-1] + ntok <= hard_max:
            merged[-1].extend(group)
            merged_tokens[-1] += ntok
        elif ntok < hard_min and not merged:
            # try to prepend to the next non-empty group later; keep for now
            merged.append(list(group))
            merged_tokens.append(ntok)
        else:
            merged.append(list(group))
            merged_tokens.append(ntok)
    # second pass: merge the leading small piece into the next one
    while len(merged) > 1 and merged_tokens[0] < hard_min and merged_tokens[0] + merged_tokens[1] <= hard_max:
        merged[1][:0] = merged[0]
        merged_tokens[1] += merged_tokens[0]
        merged.pop(0)
        merged_tokens.pop(0)
    chunks = [" ".join(group) for group, ntok in zip(merged, merged_tokens)
              if hard_min <= ntok <= hard_max]
    return chunks


# ---------------------------------------------------------------------------
# Wikipedia articles
# ---------------------------------------------------------------------------

CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "technology": [
        "технолог", "двигател", "машин", "устройств", "аппарат", "прибор",
        "электро", "компьютер", "алгоритм", "программ", "инженер", "механизм",
        "станци", "ракет", "самолёт", "самолет", "автомобил", "корабл",
        "турбин", "реактор", "станок", "инструмент", "средства связи",
        "спутник", "радар", "лазер", "робот", "процессор", "память",
    ],
    "nature": [
        "природ", "животн", "растени", "птиц", "рыб", "млекопит", "насеком",
        "лес ", "лесн", "река", "озер", "океан", "море", "климат", "погод",
        "минерал", "почв", "экосистем", "фаун", "флор", "биолог", "дерев",
        "цвет", "листв", "гриб", "моллюск", "зоолог", "ботаник", "род ",
        "вид ", "популяци", "миграци", "заповедник", "поляна",
    ],
    "geography": [
        "город", "район", "област", "стран", "государств", "регион", "деревн",
        "посёл", "посел", "остров", "полуостров", "республик", "провинци",
        "муниципал", "географ", "долин", "равнин", "перевал", "вершин",
        "берег", "пролив", "залив", "мыс ", "местечко", "село", "поселок",
        "полустан", "агломераци", "метрополитен", "мост", "туннел", "тоннел",
    ],
    "procedure": [
        "инструкци", "порядок ", "метод", "изготовлен", "производств",
        "установк", "монтаж", "сборк", "обработк", "измерен", "приготовлен",
        "этап", "операци", "процедур", "правила", "регламент", "технолог",
        "обслуживан", "эксплуатаци", "ремонт", "наладк", "проверк",
        "сортировк", "упаковк", "инструкция", "руководств",
    ],
}


def classify_article(title: str, text: str) -> str:
    """Assign a coarse neutral-topic category to an article."""
    title_low = (title or "").lower()
    head = (text or "")[:1200].lower()
    best, best_score = "general", 0
    for category in NEUTRAL_TARGET_CATEGORIES:
        score = 0
        for kw in CATEGORY_KEYWORDS[category]:
            if kw in title_low:
                score += 2
            if kw in head:
                score += 1
        if score > best_score:
            best, best_score = category, score
    return best


def article_usable(title: str, text: str) -> bool:
    title_low = (title or "").lower().strip()
    if len(text or "") < 400:
        return False
    if any(marker in title_low for marker in WIKI_SKIP_TITLE_MARKERS):
        return False
    if title_low.startswith("список"):
        return False
    if "википедия:" in title_low or "шаблон:" in title_low:
        return False
    return True


def wikipedia_paragraphs(raw: str) -> list[str]:
    """Split the article dump text into candidate paragraphs."""
    text = (raw or "").replace("\xa0", " ").replace("\u2009", " ").replace("\u202f", " ")
    text = text.replace("( )", "").replace("()", "")
    out: list[str] = []
    for block in re.split(r"\n\s*\n|\n", text):
        paragraph = normalize_ws(block)
        if len(paragraph) < 200:
            continue
        low = paragraph.lower()
        if any(marker in low for marker in WIKI_SKIP_PARAGRAPH_MARKERS):
            continue
        out.append(paragraph)
    return out


def wikipedia_parquet_url(shard: int, config: str = WIKI_CONFIG,
                          total: int = WIKI_SHARDS_TOTAL) -> str:
    return WIKI_PARQUET_URL.format(config=config, shard=shard, total=total)


def _open_parquet(source: str, block_size: int = 8 << 20):
    """Open a remote (HTTP range) or local parquet file; returns (pf, handle)."""
    import pyarrow.parquet as pq

    if source.startswith("http://") or source.startswith("https://"):
        import fsspec

        f = fsspec.open(source, "rb", block_size=block_size)
        handle = f.open()
    else:
        handle = open(source, "rb")
    return pq.ParquetFile(handle), handle


def read_wikipedia_row_group(
    shard: int,
    row_group: int,
    columns: Sequence[str] = ("id", "url", "title", "text"),
    config: str = WIKI_CONFIG,
    total: int = WIKI_SHARDS_TOTAL,
    block_size: int = 8 << 20,
    local_dir: str | None = None,
    retries: int = 3,
) -> list[dict]:
    """Read one parquet row group (~1000 articles) of the RU Wikipedia dump."""
    if local_dir:
        import glob

        pattern = os.path.join(local_dir, f"train-{shard:05d}-of-*.parquet")
        matches = sorted(glob.glob(pattern)) or sorted(
            glob.glob(os.path.join(local_dir, "*.parquet"))
        )
        if not matches:
            raise FileNotFoundError(f"no parquet for shard {shard} in {local_dir}")
        source = matches[0] if len(matches) == 1 else matches[min(shard, len(matches) - 1)]
    else:
        source = wikipedia_parquet_url(shard, config=config, total=total)
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            pf, handle = _open_parquet(source, block_size=block_size)
            try:
                if row_group >= pf.num_row_groups:
                    log.warning("row group %d >= %d for shard %d",
                                row_group, pf.num_row_groups, shard)
                    return []
                table = pf.read_row_group(row_group, columns=list(columns))
            finally:
                handle.close()
            rows = table.to_pylist()
            log.info("wikipedia shard %02d rg %02d: %d articles", shard, row_group, len(rows))
            return rows
        except Exception as exc:  # network hiccups etc.
            last = exc
            log.warning("wikipedia shard %02d rg %02d attempt %d failed: %s",
                        shard, row_group, attempt, exc)
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"cannot read wikipedia shard {shard} rg {row_group}: {last}")


def iter_interleaved(per_shard: Sequence[Sequence[dict]],
                     rng: random.Random) -> Iterator[dict]:
    """Round-robin over shuffled per-shard article lists (keeps shards mixed)."""
    shuffled = []
    for articles in per_shard:
        items = list(articles)
        rng.shuffle(items)
        shuffled.append(items)
    longest = max((len(x) for x in shuffled), default=0)
    for i in range(longest):
        for items in shuffled:
            if i < len(items):
                yield items[i]


# ---------------------------------------------------------------------------
# Neutral corpus
# ---------------------------------------------------------------------------

def neutral_chunk_ok(text: str, emotion_filter: EmotionFilter) -> tuple[bool, str]:
    """Cheap deterministic filters for a neutral fragment (no tokenization)."""
    if not text or len(text) < 120:
        return False, "too_short_chars"
    if len(text) > 1800:
        return False, "too_long_chars"
    if "!" in text or "?" in text:
        return False, "punctuation"
    low = text.lower()
    if any(marker in low for marker in WIKI_SKIP_PARAGRAPH_MARKERS):
        return False, "service_paragraph"
    if "http" in low or "www." in low or "==" in text or "{{" in text or "}}" in text:
        return False, "markup"
    if "|" in text or "\t" in text:
        return False, "table"
    if emotion_filter.contains_emotion(text):
        return False, "emotion_word"
    if cyrillic_ratio(text) < 0.80:
        return False, "not_russian"
    if latin_ratio(text) > 0.22:
        return False, "too_much_latin"
    if digit_ratio(text) > 0.04:
        return False, "digits"
    if text.count("«") + text.count("»") > 4:
        return False, "many_quotes"
    if text.count("(") > 3:
        return False, "many_parentheses"
    if re.search(r"[.,;:]{2,}", text):
        return False, "artifacts"
    if re.search(r"\(\s*[,;]?\s*\)", text):
        return False, "artifacts"
    if len(re.findall(r"\b[А-ЯЁA-Z][a-zа-яё]{1,3}\b", text)) > 8:
        return False, "too_many_abbrev"
    return True, ""


def build_neutral_corpus(
    emotion_filter: EmotionFilter,
    tokenizer,
    n_texts: int = 2000,
    seed: int = 20260101,
    article_batches: Iterable[Sequence[Sequence[dict]]] | None = None,
    max_per_article: int = NEUTRAL_MAX_PER_ARTICLE,
    general_pool_max: int = NEUTRAL_GENERAL_POOL_MAX,
    progress_every: int = 500,
    max_articles: int | None = None,
) -> tuple[list[dict], dict]:
    """Build the neutral corpus from interleaved Wikipedia article batches.

    ``article_batches`` is an iterable of batches; every batch is a sequence of
    per-shard article lists (i.e. the output of the parquet reader).  Additional
    batches are fetched lazily by the caller only if the target is not reached.
    """
    started = time.time()
    rng = _jitter(seed, "neutral")
    target_per_category = n_texts // len(NEUTRAL_TARGET_CATEGORIES)
    min_pool_target = max(50, n_texts // 20)
    pools: dict[str, list[dict]] = {c: [] for c in NEUTRAL_TARGET_CATEGORIES}
    general_pool: list[dict] = []
    seen_keys: set[str] = set()
    seen_article_ids: set[str] = set()
    reject_reasons: Counter = Counter()
    stats = {
        "batches_used": 0,
        "articles_fetched": 0,
        "articles_scanned": 0,
        "articles_usable": 0,
        "paragraphs": 0,
        "candidates": 0,
        "candidates_rejected": 0,
        "chunks_accepted": 0,
        "duplicates": 0,
        "general_pool": 0,
        "by_category": Counter(),
        "tokens": [],
        "chars": [],
    }
    def enough() -> bool:
        total = sum(len(pools[c]) for c in NEUTRAL_TARGET_CATEGORIES)
        return (total >= int(n_texts * 1.25)
                and all(len(pools[c]) >= min_pool_target for c in NEUTRAL_TARGET_CATEGORIES))

    stop = False
    for batch in article_batches or ():
        if stop:
            break
        stats["batches_used"] += 1
        stats["articles_fetched"] += sum(len(a) for a in batch)
        for article in iter_interleaved(batch, rng):
            if enough():
                stop = True
                break
            if max_articles is not None and stats["articles_scanned"] >= max_articles:
                stop = True
                break
            stats["articles_scanned"] += 1
            title = article.get("title") or ""
            text = article.get("text") or ""
            if not article_usable(title, text):
                reject_reasons["article_unusable"] += 1
                continue
            stats["articles_usable"] += 1
            category = classify_article(title, text)
            article_id = str(article.get("id") or "")
            per_article = 0
            for paragraph in wikipedia_paragraphs(text):
                stats["paragraphs"] += 1
                if per_article >= max_per_article:
                    break
                for chunk in pack_paragraph(paragraph, tokenizer):
                    stats["candidates"] += 1
                    ok, reason = neutral_chunk_ok(chunk, emotion_filter)
                    ntok = None
                    if ok:
                        ntok = count_tokens(tokenizer, chunk)
                        if not (NEUTRAL_TOKEN_MIN <= ntok <= NEUTRAL_TOKEN_MAX):
                            ok, reason = False, "token_length"
                    if not ok:
                        stats["candidates_rejected"] += 1
                        reject_reasons[reason] += 1
                        continue
                    key = dedup_key(chunk)
                    if key in seen_keys:
                        stats["duplicates"] += 1
                        reject_reasons["duplicate"] += 1
                        continue
                    seen_keys.add(key)
                    rec = {
                        "id": f"neutral_wikipedia_ru_{article_id}_{per_article:02d}",
                        "text": chunk,
                        "source": f"wikipedia_ru:{category}",
                        "_n_tokens": ntok,
                    }
                    seen_article_ids.add(article_id)
                    stats["chunks_accepted"] += 1
                    stats["tokens"].append(ntok)
                    stats["chars"].append(len(chunk))
                    stats["by_category"][category] += 1
                    per_article += 1
                    if category in pools:
                        pools[category].append(rec)
                    elif len(general_pool) < general_pool_max:
                        general_pool.append(rec)
                    if per_article >= max_per_article:
                        break
            if stats["articles_scanned"] % progress_every == 0:
                log.info("neutral: scanned=%d accepted=%d pools=%s",
                         stats["articles_scanned"], stats["chunks_accepted"],
                         {c: len(pools[c]) for c in NEUTRAL_TARGET_CATEGORIES})

    # assemble: start with target categories in balanced order, then surplus,
    # then the general fallback pool.
    selected: list[dict] = []
    used_ids: set[str] = set()

    def _take(rec: dict) -> bool:
        if rec["id"] in used_ids:
            return False
        used_ids.add(rec["id"])
        selected.append(rec)
        return True

    for category in NEUTRAL_TARGET_CATEGORIES:
        for rec in pools[category][:target_per_category]:
            _take(rec)
    surplus: list[dict] = []
    for category in NEUTRAL_TARGET_CATEGORIES:
        surplus.extend(pools[category][target_per_category:])
    rng.shuffle(surplus)
    for rec in surplus:
        if len(selected) >= n_texts:
            break
        _take(rec)
    if len(selected) < n_texts:
        for rec in general_pool:
            if len(selected) >= n_texts:
                break
            _take(rec)
    rng.shuffle(selected)
    final = [{k: v for k, v in rec.items() if not k.startswith("_")} for rec in selected]

    stats["general_pool"] = len(general_pool)
    tokens = stats.pop("tokens")
    chars = stats.pop("chars")
    summary = {
        "generated_at": now_iso(),
        "elapsed_seconds": round(time.time() - started, 2),
        "n": len(final),
        "n_requested": n_texts,
        "target_per_category": target_per_category,
        "counts": dict(stats["by_category"]),
        "articles_scanned": stats["articles_scanned"],
        "articles_fetched": stats["articles_fetched"],
        "articles_used": len(seen_article_ids),
        "batches_used": stats["batches_used"],
        "paragraphs": stats["paragraphs"],
        "candidates": stats["candidates"],
        "candidates_rejected": stats["candidates_rejected"],
        "chunks_accepted": stats["chunks_accepted"],
        "duplicates": stats["duplicates"],
        "general_pool_size": stats["general_pool"],
        "rejected_by_reason": dict(reject_reasons),
        "tokens": token_stats(tokens),
        "chars": length_stats(chars),
        "seed": seed,
        "filters": {
            "emotion_stems": f"{len(emotion_filter.stems)} unique Russian stems of 171 emotions (substring match)",
            "token_range": [NEUTRAL_TOKEN_MIN, NEUTRAL_TOKEN_MAX],
            "target_token_range": list(NEUTRAL_TARGET_TOKENS),
            "max_per_article": max_per_article,
            "categories": list(NEUTRAL_TARGET_CATEGORIES),
            "dedup": "sha1 of lower-cased alphanumeric-only text",
            "punctuation": "no '!' or '?' allowed",
            "script": "cyrillic share >= 0.80, latin share <= 0.22, digit share <= 0.04",
        },
        "final_by_source": dict(Counter(r["source"] for r in final)),
    }
    return final, summary


def token_stats(token_list: Sequence[int]) -> dict:
    if not token_list:
        return {"n": 0}
    values = sorted(int(x) for x in token_list)
    n = len(values)
    import statistics

    def q(p: float) -> float:
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return float(values[idx])

    hist: Counter = Counter()
    for v in values:
        hist[(v // 20) * 20] += 1
    return {
        "n": n,
        "min": values[0],
        "max": values[-1],
        "mean": round(statistics.fmean(values), 2),
        "median": float(statistics.median(values)),
        "std": round(statistics.pstdev(values), 2) if n > 1 else 0.0,
        "p05": q(0.05),
        "p25": q(0.25),
        "p75": q(0.75),
        "p95": q(0.95),
        "histogram_20": {str(k): int(v) for k, v in sorted(hist.items())},
    }


def length_stats(lengths: Sequence[int]) -> dict:
    if not lengths:
        return {"n": 0}
    values = sorted(int(x) for x in lengths)
    n = len(values)
    return {
        "n": n,
        "min": values[0],
        "max": values[-1],
        "mean": round(sum(values) / n, 2),
        "median": float(values[n // 2]),
    }


# ---------------------------------------------------------------------------
# GoEmotions validation corpus A
# ---------------------------------------------------------------------------

def hf_dataset_files(repo: str, timeout: float = 30.0) -> list[str]:
    """List the files of a public HF dataset repository (no token needed)."""
    import urllib.request

    url = f"https://huggingface.co/api/datasets/{repo}?full=true"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    files = [s["rfilename"] for s in data.get("siblings", [])]
    if not files:
        raise RuntimeError(f"no files listed for {repo}")
    return files


def hf_dataset_revision(repo: str, timeout: float = 30.0) -> str | None:
    import urllib.request

    try:
        url = f"https://huggingface.co/api/datasets/{repo}"
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8")).get("sha")
    except Exception:
        return None


def goemotions_files_by_split(files: Sequence[str]) -> dict[str, list[str]]:
    """Group ``simplified/`` parquet files of GoEmotions by split name."""
    out: dict[str, list[str]] = {}
    for name in files:
        if not name.startswith("simplified/") or not name.endswith(".parquet"):
            continue
        split = name[len("simplified/"):].split("-")[0]
        if split not in ("train", "validation", "test"):
            continue
        out.setdefault(split, []).append(name)
    return {k: sorted(v) for k, v in out.items()}


def read_goemotions_rows(repo: str, filename: str, columns: Sequence[str],
                         retries: int = 3) -> list[dict]:
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{filename}"
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            pf, handle = _open_parquet(url)
            try:
                labels_meta = (
                    (pf.metadata.metadata or {})
                    .get(b"huggingface", b"{}")
                )
                table = pf.read(columns=list(columns))
            finally:
                handle.close()
            rows = table.to_pylist()
            if labels_meta:
                try:
                    info = json.loads(labels_meta)
                    rows_meta = info.get("info", {}).get("features", {})
                    names = (rows_meta.get("labels") or {}).get("feature", {}).get("names")
                    if names:
                        for row in rows:
                            row["_label_names"] = names
                except Exception:
                    pass
            return rows
        except Exception as exc:
            last = exc
            log.warning("goemotions %s attempt %d failed: %s", filename, attempt, exc)
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"cannot read {repo}/{filename}: {last}")


def _goemotions_label_names(rows: Sequence[dict]) -> list[str]:
    for row in rows:
        if row.get("_label_names"):
            return list(row["_label_names"])
    return list(GOEMOTIONS_LABELS)


def _goemotions_row_text(row: dict, lang: str) -> str | None:
    if lang == "ru":
        text = row.get("ru_text")
        if not text or not str(text).strip():
            return None
        return normalize_ws(str(text))
    text = row.get("text")
    if not text or not str(text).strip():
        return None
    return normalize_ws(str(text))


def _goemotions_text_ok(text: str, lang: str) -> bool:
    if not (GOEMOTIONS_TEXT_MIN_CHARS <= len(text) <= GOEMOTIONS_TEXT_MAX_CHARS):
        return False
    if lang == "ru" and cyrillic_ratio(text) < (1.0 - GOEMOTIONS_BAD_CYRILLIC_RATIO):
        return False
    if not any(ch.isalnum() for ch in text):
        return False
    return True


def prepare_goemotions(
    lang: str,
    n_per_emotion: int = GOEMOTIONS_DEFAULT_N_PER_EMOTION,
    n_neutral: int = GOEMOTIONS_DEFAULT_N_NEUTRAL,
    seed: int = 20260101,
    splits: Sequence[str] = ("train", "validation", "test"),
    max_per_label_scan: int | None = None,
    progress: bool = True,
) -> tuple[list[dict], dict]:
    """Balanced sample of GoEmotions for one language."""
    if lang not in GOEMOTIONS_REPOS:
        raise ValueError(f"unsupported language: {lang}")
    repo = GOEMOTIONS_REPOS[lang]
    started = time.time()
    rng = _jitter(seed, f"goemotions_{lang}")
    files = hf_dataset_files(repo)
    by_split = goemotions_files_by_split(files)
    if not by_split:
        raise RuntimeError(f"no simplified parquet files found in {repo}: {files[:10]}")
    chosen_splits = [s for s in splits if s in by_split]
    columns = ["labels", "id", "text", "ru_text"] if lang == "ru" else ["labels", "id", "text"]

    per_label: dict[str, list[tuple[str, str, str]]] = {
        label: [] for label in GOEMOTIONS_EMOTIONS
    }
    neutral: list[tuple[str, str, str]] = []
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    label_names: list[str] | None = None
    rows_total = 0
    rows_kept = 0
    rows_rejected = Counter()
    untranslated = 0
    for split in chosen_splits:
        for filename in by_split[split]:
            rows = read_goemotions_rows(repo, filename, columns)
            if label_names is None:
                label_names = _goemotions_label_names(rows)
            if progress:
                log.info("goemotions %s: %s -> %d rows", lang, filename, len(rows))
            for row in rows:
                rows_total += 1
                rid = str(row.get("id") or "")
                if rid in seen_ids:
                    rows_rejected["duplicate_id"] += 1
                    continue
                text = _goemotions_row_text(row, lang)
                if text is None:
                    rows_rejected["empty_text"] += 1
                    continue
                if lang == "ru" and row.get("text"):
                    en = normalize_ws(str(row["text"]))
                    if en == text:
                        untranslated += 1
                        rows_rejected["untranslated"] += 1
                        continue
                if not _goemotions_text_ok(text, lang):
                    rows_rejected["text_quality"] += 1
                    continue
                key = dedup_key(text)
                if key in seen_texts:
                    rows_rejected["duplicate_text"] += 1
                    continue
                labels = [int(x) for x in (row.get("labels") or [])]
                if len(labels) == 0:
                    rows_rejected["no_label"] += 1
                    continue
                if len(labels) > 1:
                    rows_rejected["multi_label"] += 1
                    continue
                name = label_names[labels[0]] if labels[0] < len(label_names) else None
                if name is None:
                    rows_rejected["bad_label"] += 1
                    continue
                seen_ids.add(rid)
                seen_texts.add(key)
                rows_kept += 1
                if name == GOEMOTIONS_NEUTRAL:
                    neutral.append((rid, text, split))
                elif name in per_label:
                    per_label[name].append((rid, text, split))
                else:
                    rows_rejected["unknown_label"] += 1

    records: list[dict] = []
    deficits: dict[str, int] = {}
    for label in GOEMOTIONS_EMOTIONS:
        items = per_label[label]
        if len(items) > n_per_emotion:
            picked = rng.sample(items, n_per_emotion)
        else:
            picked = list(items)
            deficits[label] = n_per_emotion - len(items)
        for rid, text, split in picked:
            records.append({
                "id": f"goemotions_{lang}:{rid}",
                "text": text,
                "labels": [label],
                "source": f"{repo}:simplified:{split}",
                "neutral": False,
            })
    if len(neutral) > n_neutral:
        picked_neutral = rng.sample(neutral, n_neutral)
    else:
        picked_neutral = list(neutral)
        deficits[GOEMOTIONS_NEUTRAL] = n_neutral - len(neutral)
    for rid, text, split in picked_neutral:
        records.append({
            "id": f"goemotions_{lang}:{rid}",
            "text": text,
            "labels": [],
            "source": f"{repo}:simplified:{split}",
            "neutral": True,
        })
    rng.shuffle(records)
    summary = {
        "generated_at": now_iso(),
        "language": lang,
        "repo": repo,
        "splits_used": chosen_splits,
        "n": len(records),
        "n_requested": len(GOEMOTIONS_EMOTIONS) * n_per_emotion + n_neutral,
        "n_per_emotion_target": n_per_emotion,
        "n_neutral_target": n_neutral,
        "n_labeled": sum(1 for r in records if r["labels"]),
        "n_neutral": sum(1 for r in records if not r["labels"]),
        "rows_scanned": rows_total,
        "rows_kept": rows_kept,
        "rows_rejected": dict(rows_rejected),
        "untranslated_rows": untranslated,
        "label_counts": dict(Counter(r["labels"][0] for r in records if r["labels"])),
        "neutral_by_split": dict(Counter(r["source"].rsplit(":", 1)[-1] for r in records if not r["labels"])),
        "label_counts_by_split": dict(Counter(r["source"].rsplit(":", 1)[-1] for r in records)),
        "deficits": deficits,
        "available_per_label": {k: len(v) for k, v in per_label.items()},
        "available_neutral": len(neutral),
        "text_length_chars": length_stats([len(r["text"]) for r in records]),
        "seed": seed,
        "elapsed_seconds": round(time.time() - started, 2),
        "filters": {
            "text_chars": [GOEMOTIONS_TEXT_MIN_CHARS, GOEMOTIONS_TEXT_MAX_CHARS],
            "single_label_only": True,
            "label_names": label_names,
            "neutral_label": GOEMOTIONS_NEUTRAL,
            "empty_labels_meaning": "neutral (no emotion label) examples",
        },
    }
    return records, summary


# ---------------------------------------------------------------------------
# Generated validation corpus B
# ---------------------------------------------------------------------------

def load_prompt_templates(path: str = GENERATION_PROMPTS_PATH) -> dict:
    data = load_json(path)
    if "styles" not in data or not data["styles"]:
        raise ValueError(f"no styles in {path}")
    return data


def _format_requirements(templates: Sequence[str], values: dict[str, Any]) -> str:
    return "\n".join(
        "- " + tpl.format(**{k: values.get(k, "") for k in _placeholders(tpl)})
        for tpl in templates
    )


def _placeholders(template: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(template) if name}


def _words_bounds(min_tokens: int, max_tokens: int) -> tuple[int, int]:
    """Rough Russian word counts for a token budget (~3.3 chars/word, ~2.5 chars/token)."""
    return max(20, int(min_tokens / 2.5)), max(40, int(max_tokens / 2.5))


def format_generation_prompt(
    prompts: dict,
    style: dict,
    emotion_en: str,
    forbidden_stems: Sequence[str],
    topic_ru: str,
    min_tokens: int = GENERATION_TOKEN_TARGET[0],
    max_tokens: int = GENERATION_TOKEN_TARGET[1],
    extra_requirements: Sequence[str] = (),
) -> list[dict]:
    min_words, max_words = _words_bounds(min_tokens, max_tokens)
    values = {
        "emotion_en": emotion_en,
        "forbidden_stems": ", ".join(forbidden_stems),
        "topic_ru": topic_ru,
        "min_tokens": min_tokens,
        "max_tokens": max_tokens,
        "min_words": min_words,
        "max_words": max_words,
    }
    requirements = _format_requirements(prompts.get("requirements_template", []), values)
    if extra_requirements:
        requirements += "\n" + "\n".join("- " + r for r in extra_requirements)
    values["requirements"] = requirements
    user = style["user_template"].format(
        **{k: values.get(k, "") for k in _placeholders(style["user_template"])}
    )
    system = prompts.get("system", "").format(
        **{k: values.get(k, "") for k in _placeholders(prompts.get("system", ""))}
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-") or "x"


def build_generation_plan(
    emotions: Sequence[dict] | None = None,
    prompts: dict | None = None,
    n_per_emotion: int = GENERATION_N_PER_EMOTION,
    seed: int = 20260202,
    min_tokens: int = GENERATION_TOKEN_TARGET[0],
    max_tokens: int = GENERATION_TOKEN_TARGET[1],
    temperature: float = 0.8,
    emotion_filter: EmotionFilter | None = None,
    prompt_path: str = GENERATION_PROMPTS_PATH,
) -> list[dict]:
    """Deterministic plan of (emotion, style, topic) generation items."""
    prompts = prompts or load_prompt_templates(prompt_path)
    emotions = list(emotions) if emotions is not None else load_emotions()
    ef = emotion_filter or EmotionFilter(emotions)
    styles = prompts["styles"]
    style_by_id = {s["id"]: s for s in styles}
    style_ids = [s["id"] for s in styles]
    topics = list(prompts.get("topics_ru") or [""])
    rng = _jitter(seed, "corpus_b_plan")
    plan: list[dict] = []
    for emo in emotions:
        en = str(emo["en"]).strip().lower()
        forbidden = ef.forbidden_stems(en)
        if n_per_emotion <= len(style_ids):
            chosen_styles = rng.sample(style_ids, n_per_emotion)
        else:
            chosen_styles = [style_ids[i % len(style_ids)] for i in range(n_per_emotion)]
            rng.shuffle(chosen_styles)
        # distinct neutral topics inside one emotion (there are 20 topics)
        n_topics = min(len(chosen_styles), len(topics))
        chosen_topics = rng.sample(topics, n_topics)
        while len(chosen_topics) < len(chosen_styles):
            chosen_topics.append(rng.choice(topics))
        for k, (style_id, topic) in enumerate(zip(chosen_styles, chosen_topics)):
            messages = format_generation_prompt(
                prompts, style_by_id[style_id], en, forbidden, topic,
                min_tokens=min_tokens, max_tokens=max_tokens,
            )
            plan.append({
                "id": f"cb_{_slug(en)}_{_slug(style_id)}_{k:02d}",
                "emotion": en,
                "style": style_id,
                "style_ru": style_by_id[style_id].get("name_ru", style_id),
                "topic_ru": topic,
                "forbidden_stems": forbidden,
                "min_tokens": min_tokens,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": messages,
            })
    return plan


def write_generation_plan(plan: Sequence[dict], path: str = GENERATION_PLAN_PATH) -> dict:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = write_jsonl(plan, path)
    stats = {
        "generated_at": now_iso(),
        "path": path,
        "n": n,
        "n_emotions": len({item["emotion"] for item in plan}),
        "n_per_emotion": dict(Counter(item["emotion"] for item in plan)),
        "styles": dict(Counter(item["style"] for item in plan)),
        "token_range": [
            min(item["min_tokens"] for item in plan) if plan else 0,
            max(item["max_tokens"] for item in plan) if plan else 0,
        ],
        "note": "plan only; no API calls were made",
    }
    return stats


def clean_generated_text(text: str, style: str = "diary") -> str:
    """Strip reasoning blocks, fences, surrounding quotes and boilerplate."""
    t = str(text or "")
    t = _THINK_RE.sub("", t)
    t = _FENCE_RE.sub("", t).strip()
    for prefix in ("Вот текст:", "Вот текст:", "Текст:", "Текст:", "Готовый текст:"):
        if t.startswith(prefix):
            t = t[len(prefix):].strip()
    # strip a single pair of surrounding quotes / guillemets
    for left, right in (("«", "»"), ('"', '"'), ("“", "”"), ("'", "'")):
        if t.startswith(left) and t.endswith(right) and len(t) > 2:
            t = t[len(left):-len(right)].strip()
    lines = [normalize_ws(line) for line in t.splitlines()]
    lines = [line for line in lines if line]
    if style == "dialogue":
        return "\n".join(lines)
    return " ".join(lines)


def accept_generated_text(
    text: str,
    item: dict,
    emotion_filter: EmotionFilter,
    tokenizer,
    token_accept: tuple[int, int] = GENERATION_TOKEN_ACCEPT,
) -> tuple[bool, str, int]:
    """Returns (accepted, reason, n_tokens)."""
    t = clean_generated_text(text, item.get("style", "diary"))
    if not t:
        return False, "empty", 0
    if len(t) < 120:
        return False, "too_short_chars", 0
    if emotion_filter.mentions(t, item["emotion"]):
        return False, "mentions_target_emotion", 0
    ntok = count_tokens(tokenizer, t)
    if not (token_accept[0] <= ntok <= token_accept[1]):
        return False, f"token_length_{ntok}", ntok
    return True, "", ntok


def _chat_completion(
    api_base: str,
    model: str,
    messages: Sequence[dict],
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_tokens: int = 512,
    timeout: float = 180.0,
    max_retries: int = 5,
) -> tuple[str, str | None]:
    """POST to an OpenAI-compatible /chat/completions with exponential backoff."""
    import requests

    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": list(messages),
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    last: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            content = data["choices"][0]["message"].get("content") or ""
            return content, data.get("id")
        except Exception as exc:  # network / API errors
            last = exc
            if attempt < max_retries:
                time.sleep(min(30.0, 2.0 * (2 ** (attempt - 1))))
    raise RuntimeError(f"chat completion failed after {max_retries} attempts: {last}")


def detect_served_model(api_base: str, timeout: float = 30.0) -> str | None:
    """Return the first model id advertised by GET {api_base}/models."""
    import requests

    try:
        resp = requests.get(api_base.rstrip("/") + "/models", timeout=timeout)
        resp.raise_for_status()
        models = [m.get("id") for m in resp.json().get("data", []) if m.get("id")]
        return models[0] if models else None
    except Exception:
        return None


def generate_corpus_b(
    plan: Sequence[dict],
    api_base: str = "http://127.0.0.1:8000/v1",
    model: str = "qwen3-32b-fp8",
    out_path: str = VALIDATION_GENERATED_PATH,
    batch_size: int = 20,
    concurrency: int = 4,
    max_attempts: int = 3,
    max_tokens: int = 512,
    tokenizer=None,
    emotion_filter: EmotionFilter | None = None,
    resume: bool = False,
    log_every: int = 10,
) -> dict:
    """Generate validation corpus B via the OpenAI-compatible API.

    Each plan item is retried up to ``max_attempts`` times when the model names
    the target emotion or produces a text outside the accepted token window.
    Results are checkpointed to ``out_path`` after every batch; ``resume=True``
    skips ids that are already present.
    """
    from concurrent.futures import ThreadPoolExecutor

    ef = emotion_filter or EmotionFilter()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    done: dict[str, dict] = {}
    if resume and os.path.exists(out_path):
        for rec in iter_jsonl(out_path):
            if rec.get("id"):
                done[rec["id"]] = rec
        log.info("resume: %d records already present", len(done))
    todo = [item for item in plan if item["id"] not in done]
    started = time.time()
    stats = {
        "api_base": api_base,
        "model": model,
        "n_plan": len(plan),
        "n_resumed": len(done),
        "n_todo": len(todo),
        "n_accepted": len(done),
        "api_requests": 0,
        "retries": 0,
        "rejected_by_reason": Counter(),
        "tokens": [],
        "attempts_used": Counter(),
        "per_emotion": Counter(),
        "styles": Counter(),
        "errors": [],
    }

    def _run_item(item: dict) -> tuple[dict | None, dict]:
        local_stats = {"api_requests": 0, "retries": 0,
                       "rejected_by_reason": Counter(), "attempts": 0}
        last_reason = "no_attempt"
        for attempt in range(1, max_attempts + 1):
            local_stats["attempts"] = attempt
            temperature = float(item.get("temperature", 0.8)) + 0.05 * (attempt - 1)
            try:
                content, request_id = _chat_completion(
                    api_base, model, item["messages"],
                    temperature=temperature, max_tokens=max_tokens,
                )
                local_stats["api_requests"] += 1
                ok, reason, ntok = accept_generated_text(
                    content, item, ef, tokenizer
                )
                if ok:
                    text = clean_generated_text(content, item.get("style", "diary"))
                    return {
                        "id": item["id"],
                        "emotion": item["emotion"],
                        "style": item["style"],
                        "text": text,
                        "n_tokens": ntok,
                        "topic_ru": item.get("topic_ru", ""),
                        "attempt": attempt,
                        "request_id": request_id,
                        "api_base": api_base,
                        "model": model,
                        "generated_at": now_iso(),
                    }, local_stats
                last_reason = reason
                local_stats["rejected_by_reason"][reason] += 1
                if attempt < max_attempts:
                    local_stats["retries"] += 1
            except Exception as exc:
                local_stats["retries"] += 1
                last_reason = f"api_error:{type(exc).__name__}"
                local_stats["rejected_by_reason"][last_reason] += 1
                log.warning("generation item %s attempt %d failed: %s",
                            item["id"], attempt, exc)
        stats["errors"].append({"id": item["id"], "reason": last_reason})
        return None, local_stats

    out_records = list(done.values())
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            results = list(pool.map(_run_item, batch))
        for rec, lst in results:
            stats["api_requests"] += lst["api_requests"]
            stats["retries"] += lst["retries"]
            stats["attempts_used"][lst["attempts"]] += 1
            for reason, count in lst["rejected_by_reason"].items():
                stats["rejected_by_reason"][reason] += count
            if rec is not None:
                out_records.append(rec)
                done[rec["id"]] = rec
                stats["n_accepted"] += 1
                stats["tokens"].append(rec["n_tokens"])
                stats["per_emotion"][rec["emotion"]] += 1
                stats["styles"][rec["style"]] += 1
        # checkpoint after every batch
        write_jsonl(out_records, out_path)
        if (start // max(1, batch_size)) % max(1, log_every) == 0:
            log.info("corpus B: %d/%d accepted (%d api requests)",
                     stats["n_accepted"], len(plan), stats["api_requests"])

    write_jsonl(out_records, out_path)
    by_emotion = dict(stats["per_emotion"])
    missing_emotions = sorted(set(item["emotion"] for item in plan) - set(by_emotion))
    summary = {
        "generated_at": now_iso(),
        "out_path": out_path,
        "api_base": api_base,
        "model": model,
        "n": len(out_records),
        "n_planned": len(plan),
        "n_accepted": stats["n_accepted"],
        "n_resumed": stats["n_resumed"],
        "failed_items": len(stats["errors"]),
        "missing_emotions": missing_emotions,
        "api_requests": stats["api_requests"],
        "retries": stats["retries"],
        "attempts_histogram": {str(k): int(v) for k, v in sorted(stats["attempts_used"].items())},
        "rejected_by_reason": dict(stats["rejected_by_reason"]),
        "tokens": token_stats(stats["tokens"]),
        "styles": dict(stats["styles"]),
        "per_emotion_counts": {k: by_emotion.get(k, 0) for k in sorted(set(item["emotion"] for item in plan))},
        "elapsed_seconds": round(time.time() - started, 2),
        "min_tokens_per_emotion": min((by_emotion.get(e, 0) for e in set(item["emotion"] for item in plan)), default=0),
        "errors_sample": stats["errors"][:20],
    }
    return summary


def generate_neutral_corpus(
    plan: Sequence[dict],
    api_base: str = "http://127.0.0.1:8000/v1",
    model: str = "qwen3-32b-fp8",
    out_path: str = NEUTRAL_PATH,
    batch_size: int = 20,
    concurrency: int = 4,
    max_attempts: int = 3,
    max_tokens: int = 512,
    tokenizer=None,
    emotion_filter: EmotionFilter | None = None,
    resume: bool = False,
    log_every: int = 10,
) -> dict:
    """Generate the fallback (prompt-based) neutral corpus through the API.

    Only used when the Wikipedia source is unavailable; the Lead runs this with
    ``scripts/07_prepare_corpora.py neutral --source prompts --generate``.
    """
    from concurrent.futures import ThreadPoolExecutor

    ef = emotion_filter or EmotionFilter()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    done: dict[str, dict] = {}
    if resume and os.path.exists(out_path):
        for rec in iter_jsonl(out_path):
            if rec.get("id"):
                done[rec["id"]] = rec
    todo = [item for item in plan if item["id"] not in done]
    started = time.time()
    stats = {
        "api_base": api_base,
        "model": model,
        "n_plan": len(plan),
        "n_resumed": len(done),
        "n_accepted": len(done),
        "api_requests": 0,
        "retries": 0,
        "rejected_by_reason": Counter(),
        "tokens": [],
        "errors": [],
    }

    def _run_item(item: dict) -> tuple[dict | None, dict]:
        local = {"api_requests": 0, "retries": 0, "rejected_by_reason": Counter()}
        for attempt in range(1, max_attempts + 1):
            try:
                content, request_id = _chat_completion(
                    api_base, model, item["messages"],
                    temperature=0.7 + 0.05 * (attempt - 1), max_tokens=max_tokens,
                )
                local["api_requests"] += 1
                text = clean_generated_text(content, "diary")
                ok, reason = neutral_chunk_ok(text, ef)
                ntok = 0
                if ok:
                    ntok = count_tokens(tokenizer, text)
                    if not (NEUTRAL_TOKEN_MIN <= ntok <= NEUTRAL_TOKEN_MAX):
                        ok, reason = False, "token_length"
                if ok:
                    return {
                        "id": item["id"],
                        "text": text,
                        "source": f"generated:{model}",
                        "n_tokens": ntok,
                        "topic_ru": item.get("topic_ru", ""),
                        "attempt": attempt,
                        "request_id": request_id,
                        "api_base": api_base,
                        "generated_at": now_iso(),
                    }, local
                local["rejected_by_reason"][reason] += 1
                local["retries"] += 1
            except Exception as exc:
                local["retries"] += 1
                local["rejected_by_reason"][f"api_error:{type(exc).__name__}"] += 1
                log.warning("neutral item %s attempt %d failed: %s", item["id"], attempt, exc)
        stats["errors"].append(item["id"])
        return None, local

    out_records = list(done.values())
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            results = list(pool.map(_run_item, batch))
        for rec, local in results:
            stats["api_requests"] += local["api_requests"]
            stats["retries"] += local["retries"]
            for reason, count in local["rejected_by_reason"].items():
                stats["rejected_by_reason"][reason] += count
            if rec is not None:
                out_records.append(rec)
                done[rec["id"]] = rec
                stats["n_accepted"] += 1
                stats["tokens"].append(rec["n_tokens"])
        write_jsonl(out_records, out_path)
        if (start // max(1, batch_size)) % max(1, log_every) == 0:
            log.info("neutral generation: %d/%d accepted", stats["n_accepted"], len(plan))
    write_jsonl(out_records, out_path)
    summary = {
        "generated_at": now_iso(),
        "out_path": out_path,
        "api_base": api_base,
        "model": model,
        "n": len(out_records),
        "n_planned": len(plan),
        "n_accepted": stats["n_accepted"],
        "n_resumed": stats["n_resumed"],
        "failed_items": len(stats["errors"]),
        "api_requests": stats["api_requests"],
        "retries": stats["retries"],
        "rejected_by_reason": dict(stats["rejected_by_reason"]),
        "tokens": token_stats(stats["tokens"]),
        "elapsed_seconds": round(time.time() - started, 2),
        "errors_sample": stats["errors"][:20],
    }
    return summary


def build_neutral_plan(
    prompts: dict | None = None,
    n_texts: int = 2000,
    seed: int = 20260101,
    min_tokens: int = NEUTRAL_TOKEN_MIN,
    max_tokens: int = NEUTRAL_TOKEN_MAX,
    prompt_path: str = NEUTRAL_PROMPTS_PATH,
) -> list[dict]:
    """Prompt-based fallback plan for the neutral corpus (no API calls)."""
    prompts = prompts or load_json(prompt_path)
    topics = list(prompts.get("topics_ru") or [])
    if not topics:
        raise ValueError("neutral_prompts.json has no topics_ru")
    rng = _jitter(seed, "neutral_plan")
    min_words, max_words = _words_bounds(min_tokens, max_tokens)
    values = {
        "min_tokens": min_tokens, "max_tokens": max_tokens,
        "min_words": min_words, "max_words": max_words,
    }
    plan: list[dict] = []
    for i in range(n_texts):
        topic = topics[i % len(topics)]
        values_with_topic = dict(values, topic=topic)
        requirements = _format_requirements(
            prompts.get("requirements_template", []), values_with_topic
        )
        user = prompts["user_template"].format(requirements=requirements)
        plan.append({
            "id": f"neutral_prompt_{i:04d}",
            "kind": "neutral",
            "topic_ru": topic,
            "min_tokens": min_tokens,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": prompts.get("system", "")},
                {"role": "user", "content": user},
            ],
        })
    return plan


# ---------------------------------------------------------------------------
# Validation of the written artifacts
# ---------------------------------------------------------------------------

def validate_neutral_records(records: Sequence[dict],
                            emotion_filter: EmotionFilter,
                            tokenizer) -> dict:
    errors: list[str] = []
    seen: set[str] = set()
    tokens: list[int] = []
    for rec in records:
        for field in ("id", "text", "source"):
            if field not in rec:
                errors.append(f"missing field {field!r} in {rec.get('id')}")
        rid = rec.get("id", "")
        text = str(rec.get("text", ""))
        if rid in seen:
            errors.append(f"duplicate id {rid}")
        seen.add(rid)
        if not text.strip():
            errors.append(f"empty text {rid}")
            continue
        ntok = count_tokens(tokenizer, text)
        tokens.append(ntok)
        if not (NEUTRAL_TOKEN_MIN <= ntok <= NEUTRAL_TOKEN_MAX):
            errors.append(f"token length {ntok} out of range for {rid}")
        hits = emotion_filter.matched_emotions(text)
        if hits:
            errors.append(f"emotion words {hits} in {rid}")
        if "!" in text or "?" in text:
            errors.append(f"exclamation/question mark in {rid}")
        if not str(rec.get("source", "")).startswith("wikipedia_ru") and \
                not str(rec.get("source", "")).startswith("generated"):
            errors.append(f"unexpected source {rec.get('source')!r} in {rid}")
    # duplicate texts
    keys = Counter(dedup_key(str(r.get("text", ""))) for r in records)
    dup_text = sum(1 for k, v in keys.items() if v > 1)
    return {
        "path_kind": "neutral",
        "n": len(records),
        "tokens": token_stats(tokens),
        "n_errors": len(errors),
        "errors_sample": errors[:20],
        "duplicate_texts": dup_text,
        "emotion_free": not any("emotion words" in e for e in errors),
        "ok": len(errors) == 0,
    }


def validate_goemotions_records(records: Sequence[dict], lang: str) -> dict:
    errors: list[str] = []
    seen: set[str] = set()
    label_counts: Counter = Counter()
    neutral = 0
    for rec in records:
        for field in ("id", "text", "labels", "source"):
            if field not in rec:
                errors.append(f"missing field {field!r} in {rec.get('id')}")
        rid = rec.get("id", "")
        if rid in seen:
            errors.append(f"duplicate id {rid}")
        seen.add(rid)
        text = str(rec.get("text", ""))
        if not text.strip():
            errors.append(f"empty text {rid}")
        if lang == "ru" and cyrillic_ratio(text) < 0.3:
            errors.append(f"text is not Russian: {rid}")
        labels = rec.get("labels") or []
        if not isinstance(labels, list):
            errors.append(f"labels not a list: {rid}")
            continue
        if not labels:
            neutral += 1
        for label in labels:
            if label not in GOEMOTIONS_EMOTIONS:
                errors.append(f"unknown label {label!r} in {rid}")
            label_counts[label] += 1
    keys = Counter(dedup_key(str(r.get("text", ""))) for r in records)
    dup_text = sum(1 for k, v in keys.items() if v > 1)
    return {
        "path_kind": f"goemotions_{lang}",
        "n": len(records),
        "n_labeled": len(records) - neutral,
        "n_neutral": neutral,
        "label_counts": dict(sorted(label_counts.items())),
        "min_label_count": min(label_counts.values()) if label_counts else 0,
        "n_errors": len(errors),
        "errors_sample": errors[:20],
        "duplicate_texts": dup_text,
        "ok": len(errors) == 0,
    }


def validate_generated_records(records: Sequence[dict],
                               emotion_filter: EmotionFilter,
                               tokenizer) -> dict:
    errors: list[str] = []
    seen: set[str] = set()
    tokens: list[int] = []
    label_mentions = 0
    for rec in records:
        for field in ("id", "emotion", "style", "text"):
            if field not in rec:
                errors.append(f"missing field {field!r} in {rec.get('id')}")
        rid = rec.get("id", "")
        if rid in seen:
            errors.append(f"duplicate id {rid}")
        seen.add(rid)
        emotion = str(rec.get("emotion", ""))
        if emotion not in emotion_filter.by_emotion:
            errors.append(f"unknown emotion {emotion!r} in {rid}")
        if rec.get("style") not in GENERATION_STYLES:
            errors.append(f"unknown style {rec.get('style')!r} in {rid}")
        text = str(rec.get("text", ""))
        if not text.strip():
            errors.append(f"empty text {rid}")
            continue
        ntok = count_tokens(tokenizer, text)
        tokens.append(ntok)
        if ntok < GENERATION_TOKEN_ACCEPT[0] or ntok > GENERATION_TOKEN_ACCEPT[1]:
            errors.append(f"token length {ntok} outside accepted window for {rid}")
        if emotion_filter.mentions(text, emotion):
            label_mentions += 1
            errors.append(f"target emotion named directly in {rid}")
    per_emotion = Counter(str(r.get("emotion", "")) for r in records)
    missing = sorted(set(emotion_filter.by_emotion) - set(per_emotion))
    return {
        "path_kind": "validation_generated",
        "n": len(records),
        "n_emotions": len(per_emotion),
        "n_missing_emotions": len(missing),
        "missing_emotions_sample": missing[:20],
        "per_emotion_min": min(per_emotion.values()) if per_emotion else 0,
        "per_emotion_max": max(per_emotion.values()) if per_emotion else 0,
        "tokens": token_stats(tokens),
        "target_emotion_mentions": label_mentions,
        "styles": dict(Counter(str(r.get("style", "")) for r in records)),
        "n_errors": len(errors),
        "errors_sample": errors[:20],
        "ok": len(errors) == 0,
    }


# ---------------------------------------------------------------------------
# corpus_meta.json
# ---------------------------------------------------------------------------

def _jsonl_entry(path: str, schema: Sequence[str] | None = None) -> dict:
    entry: dict = {
        "path": os.path.relpath(path, PROJECT_ROOT),
        "exists": os.path.exists(path),
        "bytes": os.path.getsize(path) if os.path.exists(path) else 0,
        "sha256": file_sha256(path) if os.path.exists(path) else None,
        "format": "jsonl",
    }
    if schema:
        entry["schema"] = list(schema)
    if entry["exists"]:
        n = 0
        ids: set[str] = set()
        with open(path, "r", encoding="utf-8") as f:
            for _ in f:
                n += 1
        entry["n_records"] = n
    return entry


def build_corpus_meta(
    neutral_stats: dict | None = None,
    goemotions_en_stats: dict | None = None,
    goemotions_ru_stats: dict | None = None,
    generation_plan_stats: dict | None = None,
    generation_stats: dict | None = None,
    checks: dict | None = None,
    revisions: dict | None = None,
    extra_notes: Sequence[str] = (),
) -> dict:
    """Assemble data/validation/corpus_meta.json (provenance + hashes + checks)."""
    import subprocess

    try:
        git_rev = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        git_rev = None
    files = {
        "neutral": _jsonl_entry(NEUTRAL_PATH, ["id", "text", "source"]),
        "neutral_stats": {
            "path": os.path.relpath(NEUTRAL_STATS_PATH, PROJECT_ROOT),
            "exists": os.path.exists(NEUTRAL_STATS_PATH),
            "sha256": file_sha256(NEUTRAL_STATS_PATH) if os.path.exists(NEUTRAL_STATS_PATH) else None,
        },
        "goemotions_en": _jsonl_entry(GOEMOTIONS_EN_PATH, ["id", "text", "labels", "source"]),
        "goemotions_ru": _jsonl_entry(GOEMOTIONS_RU_PATH, ["id", "text", "labels", "source"]),
        "validation_generated": _jsonl_entry(
            VALIDATION_GENERATED_PATH, ["id", "emotion", "style", "text"]
        ),
        "validation_generated_plan": _jsonl_entry(
            GENERATION_PLAN_PATH, ["id", "emotion", "style", "messages"]
        ),
        "neutral_plan": _jsonl_entry(NEUTRAL_PLAN_PATH),
        "prompt_templates_generation": _jsonl_entry(
            GENERATION_PROMPTS_PATH) if os.path.exists(GENERATION_PROMPTS_PATH) else None,
        "prompt_templates_neutral": _jsonl_entry(
            NEUTRAL_PROMPTS_PATH) if os.path.exists(NEUTRAL_PROMPTS_PATH) else None,
    }
    # prompt templates are JSON, not JSONL -> fix format field
    for key in ("prompt_templates_generation", "prompt_templates_neutral"):
        if files.get(key):
            files[key]["format"] = "json"
            files[key].pop("n_records", None)
    sources = {}
    download_times = {
        "wikipedia_ru": (neutral_stats or {}).get("generated_at"),
        "goemotions_en": (goemotions_en_stats or {}).get("generated_at"),
        "goemotions_ru": (goemotions_ru_stats or {}).get("generated_at"),
        "validation_generated": (generation_stats or {}).get("generated_at"),
    }
    for name, source in SOURCES.items():
        entry = dict(source)
        entry["downloaded_at"] = download_times.get(name) or now_iso()
        if revisions and revisions.get(name):
            entry["revision"] = revisions[name]
        sources[name] = entry
    meta = {
        "generated_at": now_iso(),
        "project": "emotion-research",
        "stage": "0b/3/4 corpora",
        "git_revision": git_rev,
        "files": {k: v for k, v in files.items() if v is not None},
        "sources": sources,
        "counts": {
            "neutral": files["neutral"].get("n_records"),
            "goemotions_en": files["goemotions_en"].get("n_records"),
            "goemotions_ru": files["goemotions_ru"].get("n_records"),
            "validation_generated": files["validation_generated"].get("n_records"),
        },
        "corpus_stats": {
            "neutral": neutral_stats,
            "goemotions_en": goemotions_en_stats,
            "goemotions_ru": goemotions_ru_stats,
            "validation_generated_plan": generation_plan_stats,
            "validation_generated": generation_stats,
        },
        "methodology": {
            "neutral": (
                "Russian Wikipedia (wikimedia/wikipedia, 20231101.ru) parquet row groups read "
                "over HTTP range requests; articles split into paragraphs, paragraphs packed "
                "into whole-sentence fragments of 60-260 Qwen3 tokens (preferential 120-220); "
                "fragments filtered for the absence of all 443 Russian emotion stems of the "
                "171 emotions (substring match, same rule as Dataset/emotion_dataset_generator/"
                "validator.py), absence of English emotion labels, no '!'/'?', Cyrillic share "
                ">= 0.80, Latin <= 0.22, digits <= 0.04; max 2 fragments per article; duplicates "
                "removed by sha1 of lower-cased alphanumeric-only text; target category balance: "
                "technology / nature / geography / procedure."
            ),
            "goemotions": (
                "Balanced deterministic sample of GoEmotions simplified (single-label examples "
                "only): 20 examples per each of 27 emotions + 200 neutral (label 'neutral', "
                "stored with an empty labels list) = 740 per language; texts kept in 20-700 "
                "characters; Russian rows rejected if the translation is missing, identical to "
                "the English original, or has < 70% Cyrillic letters; same seed for both languages."
            ),
            "validation_generated": (
                "Plan: 171 emotions x 2 texts, styles sampled without replacement from 5 styles "
                "(diary, dialogue, news, third-person narrative, first-person monologue), random "
                "neutral topic per item; 100-200 Qwen3 token target (accept window 80-320). "
                "Generation goes through the OpenAI-compatible endpoint of the model under study "
                "(config/model.yaml -> api.base_url, default http://127.0.0.1:8000/v1) with "
                "thinking disabled, 3 attempts per item and post-checks (target emotion stems "
                "must not occur). Not yet generated in Stage 0b: API is started by the Lead."
            ),
        },
        "checks": checks or {},
        "notes": list(extra_notes),
    }
    return meta


def save_corpus_meta(meta: dict, path: str = CORPUS_META_PATH) -> None:
    save_json(meta, path)

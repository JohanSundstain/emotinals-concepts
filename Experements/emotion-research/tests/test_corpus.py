"""Tests for the corpus library and the written corpus artifacts.

Run inside the GPU container (tokenizer + emotions.json + downloaded data):

    docker exec emotion-work bash -c 'cd /work/emotion-research && python3 -m pytest tests/test_corpus.py -q'

Tests that need artifacts which are not built yet (e.g. the generated validation
corpus, which requires a running API) are skipped instead of failing.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from src.data import corpus

PROJECT_ROOT = corpus.PROJECT_ROOT
SCRIPT = os.path.join(PROJECT_ROOT, "scripts", "07_prepare_corpora.py")


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def emotions() -> list[dict]:
    try:
        path = corpus.find_emotions_path()
    except FileNotFoundError as exc:  # pragma: no cover - environment dependent
        pytest.skip(str(exc))
    return corpus.load_json(path)


@pytest.fixture(scope="session")
def emotion_filter(emotions) -> corpus.EmotionFilter:
    return corpus.EmotionFilter(emotions)


@pytest.fixture(scope="session")
def tokenizer():
    tok = corpus.load_tokenizer()
    if tok is None:  # pragma: no cover - environment dependent
        pytest.skip("Qwen3 tokenizer is not available (expected /app/model in the container)")
    return tok


@pytest.fixture(scope="session")
def generation_prompts() -> dict:
    if not os.path.exists(corpus.GENERATION_PROMPTS_PATH):
        pytest.skip("generation prompts are missing")
    return corpus.load_prompt_templates()


# ---------------------------------------------------------------------------
# emotion metadata / stem filter
# ---------------------------------------------------------------------------

def test_emotions_metadata(emotions):
    assert len(emotions) == 171
    names = [e["en"].lower() for e in emotions]
    assert len(set(names)) == 171
    assert all(e.get("ru") for e in emotions)
    ef = corpus.EmotionFilter(emotions)
    assert len(ef.stems) == 443  # unique Russian stems over the 171 emotions
    assert ef.emotion_names() == sorted(names)


def test_emotion_filter_detects_stems(emotion_filter):
    assert emotion_filter.mentions("Он боялся темноты и старался не думать о ней.", "afraid")
    assert emotion_filter.contains_emotion("Она испытала настоящий страх.")
    assert emotion_filter.contains_emotion("Его охватила радость.")
    calm_stems = emotion_filter.forbidden_stems("calm")
    assert "споко" in calm_stems
    # a genuinely neutral sentence must pass
    neutral = ("Мост соединяет два берега реки. Поезд отправляется в семь часов утра, "
               "а расписание висит на стене вокзала.")
    assert not emotion_filter.contains_emotion(neutral)
    assert emotion_filter.matched_emotions(neutral) == []


def test_emotion_filter_ignores_english_words_inside_words(emotion_filter):
    # English labels are matched as whole words only; labels are the 171
    # fine-grained emotions, not the GoEmotions vocabulary (e.g. no "love").
    assert not emotion_filter.contains_emotion("Метод SADCA не относится к эмоциям.")
    assert not emotion_filter.contains_emotion("This is pure love.")
    assert emotion_filter.contains_emotion("He stayed alert all night.")
    assert not emotion_filter.contains_emotion("The alerting system was switched off.")


def test_normalize_and_dedup_key():
    assert corpus.normalize_ws("  a\n\n b\tc ") == "a b c"
    assert corpus.dedup_key("Привет, мир!") == corpus.dedup_key("привет мир")
    # punctuation-only differences are normalised away ...
    assert corpus.dedup_key("Привет, мир!") == corpus.dedup_key("Привет, мир?")
    # ... but different words are not
    assert corpus.dedup_key("Привет, мир!") != corpus.dedup_key("Привет, миры!")
    assert len(corpus.dedup_key("текст")) == 40


def test_split_sentences():
    sents = corpus.split_sentences(
        "Мост соединяет два берега. Поезд отправляется в семь часов утра. "
        "Расписание висит на стене вокзала."
    )
    assert len(sents) == 3
    assert sents[0].startswith("Мост")


def test_pack_paragraph_token_bounds(tokenizer):
    sentence = ("Через реку перекинут мост, по которому ежедневно проезжают "
                "легковые автомобили и автобусы; рядом оборудована пешеходная дорожка.")
    paragraph = " ".join([sentence] * 6)
    chunks = corpus.pack_paragraph(paragraph, tokenizer)
    assert chunks, "expected at least one fragment"
    for chunk in chunks:
        n = corpus.count_tokens(tokenizer, chunk)
        assert n <= corpus.NEUTRAL_TOKEN_MAX, (n, chunk[:80])
    # fragments must be built from whole sentences, in order
    joined = " ".join(chunks)
    assert joined.replace(" ", "") == corpus.normalize_ws(paragraph).replace(" ", "")


def test_neutral_chunk_ok(emotion_filter):
    good = ("Мост через реку построен из железобетона; длина пролёта составляет "
            "сто двадцать метров, а опоры установлены на бетонных основаниях. "
            "По мосту проходит двухполосная дорога и пешеходная дорожка.")
    ok, reason = corpus.neutral_chunk_ok(good, emotion_filter)
    assert ok, reason
    ok, reason = corpus.neutral_chunk_ok(good + " Какой прекрасный вид!", emotion_filter)
    assert not ok and reason == "punctuation"
    ok, reason = corpus.neutral_chunk_ok(good + " Его охватил страх.", emotion_filter)
    assert not ok and reason == "emotion_word"


# ---------------------------------------------------------------------------
# generation plan / prompts
# ---------------------------------------------------------------------------

def test_prompt_templates_structure(generation_prompts):
    styles = generation_prompts["styles"]
    assert len(styles) == 5
    assert [s["id"] for s in styles] == list(corpus.GENERATION_STYLES)
    assert len(generation_prompts["topics_ru"]) >= 10
    for style in styles:
        assert "user_template" in style
        assert "{requirements}" in style["user_template"]
    templates = generation_prompts["requirements_template"]
    text = "\n".join(templates)
    for placeholder in ("{emotion_en}", "{forbidden_stems}", "{min_tokens}", "{max_tokens}"):
        assert placeholder in text


def test_neutral_prompt_templates():
    prompts = corpus.load_json(corpus.NEUTRAL_PROMPTS_PATH)
    assert len(prompts["topics_ru"]) >= 20
    assert prompts.get("system")
    assert "{requirements}" in prompts["user_template"]


def test_build_generation_plan(emotions, generation_prompts, emotion_filter):
    plan = corpus.build_generation_plan(
        emotions=emotions, prompts=generation_prompts, n_per_emotion=2,
        seed=20260202, emotion_filter=emotion_filter,
    )
    assert len(plan) == 171 * 2 == 342
    assert len({item["id"] for item in plan}) == 342
    by_emotion: dict[str, list[dict]] = {}
    for item in plan:
        by_emotion.setdefault(item["emotion"], []).append(item)
        assert item["style"] in corpus.GENERATION_STYLES
        assert item["forbidden_stems"] == emotion_filter.forbidden_stems(item["emotion"])
        assert len(item["messages"]) == 2
        assert item["messages"][0]["role"] == "system"
        user = item["messages"][1]["content"]
        assert item["emotion"] in user
        assert item["forbidden_stems"][0] in user
        assert "{" not in user and "}" not in user  # all placeholders substituted
        assert str(item["min_tokens"]) in user and str(item["max_tokens"]) in user
    assert set(by_emotion) == set(emotion_filter.by_emotion)
    for en, items in by_emotion.items():
        assert len(items) == 2
        assert len({it["style"] for it in items}) == 2  # distinct styles per emotion


def test_write_generation_plan(tmp_path, emotions, generation_prompts, emotion_filter):
    plan = corpus.build_generation_plan(
        emotions=emotions[:3], prompts=generation_prompts, n_per_emotion=2,
        seed=7, emotion_filter=emotion_filter,
    )
    path = tmp_path / "plan.jsonl"
    stats = corpus.write_generation_plan(plan, str(path))
    assert stats["n"] == 6
    assert stats["n_emotions"] == 3
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 6
    assert lines[0]["messages"][1]["content"]


def test_neutral_fallback_plan():
    prompts = corpus.load_json(corpus.NEUTRAL_PROMPTS_PATH)
    plan = corpus.build_neutral_plan(prompts=prompts, n_texts=7, seed=1)
    assert len(plan) == 7
    assert len({item["id"] for item in plan}) == 7
    for item in plan:
        user = item["messages"][1]["content"]
        assert item["topic_ru"] in user
        assert "{" not in user and "}" not in user


# ---------------------------------------------------------------------------
# written artifacts
# ---------------------------------------------------------------------------

def test_neutral_corpus_artifact(emotion_filter, tokenizer):
    if not os.path.exists(corpus.NEUTRAL_PATH):
        pytest.skip("neutral corpus is not built yet")
    records = corpus.read_jsonl(corpus.NEUTRAL_PATH)
    assert len(records) >= 1500, f"only {len(records)} neutral texts"
    report = corpus.validate_neutral_records(records, emotion_filter, tokenizer)
    assert report["ok"], report["errors_sample"]
    assert report["duplicate_texts"] == 0
    assert report["emotion_free"]
    assert all(set(r) >= {"id", "text", "source"} for r in records)
    assert all(r["source"].startswith("wikipedia_ru") for r in records)


def test_goemotions_artifacts(emotion_filter):
    checked = 0
    for lang, path in (("en", corpus.GOEMOTIONS_EN_PATH), ("ru", corpus.GOEMOTIONS_RU_PATH)):
        if not os.path.exists(path):
            continue
        records = corpus.read_jsonl(path)
        report = corpus.validate_goemotions_records(records, lang)
        assert report["ok"], report["errors_sample"]
        assert report["n"] >= 500
        assert report["n_labeled"] >= 27 * 10
        assert report["n_neutral"] >= 50
        assert report["min_label_count"] >= 10
        assert report["duplicate_texts"] == 0
        checked += 1
    if checked == 0:
        pytest.skip("GoEmotions corpora are not built yet")


def test_generated_corpus_artifact(emotion_filter, tokenizer):
    if not os.path.exists(corpus.VALIDATION_GENERATED_PATH):
        pytest.skip("generated validation corpus B is not generated yet (API is started by the Lead)")
    records = corpus.read_jsonl(corpus.VALIDATION_GENERATED_PATH)
    report = corpus.validate_generated_records(records, emotion_filter, tokenizer)
    assert report["ok"], report["errors_sample"]
    assert report["n_emotions"] == 171


def test_corpus_meta_artifact():
    if not os.path.exists(corpus.CORPUS_META_PATH):
        pytest.skip("corpus_meta.json is not written yet")
    meta = corpus.load_json(corpus.CORPUS_META_PATH)
    for key in ("files", "sources", "counts", "methodology", "checks"):
        assert key in meta
    assert meta["counts"]["neutral"]
    # hashes of all existing corpora must match
    for name, entry in meta["files"].items():
        path = os.path.join(PROJECT_ROOT, entry["path"])
        if not os.path.exists(path):
            continue
        assert entry["sha256"] == corpus.file_sha256(path), f"hash mismatch for {name}"
    for name in ("wikipedia_ru", "goemotions_en", "goemotions_ru"):
        assert meta["sources"][name]["license"]
        assert meta["sources"][name]["downloaded_at"]
    assert meta["all_checks_ok"]
    neutral_check = meta["checks"]["neutral"]
    assert neutral_check["ok"] and neutral_check["n"] == meta["counts"]["neutral"]


def test_corpus_b_plan_artifact():
    if not os.path.exists(corpus.GENERATION_PLAN_PATH):
        pytest.skip("corpus B plan is not written yet")
    plan = corpus.read_jsonl(corpus.GENERATION_PLAN_PATH)
    assert len(plan) == 342
    emotions = {item["emotion"] for item in plan}
    assert len(emotions) == 171
    assert all(item["style"] in corpus.GENERATION_STYLES for item in plan)


# ---------------------------------------------------------------------------
# CLI smoke tests
# ---------------------------------------------------------------------------

def test_script_help():
    assert os.path.exists(SCRIPT)
    proc = subprocess.run(
        [sys.executable, SCRIPT, "--help"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "generated" in proc.stdout


def test_script_generated_dry_run(tmp_path):
    plan_path = tmp_path / "validation_generated_plan.jsonl"
    proc = subprocess.run(
        [sys.executable, SCRIPT, "generated", "--dry-run",
         "--plan-out", str(plan_path), "--limit-emotions", "5"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    assert plan_path.exists()
    plan = [json.loads(line) for line in plan_path.read_text(encoding="utf-8").splitlines()]
    assert len(plan) == 5 * corpus.GENERATION_N_PER_EMOTION
    assert "no API calls" in proc.stdout

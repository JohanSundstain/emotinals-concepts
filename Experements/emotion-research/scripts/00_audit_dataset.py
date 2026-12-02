"""Stage 0a — full dataset audit (no GPU required).

Checks performed:
  * record count, JSON validity, required fields and types
  * unique stories / duplicate ids / duplicate texts (normalised)
  * emotions, topics, per-(emotion, topic) counts
  * story length in characters and in Qwen3 tokens
  * share of stories that directly mention the target emotion (leakage)
  * rejected.jsonl breakdown (rejection reasons)
  * invalid UTF-8 / corrupted lines

Outputs -> results/00_audit/
  audit_summary.json
  per_combination_counts.csv
  emotion_stats.csv
  topic_stats.csv
  duplicates.json
  invalid_records.json
  length_distribution.csv
  token_lengths.npy
  figures/*.png
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src.utils.common import (count_lines, dataset_path, environment_info,  # noqa: E402
                              load_configs, now_iso, resolve_path, results_root,
                              save_json, set_seed)

OUT = os.path.join(ROOT, "results", "00_audit")
DATA = ""
FIG = os.path.join(OUT, "figures")

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _WS.sub(" ", (text or "").strip())


def dedup_key(text: str) -> str:
    t = (text or "").lower()
    t = _WS.sub(" ", t).strip()
    t = "".join(ch for ch in t if ch.isalnum())
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def load_emotions_meta(path):
    meta = json.load(open(path, encoding="utf-8"))
    return {e["en"]: [s.lower() for s in e.get("ru", [])] for e in meta}, meta


def mentions_emotion(story: str, stems) -> bool:
    s = (story or "").lower()
    for stem in stems:
        if stem and stem in s:
            return True
    return False


def main(argv=None):
    global OUT, FIG
    import argparse

    ap = argparse.ArgumentParser(description="Audit the prepared story dataset")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--results-root", default=None)
    args = ap.parse_args(argv)
    cfg = load_configs(args.config_dir)
    res_root = resolve_path(args.results_root) if args.results_root else results_root(cfg)
    OUT = resolve_path(args.out) if args.out else os.path.join(res_root, "00_audit")
    FIG = os.path.join(OUT, "figures")
    set_seed(42)
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    stories_path = resolve_path(args.dataset) if args.dataset else dataset_path(cfg)
    rejected_path = resolve_path(cfg["data"]["paths"]["rejected"])
    emotions_path = resolve_path(cfg["data"]["paths"]["emotions_meta"])
    emotions_stems, emotions_meta = load_emotions_meta(emotions_path)

    # ---------- 1. read raw bytes, detect corrupt lines ----------
    raw = open(stories_path, "rb").read()
    text = raw.decode("utf-8", errors="replace")
    bad_utf8 = text.count("\ufffd")
    lines = [l for l in text.split("\n") if l.strip()]

    invalid = []
    records = []
    for i, line in enumerate(lines):
        try:
            r = json.loads(line)
        except Exception as e:
            invalid.append({"line": i, "reason": "json_parse_error", "error": str(e),
                            "snippet": line[:200]})
            continue
        missing = [k for k in ("id", "emotion", "topic", "story") if k not in r]
        if missing:
            invalid.append({"line": i, "reason": "missing_fields", "fields": missing})
            continue
        if not isinstance(r["story"], str) or not r["story"].strip():
            invalid.append({"line": i, "reason": "empty_story", "id": r.get("id")})
            continue
        if r.get("status") not in (None, "accepted"):
            invalid.append({"line": i, "reason": "status_not_accepted", "id": r.get("id"),
                            "status": r.get("status")})
        records.append(r)

    # ---------- 2. identifiers & duplicates ----------
    ids = [r["id"] for r in records]
    id_counts = collections.Counter(ids)
    dup_ids = {k: v for k, v in id_counts.items() if v > 1}
    text_keys = collections.defaultdict(list)
    for i, r in enumerate(records):
        text_keys[dedup_key(r["story"])].append(i)
    dup_texts = {k: v for k, v in text_keys.items() if len(v) > 1}
    dup_text_examples = []
    for k, v in list(dup_texts.items())[:20]:
        dup_text_examples.append({"indices": v, "ids": [records[i]["id"] for i in v],
                                  "emotions": [records[i]["emotion"] for i in v],
                                  "story_head": records[v[0]]["story"][:160]})

    emotions = collections.Counter(r["emotion"] for r in records)
    topics = collections.Counter(r["topic"] for r in records)
    combos = collections.Counter((r["emotion"], r["topic"]) for r in records)

    # ---------- 3. text lengths + tokeniser ----------
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["model"]["local_path"])
    chars = np.asarray([len(r["story"]) for r in records], dtype=np.int32)
    n_tok = np.zeros(len(records), dtype=np.int32)
    for i, r in enumerate(records):
        n_tok[i] = len(tok(r["story"], add_special_tokens=True)["input_ids"])

    def dist(a):
        a = np.asarray(a)
        return {
            "mean": float(a.mean()), "std": float(a.std()),
            "min": int(a.min()), "p1": float(np.percentile(a, 1)),
            "p5": float(np.percentile(a, 5)), "p25": float(np.percentile(a, 25)),
            "median": float(np.median(a)), "p75": float(np.percentile(a, 75)),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
            "max": int(a.max()),
        }

    # ---------- 4. emotion mention (leakage) ----------
    mention = np.zeros(len(records), dtype=bool)
    mention_by_emotion = collections.Counter()
    for i, r in enumerate(records):
        stems = emotions_stems.get(r["emotion"], [r["emotion"].lower()])
        m = mentions_emotion(r["story"], stems)
        mention[i] = m
        if m:
            mention_by_emotion[r["emotion"]] += 1

    # ---------- 5. rejected file ----------
    rej = {"n_records": 0, "reasons": {}, "invalid": 0}
    if os.path.exists(rejected_path):
        for line in open(rejected_path, encoding="utf-8", errors="replace"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                rej["invalid"] += 1
                continue
            rej["n_records"] += 1
            rej["reasons"][r.get("rejection_reason", "unknown")] = \
                rej["reasons"].get(r.get("rejection_reason", "unknown"), 0) + 1

    # ---------- 6. write tables ----------
    with open(os.path.join(OUT, "per_combination_counts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["emotion", "topic", "n_stories"])
        for (e, t), c in sorted(combos.items()):
            w.writerow([e, t, c])

    with open(os.path.join(OUT, "emotion_stats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["emotion", "n_stories", "n_topics", "n_mention", "mention_rate",
                    "chars_mean", "tokens_mean", "tokens_min", "tokens_max"])
        idx_by_em = collections.defaultdict(list)
        for i, r in enumerate(records):
            idx_by_em[r["emotion"]].append(i)
        for e in sorted(idx_by_em):
            ix = idx_by_em[e]
            w.writerow([e, len(ix), len({records[i]["topic"] for i in ix}),
                        int(mention[ix].sum()), float(mention[ix].mean()),
                        float(chars[ix].mean()), float(n_tok[ix].mean()),
                        int(n_tok[ix].min()), int(n_tok[ix].max())])

    topic_emotions = collections.defaultdict(set)
    for r in records:
        topic_emotions[r["topic"]].add(r["emotion"])
    with open(os.path.join(OUT, "topic_stats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["topic", "n_stories", "n_emotions"])
        for t, c in sorted(topics.items()):
            w.writerow([t, c, len(topic_emotions[t])])

    save_json({"n_duplicate_ids": len(dup_ids), "duplicate_ids": dict(list(dup_ids.items())[:200]),
               "n_duplicate_texts": len(dup_texts), "examples": dup_text_examples},
              os.path.join(OUT, "duplicates.json"))
    save_json({"n_invalid": len(invalid), "records": invalid[:500],
               "bad_utf8_chars": bad_utf8}, os.path.join(OUT, "invalid_records.json"))
    np.save(os.path.join(OUT, "token_lengths.npy"), n_tok)

    with open(os.path.join(OUT, "length_distribution.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "bin_start", "bin_end", "count"])
        for kind, arr in (("chars", chars), ("tokens", n_tok)):
            hist, edges = np.histogram(arr, bins=30)
            for a, b, c in zip(edges[:-1], edges[1:], hist):
                w.writerow([kind, float(a), float(b), int(c)])

    # ---------- 7. summary ----------
    combo_counts = np.asarray(list(combos.values()))
    summary = {
        "audited_at": now_iso(),
        "dataset_path": stories_path,
        "file_bytes": len(raw),
        "n_lines": len(lines),
        "n_records_parsed": len(records),
        "n_invalid_records": len(invalid),
        "n_duplicate_ids": len(dup_ids),
        "n_duplicate_ids_records": int(sum(v - 1 for v in dup_ids.values())),
        "n_duplicate_texts": len(dup_texts),
        "n_unique_stories": len(text_keys),
        "n_emotions": len(emotions),
        "n_topics": len(topics),
        "n_combinations": len(combos),
        "n_expected_combinations": cfg["data"]["dataset"]["expected_emotions"] *
                                   cfg["data"]["dataset"]["expected_topics"],
        "combination_count_distribution": dict(collections.Counter(combo_counts.tolist())),
        "combinations_below_expected": int((combo_counts < 12).sum()),
        "combinations_above_expected": int((combo_counts > 12).sum()),
        "min_combination_count": int(combo_counts.min()),
        "max_combination_count": int(combo_counts.max()),
        "char_length": dist(chars),
        "token_length": dist(n_tok),
        "n_stories_le_50_tokens": int((n_tok <= 50).sum()),
        "n_stories_lt_51_tokens": int((n_tok < 51).sum()),
        "mean_story_tokens": float(n_tok.mean()),
        "total_story_tokens": int(n_tok.sum()),
        "emotion_mention": {
            "n_mention": int(mention.sum()),
            "share_mention": float(mention.mean()),
            "by_emotion": dict(sorted(mention_by_emotion.items())),
        },
        "rejected": rej,
        "topics_meta_count": len(json.load(open(cfg["data"]["paths"]["topics_meta"]))) if os.path.exists(
            cfg["data"]["paths"]["topics_meta"]) else None,
        "emotions_meta_count": len(emotions_meta),
        "environment": environment_info(),
        "notes": [
            "Token counts are from the Qwen3 tokenizer with add_special_tokens=True (no chat template).",
            "Stories with token length <= 50 cannot be pooled from token 50 (zero in this dataset).",
            "Emotion mention is checked with the Russian word stems from emotions.json.",
        ],
    }
    save_json(summary, os.path.join(OUT, "audit_summary.json"))
    print(json.dumps({k: summary[k] for k in (
        "n_records_parsed", "n_invalid_records", "n_duplicate_ids", "n_duplicate_texts",
        "n_emotions", "n_topics", "n_combinations", "n_stories_le_50_tokens",
        "share_mention") if k in summary}, indent=2, ensure_ascii=False))
    print(json.dumps(summary["token_length"], indent=1))

    # ---------- 8. figures ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(chars, bins=60, color="#4477aa")
    ax[0].set(title="Story length (characters)", xlabel="characters", ylabel="stories")
    ax[1].hist(n_tok, bins=60, color="#ee6677")
    ax[1].set(title="Story length (Qwen3 tokens)", xlabel="tokens", ylabel="stories")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "length_distributions.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(combo_counts, bins=np.arange(0, 15) - 0.5, color="#66ccee")
    ax.set(title="Stories per (emotion, topic) combination", xlabel="stories", ylabel="combinations")
    ax.set_xticks(range(0, 15))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "combination_counts.png"), dpi=140)
    plt.close(fig)

    er = np.asarray([mention[ix].mean() for ix in idx_by_em.values()])
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(er, bins=30, color="#cc6677")
    ax.set(title="Direct target-emotion mention rate per emotion (leakage check)",
           xlabel="share of stories mentioning the target emotion", ylabel="emotions")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "mention_rate_per_emotion.png"), dpi=140)
    plt.close(fig)
    print("audit done ->", OUT, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())

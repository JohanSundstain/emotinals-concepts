"""Stage 0b: aggregate the manual/AI quality review of the 300-story sample.

Pipeline
--------
1. MERGE (optional, automatic when raw assessments are available)
   Collect the reviewer's structured assessments (one JSON per batch, or a
   single consolidated ``quality_review_ai.json``), validate them (every
   ``review_id`` covered exactly once, verdict in {matches, partial, mismatch},
   confidence 1..5, flags 0/1, non-empty notes), and write

     results/00_quality/quality_review_ai.json   raw reviewer ratings
     results/00_quality/quality_sample_review.csv filled rubric template

2. SUMMARIZE
   Aggregate the filled CSV into ``quality_review_summary.json``:
   verdict shares + Wilson CI, mean confidence, share of explicit target
   mentions / synonym leaks / other-emotion mentions, per-emotion table,
   and the lists of problematic stories.

The script is deterministic and re-runnable: if the CSV is already filled and
no raw assessments are present, only the summary is regenerated.

Usage (inside the ``emotion-work`` container):
    python3 scripts/00c_summarize_quality.py
    python3 scripts/00c_summarize_quality.py --no-merge
    python3 scripts/00c_summarize_quality.py --merge --assess-dir scripts/.quality_scratch
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from collections import OrderedDict
from datetime import datetime, timezone

ROOT = "/work/emotion-research"
QDIR = os.path.join(ROOT, "results", "00_quality")
SAMPLE = os.path.join(QDIR, "quality_sample.json")
REVIEW_CSV = os.path.join(QDIR, "quality_sample_review.csv")
RAW_JSON = os.path.join(QDIR, "quality_review_ai.json")
SUMMARY = os.path.join(QDIR, "quality_review_summary.json")
DEFAULT_ASSESS_DIR = os.path.join(ROOT, "scripts", ".quality_scratch")

CSV_COLUMNS = ["review_id", "dataset_id", "emotion", "topic_short", "verdict",
               "confidence_1_5", "target_mentioned", "synonym_leak",
               "other_emotion_mention", "notes"]
VERDICTS = ("matches", "partial", "mismatch")
REQUIRED = ("review_id", "verdict", "confidence_1_5", "target_mentioned",
            "synonym_leak", "other_emotion_mention", "notes")
REVIEWER = "AI agent (LLM-based coding agent), NOT a human expert"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


# --------------------------------------------------------------------------- #
# merge
# --------------------------------------------------------------------------- #
def _check_item(it: dict, where: str) -> None:
    missing = [k for k in REQUIRED if k not in it]
    if missing:
        raise SystemExit(f"{where}: missing fields {missing} in {it.get('review_id')!r}")
    if it["verdict"] not in VERDICTS:
        raise SystemExit(f"{where}: bad verdict {it['verdict']!r} for {it['review_id']}")
    conf = it["confidence_1_5"]
    if not isinstance(conf, int) or not 1 <= conf <= 5:
        raise SystemExit(f"{where}: bad confidence {conf!r} for {it['review_id']}")
    for flag in ("target_mentioned", "synonym_leak", "other_emotion_mention"):
        if it[flag] not in (0, 1, True, False):
            raise SystemExit(f"{where}: bad {flag} {it[flag]!r} for {it['review_id']}")
        it[flag] = int(it[flag])
    if not str(it["notes"]).strip():
        raise SystemExit(f"{where}: empty notes for {it['review_id']}")


def collect_assessments(assess_dir: str, raw_json: str) -> "OrderedDict[str, dict]":
    by_id: "OrderedDict[str, dict]" = OrderedDict()
    files = sorted(glob.glob(os.path.join(assess_dir, "batch_*.json"))) if assess_dir else []
    for path in files:
        doc = load_json(path)
        items = doc["items"] if isinstance(doc, dict) else doc
        for it in items:
            _check_item(it, os.path.basename(path))
            rid = it["review_id"]
            if rid in by_id:
                prev = by_id[rid]
                same = all(prev[k] == it[k] for k in REQUIRED)
                if not same:
                    raise SystemExit(f"conflicting assessments for {rid!r} "
                                     f"({os.path.basename(path)} vs earlier batch)")
            by_id[rid] = it
    if os.path.exists(raw_json):
        doc = load_json(raw_json)
        items = doc["items"] if isinstance(doc, dict) else doc
        for it in items:
            _check_item(it, os.path.basename(raw_json))
            by_id.setdefault(it["review_id"], it)
    return by_id


def merge_assessments(sample: list, assess_dir: str, raw_json: str) -> int:
    if not assess_dir or not os.path.isdir(assess_dir):
        if not os.path.exists(raw_json):
            print("[merge] no raw assessments found -- summarizing existing CSV only")
            return 0
    assessments = collect_assessments(assess_dir, raw_json)
    sample_ids = [r["review_id"] for r in sample]
    missing = [rid for rid in sample_ids if rid not in assessments]
    extra = [rid for rid in assessments if rid not in set(sample_ids)]
    if missing:
        raise SystemExit(f"[merge] missing assessments for {len(missing)} ids: "
                         f"{missing[:10]}{'...' if len(missing) > 10 else ''}")
    if extra:
        raise SystemExit(f"[merge] unknown review_ids: {extra[:10]}")

    os.makedirs(QDIR, exist_ok=True)
    rows = []
    for rec in sample:
        a = assessments[rec["review_id"]]
        rows.append({
            "review_id": rec["review_id"],
            "dataset_id": rec["dataset_id"],
            "emotion": rec["emotion"],
            "topic_short": rec["topic"][:60],
            "verdict": a["verdict"],
            "confidence_1_5": a["confidence_1_5"],
            "target_mentioned": a["target_mentioned"],
            "synonym_leak": a["synonym_leak"],
            "other_emotion_mention": a["other_emotion_mention"],
            "notes": a["notes"],
        })

    with open(REVIEW_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    save_json({
        "created_at": now_iso(),
        "reviewer": REVIEWER,
        "method": ("Stories were read by an LLM coding agent in batches of 30; each story "
                   "judged for how clearly it conveys the target emotion, with explicit "
                   "checks for direct naming of the target emotion, obvious synonyms / "
                   "nominalisations, and explicit mentions of other emotion concepts."),
        "rubric": {
            "verdict": {
                "matches": "the target emotion is clearly conveyed via situation / behaviour / inner reactions",
                "partial": "the emotion is present but weak, blended with another emotion, or needs inference",
                "mismatch": "the target emotion is not readable, or another emotion dominates",
            },
            "confidence_1_5": "1=uncertain, 5=certain (confidence in the verdict)",
            "target_mentioned": "target emotion lexeme itself is named in the story",
            "synonym_leak": "an obvious synonym / nominalisation of the target concept is used",
            "other_emotion_mention": "another emotion concept is explicitly named",
        },
        "n_items": len(rows),
        "items": rows,
    }, raw_json)

    counts = {v: sum(r["verdict"] == v for r in rows) for v in VERDICTS}
    print(f"[merge] {len(rows)} assessments merged; verdicts={counts}")
    return len(rows)


# --------------------------------------------------------------------------- #
# summarize
# --------------------------------------------------------------------------- #
def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, centre - half), min(1.0, centre + half), p)


def read_review_csv(path: str) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 300:
        raise SystemExit(f"[summary] expected 300 rows in {path}, got {len(rows)}")
    for r in rows:
        if not r["verdict"].strip():
            raise SystemExit(f"[summary] empty verdict for {r['review_id']}")
        if not r["confidence_1_5"].strip():
            raise SystemExit(f"[summary] empty confidence for {r['review_id']}")
        if not r["notes"].strip():
            raise SystemExit(f"[summary] empty notes for {r['review_id']}")
        r["confidence_1_5"] = int(r["confidence_1_5"])
        for flag in ("target_mentioned", "synonym_leak", "other_emotion_mention"):
            r[flag] = int(r[flag] or 0)
    return rows


def summarize(rows: list, sample: list, sample_meta: dict) -> dict:
    n = len(rows)
    counts = {v: sum(r["verdict"] == v for r in rows) for v in VERDICTS}
    shares = {v: counts[v] / n for v in VERDICTS}
    lo, hi, p = wilson_ci(counts["matches"], n)

    def pct(k):
        return k / n

    mean_conf = sum(r["confidence_1_5"] for r in rows) / n
    mean_conf_by_verdict = {
        v: (sum(r["confidence_1_5"] for r in rows if r["verdict"] == v) / counts[v]
            if counts[v] else None)
        for v in VERDICTS
    }
    n_target = sum(r["target_mentioned"] for r in rows)
    n_syn = sum(r["synonym_leak"] for r in rows)
    n_other = sum(r["other_emotion_mention"] for r in rows)
    n_any_leak = sum(1 for r in rows if r["target_mentioned"] or r["synonym_leak"])
    n_both_ok = sum(1 for r in rows if not (r["target_mentioned"] or r["synonym_leak"]))

    by_emotion = []
    for emo in sorted({r["emotion"] for r in rows}):
        er = [r for r in rows if r["emotion"] == emo]
        ec = {v: sum(r["verdict"] == v for r in er) for v in VERDICTS}
        by_emotion.append({
            "emotion": emo,
            "n": len(er),
            "matches": ec["matches"],
            "partial": ec["partial"],
            "mismatch": ec["mismatch"],
            "mean_confidence": round(sum(r["confidence_1_5"] for r in er) / len(er), 2),
            "target_mentioned": sum(r["target_mentioned"] for r in er),
            "synonym_leak": sum(r["synonym_leak"] for r in er),
            "other_emotion_mention": sum(r["other_emotion_mention"] for r in er),
            "match_rate": round(ec["matches"] / len(er), 3),
        })

    # automatic screening stats from the sample export (stem-based)
    auto_target = sum(bool(s.get("target_mentioned")) for s in sample)
    auto_other = sum(s.get("n_other_emotion_hits", 0) > 0 for s in sample)
    auto_target_hits_total = sum(len(s.get("target_stem_hits") or []) for s in sample)

    leaks = [{"review_id": r["review_id"], "emotion": r["emotion"],
              "target_mentioned": r["target_mentioned"], "synonym_leak": r["synonym_leak"],
              "notes": r["notes"]}
             for r in rows if r["target_mentioned"] or r["synonym_leak"]]
    mismatches = [{"review_id": r["review_id"], "emotion": r["emotion"],
                   "confidence_1_5": r["confidence_1_5"], "notes": r["notes"],
                   "target_mentioned": r["target_mentioned"],
                   "synonym_leak": r["synonym_leak"]}
                  for r in rows if r["verdict"] == "mismatch"]
    partials = [{"review_id": r["review_id"], "emotion": r["emotion"],
                 "confidence_1_5": r["confidence_1_5"], "notes": r["notes"]}
                for r in rows if r["verdict"] == "partial"]

    table = ["| emotion | n | matches | partial | mismatch | match rate | mean conf | target named | synonym leak | other emot. named |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for e in by_emotion:
        table.append("| {emotion} | {n} | {matches} | {partial} | {mismatch} | {mr:.0%} | "
                     "{mc:.2f} | {target_mentioned} | {synonym_leak} | {other_emotion_mention} |"
                     .format(mr=e["match_rate"], mc=e["mean_confidence"], **e))

    return {
        "generated_at": now_iso(),
        "reviewer": REVIEWER,
        "inputs": {
            "sample": SAMPLE,
            "review_csv": REVIEW_CSV,
            "raw_assessments": RAW_JSON,
            "sample_design": sample_meta.get("design"),
            "sample_seed": sample_meta.get("seed"),
        },
        "n_stories": n,
        "n_emotions": len(by_emotion),
        "verdict_counts": counts,
        "verdict_shares": {k: round(v, 4) for k, v in shares.items()},
        "matches_wilson_ci95": {"point": round(p, 4),
                                "low": round(lo, 4), "high": round(hi, 4)},
        "mean_confidence": round(mean_conf, 3),
        "mean_confidence_by_verdict": {k: (round(v, 3) if v is not None else None)
                                       for k, v in mean_conf_by_verdict.items()},
        "flag_counts": {
            "target_mentioned": n_target,
            "synonym_leak": n_syn,
            "any_target_or_synonym_leak": n_any_leak,
            "clean_of_leaks": n_both_ok,
            "other_emotion_mention": n_other,
        },
        "flag_shares": {
            "target_mentioned": round(pct(n_target), 4),
            "synonym_leak": round(pct(n_syn), 4),
            "any_target_or_synonym_leak": round(pct(n_any_leak), 4),
            "other_emotion_mention": round(pct(n_other), 4),
        },
        "automatic_screening_comparison": {
            "auto_target_mentioned": auto_target,
            "auto_target_stem_hits_total": auto_target_hits_total,
            "manual_target_mentioned": n_target,
            "auto_stories_with_other_emotion_stems": auto_other,
            "manual_other_emotion_mention": n_other,
            "note": ("Automatic target_mentioned uses the emotions.json Russian stems; "
                     "the manual column is the reviewer's judgement and additionally "
                     "captures synonyms / nominalisations the stem list does not cover."),
        },
        "by_emotion": by_emotion,
        "emotion_table_markdown": "\n".join(table),
        "leak_cases": leaks,
        "mismatch_cases": mismatches,
        "partial_cases": partials,
        "limitations": [
            "The review was performed by an AI agent, not a human expert; it is a "
            "reproduction of the paper's manual inspection protocol, not a replacement.",
            "The sample is 300 of 205,200 stories (30 of 171 emotions x 10 stories); "
            "per-emotion estimates rest on only 10 stories each and have wide uncertainty.",
            "The verdict is a subjective judgement; 'partial' is the least stable category.",
            "Leak detection covers explicit lexemes / obvious synonyms; subtler "
            "paraphrases of the target emotion could be missed.",
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default=SAMPLE)
    ap.add_argument("--review-csv", default=REVIEW_CSV)
    ap.add_argument("--raw-json", default=RAW_JSON)
    ap.add_argument("--assess-dir", default=DEFAULT_ASSESS_DIR)
    ap.add_argument("--summary", default=SUMMARY)
    ap.add_argument("--no-merge", action="store_true")
    args = ap.parse_args()

    sample = load_json(args.sample)
    meta = {}
    meta_path = os.path.join(os.path.dirname(args.sample), "quality_sampling_meta.json")
    if os.path.exists(meta_path):
        meta = load_json(meta_path)

    if not args.no_merge:
        merge_assessments(sample, args.assess_dir, args.raw_json)

    rows = read_review_csv(args.review_csv)
    summary = summarize(rows, sample, meta)
    save_json(summary, args.summary)

    c = summary["verdict_counts"]
    print(f"[summary] matches={c['matches']} partial={c['partial']} "
          f"mismatch={c['mismatch']}  (matches share="
          f"{summary['verdict_shares']['matches']:.1%}, "
          f"Wilson 95% CI {summary['matches_wilson_ci95']['low']:.1%}-"
          f"{summary['matches_wilson_ci95']['high']:.1%})")
    print(f"[summary] mean confidence={summary['mean_confidence']:.2f}; "
          f"target_mentioned={summary['flag_counts']['target_mentioned']}; "
          f"synonym_leak={summary['flag_counts']['synonym_leak']}; "
          f"other_emotion_mention={summary['flag_counts']['other_emotion_mention']}")
    print(f"[summary] -> {args.summary}")


if __name__ == "__main__":
    main()

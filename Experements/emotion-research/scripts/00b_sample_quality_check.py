"""Stage 0b: sample 300 stories (30 emotions x 10) for manual quality review.

The sampled stories are exported with automatic diagnostics (target-emotion
mention, any-emotion stem hits, length) and an empty rubric template that a
human/AI reviewer fills in.

Outputs -> results/00_quality/
  quality_sample.json          stories + diagnostics (for review)
  quality_sample_review.csv    rubric template (verdict per story)
  quality_sampling_meta.json   sampling design, seed
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys

sys.path.insert(0, "/work/emotion-research")
from src.utils.common import iter_jsonl, load_configs, now_iso, save_json, set_seed

OUT = "/work/emotion-research/results/00_quality"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-emotions", type=int, default=30)
    ap.add_argument("--n-stories", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)
    cfg = load_configs()

    emotions_meta = json.load(open(cfg["data"]["paths"]["emotions_meta"], encoding="utf-8"))
    stems = {e["en"]: [s.lower() for s in e.get("ru", [])] for e in emotions_meta}
    recs = list(iter_jsonl(cfg["data"]["paths"]["stories"]))
    by_em = {}
    for r in recs:
        by_em.setdefault(r["emotion"], []).append(r)
    emotion_names = sorted(by_em)
    rng = random.Random(args.seed)
    chosen_emotions = rng.sample(emotion_names, args.n_emotions)

    sample = []
    for e in chosen_emotions:
        picks = rng.sample(by_em[e], min(args.n_stories, len(by_em[e])))
        for j, r in enumerate(picks):
            st = r["story"].lower()
            target_hits = [s for s in stems.get(e, []) if s in st]
            all_hits = {}
            for other, sts in stems.items():
                if other == e:
                    continue
                hit = [s for s in sts if s in st]
                if hit:
                    all_hits[other] = hit
            sample.append({
                "review_id": f"{e}__{j+1:02d}",
                "dataset_id": r["id"],
                "emotion": e,
                "topic": r["topic"],
                "story": r["story"],
                "n_chars": len(r["story"]),
                "target_stem_hits": target_hits,
                "target_mentioned": bool(target_hits),
                "other_emotion_stem_hits": all_hits,
                "n_other_emotion_hits": len(all_hits),
            })
    save_json(sample, os.path.join(args.out, "quality_sample.json"))
    with open(os.path.join(args.out, "quality_sample_review.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "dataset_id", "emotion", "topic_short",
                    "verdict", "confidence_1_5", "target_mentioned", "synonym_leak",
                    "other_emotion_mention", "notes"])
        for s in sample:
            w.writerow([s["review_id"], s["dataset_id"], s["emotion"], s["topic"][:60],
                        "", "", int(s["target_mentioned"]), "", "", ""])
    save_json({
        "created_at": now_iso(),
        "design": (f"{args.n_emotions} randomly sampled emotions x {args.n_stories} random "
                   "stories each, seed %d" % args.seed),
        "seed": args.seed,
        "n_emotions": len(chosen_emotions),
        "emotions": chosen_emotions,
        "n_stories": len(sample),
        "n_target_mentioned": sum(s["target_mentioned"] for s in sample),
        "n_with_other_emotion_stems": sum(s["n_other_emotion_hits"] > 0 for s in sample),
        "rubric": {
            "verdict": ["matches", "partial", "mismatch"],
            "confidence_1_5": "1=uncertain, 5=certain",
            "synonym_leak": "story contains an obvious synonym/nominalisation of the target emotion",
            "other_emotion_mention": "story explicitly names another emotion concept",
        },
        "notes": ("Automatic target_mentioned / other_emotion_stem_hits use the Russian stems "
                  "from emotions.json and are only a screening aid; the verdict is the "
                  "reviewer's judgement."),
    }, os.path.join(args.out, "quality_sampling_meta.json"))
    print(f"sampled {len(sample)} stories over {len(chosen_emotions)} emotions -> {args.out}")


if __name__ == "__main__":
    main()

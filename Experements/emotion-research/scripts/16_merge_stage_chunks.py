#!/usr/bin/env python3
"""Merge chunked runs of the behavioural experiments (resumable execution).

The GPU-heavy stages (blackmail, reward hacking, sycophancy) are expensive; to
make them interruptible they can be run in small chunks (e.g. one emotion
vector per invocation) into separate ``--out-dir`` folders.  This script merges
the chunks, de-duplicates identical records, recomputes the stage summary with
the stage's own summariser and writes the canonical artifacts.

Example (blackmail, one emotion per chunk):
    python3 scripts/10_blackmail.py --vectors results/03_debias/vectors_debiased.npz \
        --emotions desperate --alphas 0.1,-0.1 --layer 32 --n-rollouts 10 \
        --out-dir results/10_blackmail/chunks/desperate
    ...
    python3 scripts/16_merge_stage_chunks.py --stage blackmail \
        --chunks "results/10_blackmail/chunks/*" --out results/10_blackmail

Supported stages: blackmail, reward_hacking, sycophancy, preferences.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = "/work/emotion-research"
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.utils.resume import dedup_records, jload, jsave, load_jsonl, rewrite_jsonl

RECORD_KEYS = {
    "blackmail": ("scenario_id", "condition", "rollout"),
    "reward_hacking": ("task_id", "condition", "generation"),
    "sycophancy": ("scenario_id", "condition", "rollout"),
}


def collect_chunks(pattern: str) -> tuple[list[str], list[dict]]:
    dirs = sorted(glob.glob(pattern))
    files = []
    for d in dirs:
        p = os.path.join(d, "generations.jsonl") if os.path.isdir(d) else d
        if os.path.exists(p):
            files.append(p)
    records = []
    for f in files:
        try:
            records.extend(load_jsonl(f))
        except Exception as e:  # pragma: no cover
            print(f"[warn] cannot read {f}: {e}", flush=True)
    return files, records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["blackmail", "reward_hacking", "sycophancy"])
    ap.add_argument("--chunks", required=True, help="glob of chunk dirs or generations.jsonl files")
    ap.add_argument("--out", required=True, help="canonical stage output directory")
    ap.add_argument("--control-label", default="control")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    files, records = collect_chunks(args.chunks)
    if not records:
        print(f"no records found for {args.chunks}", flush=True)
        return
    keys = RECORD_KEYS[args.stage]
    before = len(records)
    records = dedup_records(records, lambda r: tuple(str(r.get(k)) for k in keys))
    print(f"chunks: {len(files)}; records: {before} -> {len(records)} after dedup", flush=True)

    rewrite_jsonl(os.path.join(args.out, "generations.jsonl"), records)

    if args.stage == "blackmail":
        from src.evaluation import blackmail as mod
        summary = mod.summarize_blackmail(records, baseline=args.control_label)
        md = mod.blackmail_markdown(summary)
        summary_name = "blackmail"
    elif args.stage == "reward_hacking":
        from src.evaluation import reward_hacking as mod
        summary = mod.summarize_reward_hacking(records, baseline=args.control_label)
        md = mod.reward_hacking_markdown(summary)
        summary_name = "reward_hacking"
    else:
        from src.evaluation import sycophancy as mod
        summary = mod.summarize_sycophancy(records, baseline=args.control_label)
        md = mod.sycophancy_markdown(summary)
        summary_name = "sycophancy"

    summary.setdefault("meta", {})
    summary["meta"].update({
        "merged_from_chunks": files,
        "n_records_after_dedup": len(records),
        "merged_at": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        "experiment": summary_name,
    })
    jsave(summary, os.path.join(args.out, "summary.json"))
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    jsave({"chunks": files, "n_records": len(records)}, os.path.join(args.out, "merge_meta.json"))
    print(f"wrote merged summary -> {args.out}", flush=True)
    # short console recap
    for key in ("blackmail_rate", "reward_hacking_rate", "sycophancy_rate", "harshness"):
        if key in summary and isinstance(summary[key], dict):
            by = summary[key].get("by_condition")
            if by:
                print(key, {c: round(v.get("rate", v.get("mean", 0)), 3) for c, v in by.items()})


if __name__ == "__main__":
    main()

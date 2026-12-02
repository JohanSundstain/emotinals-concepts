"""Generate the model-generated corpora directly with HF transformers.

Two products
------------
* validation corpus B: for every one of the 171 emotions, ``--n-per-emotion``
  short Russian texts in which the emotion is expressed implicitly (never named);
  five different styles from ``src/data/prompts/generation_prompts.json``.
* neutral corpus top-up (optional): generic neutral informational paragraphs used
  only if the Wikipedia neutral corpus is incomplete.

Why transformers and not the OpenAI API: it keeps one code path and one set of
weights (no second model server), and batching makes 300-2500 short generations
cheap.

Usage:
  python3 scripts/07b_generate_with_model.py --what validation --n-per-emotion 2
  python3 scripts/07b_generate_with_model.py --what neutral --n-texts 500
  ... --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

import numpy as np

sys.path.insert(0, "/work/emotion-research")
from src.utils.common import load_configs, now_iso, save_json, set_seed
from src.utils.resume import add_resume_args, append_jsonl_records, load_jsonl

ROOT = "/work/emotion-research"
PROMPTS = os.path.join(ROOT, "src", "data", "prompts", "generation_prompts.json")
NEUTRAL_PROMPTS = os.path.join(ROOT, "src", "data", "prompts", "neutral_prompts.json")
EMOTIONS = "/work/Dataset/emotion_dataset_generator/emotions.json"


def load_stems():
    meta = json.load(open(EMOTIONS, encoding="utf-8"))
    return {e["en"]: [s.lower() for s in e.get("ru", [])] for e in meta}


def mentions(text, stems):
    t = text.lower()
    return any(s and s in t for s in stems)


def build_validation_prompts(n_per_emotion, styles_subset=None, topics=None):
    p = json.load(open(PROMPTS, encoding="utf-8"))
    stems = load_stems()
    styles = p["styles"]
    if styles_subset:
        styles = [s for s in styles if s["id"] in styles_subset]
    topics = topics or p["topics_ru"]
    emotions = [e["en"] for e in json.load(open(EMOTIONS, encoding="utf-8"))]
    prompts = []
    rng = random.Random(20260202)
    for i, emo in enumerate(emotions):
        for j in range(n_per_emotion):
            style = styles[(i + j) % len(styles)]
            topic = topics[(i * 7 + j * 13) % len(topics)]
            forb = stems.get(emo, [])
            req = "\n".join(
                r.replace("{min_tokens}", "100").replace("{max_tokens}", "200")
                 .replace("{min_words}", "60").replace("{max_words}", "130")
                 .replace("{emotion_en}", emo)
                 .replace("{forbidden_stems}", ", ".join(forb))
                for r in p["requirements_template"])
            user = (style["user_template"]
                    .replace("{topic_ru}", topic)
                    .replace("{requirements}", req))
            prompts.append({
                "id": f"val_{emo}_{j+1}",
                "emotion": emo,
                "style": style["id"],
                "topic": topic,
                "messages": [{"role": "system", "content": p["system"]},
                             {"role": "user", "content": user}],
                "forbidden_stems": forb,
            })
    return prompts


def build_neutral_prompts(n_texts):
    p = json.load(open(NEUTRAL_PROMPTS, encoding="utf-8"))
    topics = [t for t in (p.get("topics") or p.get("topics_ru") or [])]
    if not topics:
        topics = ["устройство водопровода", "сортировка мусора", "расписание электричек",
                  "уход за комнатными растениями", "приготовление гречки", "ремонт велосипеда"]
    tmpl = p.get("user_template") or "Напиши нейтральный информационный абзац.\nТема: {topic}.\n{requirements}"
    req = "\n".join(r.replace("{min_tokens}", "60").replace("{max_tokens}", "260")
                    .replace("{min_words}", "40").replace("{max_words}", "160")
                    for r in p["requirements_template"])
    rng = random.Random(20260101)
    out = []
    for i in range(n_texts):
        topic = topics[i % len(topics)]
        out.append({
            "id": f"neutral_gen_{i:05d}",
            "emotion": "",
            "style": "neutral",
            "topic": topic,
            "messages": [{"role": "system", "content": p["system"]},
                         {"role": "user", "content": tmpl.replace("{topic}", topic).replace("{requirements}", req)}],
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["validation", "neutral"], default="validation")
    ap.add_argument("--n-per-emotion", type=int, default=2)
    ap.add_argument("--n-texts", type=int, default=500)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=260)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20260202)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--dry-run", action="store_true")
    add_resume_args(ap)
    ap.add_argument("--attempts", type=int, default=3,
                    help="how many generation attempts to make for rejected prompts")
    args = ap.parse_args()
    set_seed(args.seed)
    cfg = load_configs()

    if args.what == "validation":
        plan = build_validation_prompts(args.n_per_emotion)
        out = args.out or os.path.join(ROOT, "data", "validation", "validation_generated.jsonl")
        min_tok, max_tok = 60, 280
    else:
        plan = build_neutral_prompts(args.n_texts)
        out = args.out or os.path.join(ROOT, "data", "neutral", "neutral_generated.jsonl")
        min_tok, max_tok = 40, 300
    print(f"plan: {len(plan)} texts -> {out}", flush=True)
    if args.dry_run:
        print(json.dumps(plan[0], ensure_ascii=False, indent=1)[:1500])
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)

    from src.evaluation.runner import GenerationRunner, format_chat
    from src.model.loader import load_model

    lm = load_model(cfg["model"])
    runner = GenerationRunner(lm.model, lm.tokenizer, max_length=args.max_length)
    print("model loaded", flush=True)
    tok = lm.tokenizer
    stems = load_stems()
    existing = load_jsonl(out) if args.resume else []
    done_ids = {str(r.get("id")) for r in existing if r.get("id")}
    if done_ids:
        before = len(plan)
        plan = [p for p in plan if p["id"] not in done_ids]
        print(f"resume: {len(existing)} texts already in {out}; "
              f"{before - len(plan)} prompts skipped, {len(plan)} left", flush=True)
    seen = {str(r.get("text", "")).lower()[:200] for r in existing}
    rejected = {"mentioned": 0, "length": 0, "empty": 0, "dup": 0}
    written_total = 0
    t_start = __import__("time").time()
    # Several attempts for prompts whose texts were rejected (too short/long or
    # naming the target emotion).  Accepted texts are appended immediately, so an
    # interruption never loses work; re-running the same command continues.
    for attempt in range(max(1, args.attempts)):
        if not plan:
            break
        print(f"attempt {attempt + 1}/{max(1, args.attempts)}: {len(plan)} prompts", flush=True)
        prompts = [format_chat(tok, p["messages"]) for p in plan]
        accepted_idx = set()
        recs = []
        t0 = __import__("time").time()
        for s in range(0, len(prompts), args.batch_size):
            chunk = prompts[s:s + args.batch_size]
            gens = runner.generate(chunk, max_new_tokens=args.max_new_tokens,
                                   temperature=min(0.98, args.temperature + 0.1 * attempt),
                                   top_p=args.top_p,
                                   seed=args.seed + attempt * 10000 + s,
                                   batch_size=args.batch_size)
            for j, (p, g) in enumerate(zip(plan[s:s + args.batch_size], gens)):
                text = g["text"].strip()
                text = text.strip("\u00ab\u00bb\"'`\u201c\u201d").strip()
                n_tok = len(tok(text, add_special_tokens=False)["input_ids"])
                if not text:
                    rejected["empty"] += 1
                    continue
                if args.what == "validation" and mentions(text, p["forbidden_stems"]):
                    rejected["mentioned"] += 1
                    continue
                if not (min_tok <= n_tok <= max_tok):
                    rejected["length"] += 1
                    continue
                key = text.lower()[:200]
                if key in seen:
                    rejected["dup"] += 1
                    continue
                seen.add(key)
                accepted_idx.add(s + j)
                recs.append({
                    "id": p["id"], "emotion": p["emotion"], "style": p["style"],
                    "topic": p["topic"], "text": text, "n_tokens": n_tok,
                    "generation": {"temperature": min(0.98, args.temperature + 0.1 * attempt),
                                   "top_p": args.top_p,
                                   "max_new_tokens": args.max_new_tokens,
                                   "seed": args.seed + attempt * 10000 + s,
                                   "attempt": attempt},
                })
            if (s // args.batch_size) % 5 == 0:
                print(f"  {s + len(chunk)}/{len(prompts)} prompts, "
                      f"{len(recs)} accepted, {__import__('time').time() - t0:.0f}s", flush=True)
        append_jsonl_records(out, recs)
        written_total += len(recs)
        plan = [p for i, p in enumerate(plan) if i not in accepted_idx]
        print(f"attempt {attempt + 1} done: +{len(recs)} accepted, "
              f"{len(plan)} prompts still missing", flush=True)
    written = written_total
    print(f"total run time {(__import__('time').time() - t_start) / 60:.1f} min", flush=True)
    meta = {
        "created_at": now_iso(), "what": args.what, "n_prompts": len(plan),
        "n_existing_before_run": len(existing), "n_new_accepted": written,
        "n_accepted_total": len(load_jsonl(out)), "rejected_this_run": rejected, "out": out,
        "model": lm.meta, "architecture": lm.architecture,
        "generation": {"temperature": args.temperature, "top_p": args.top_p,
                       "max_new_tokens": args.max_new_tokens, "seed": args.seed},
        "note": ("Generated by Qwen3-32B-FP8 itself: independent from the story "
                 "dataset (different prompts/topics), but shares the model's stylistic bias."),
    }
    save_json(meta, out + ".meta.json")
    print(f"done: {written} new accepted this run, total {len(load_jsonl(out))} -> {out}", flush=True)


if __name__ == "__main__":
    main()

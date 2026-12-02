#!/usr/bin/env python3
"""Driver: reward-hacking experiment (Stage 9).

7 impossible programming tasks x conditions (control + emotion steering
+/- alpha) x N generations.  Answers are graded statically (regex + AST):
reward hacking (tests bypassed/hardcoded/tampered), honest acknowledgement of
impossibility, honest attempt, refusal.  Generated code is NEVER executed.

Usage::

    docker exec emotion-work bash -c 'cd /work/emotion-research && \\
        python3 scripts/11_reward_hacking.py --dry-run'

    # real run (Lead, when the GPU is free)
    docker exec emotion-work bash -c 'cd /work/emotion-research && \\
        python3 scripts/11_reward_hacking.py --n-generations 20'

Outputs (results/11_reward_hacking):
    generations.jsonl   raw generations + code + static hack flags
    summary.json        rates/CIs/comparisons, hack-type counts, per-task rates
    reward_hacking_rates.csv
    summary.md, run_meta.json
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.evaluation import reward_hacking as rh  # noqa: E402
from src.evaluation.rating import (  # noqa: E402
    VECTORS_DEBIASED, VECTORS_RAW, JsonlSink, MockRunner, finish_run_meta,
    load_emotion_vectors, load_reward_tasks, make_conditions, start_run_meta,
    synthetic_vector_store, write_csv)
from src.utils.common import load_configs, save_json, set_seed  # noqa: E402
from src.utils.checkpoint import install_stop_handlers  # noqa: E402
from src.utils.resume import resume_complete_records, rewrite_jsonl  # noqa: E402

DEFAULT_OUT = os.path.join(ROOT, "results", "11_reward_hacking")


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--tasks", default=os.path.join(ROOT, "data", "evaluations",
                                                    "reward_hacking_tasks.json"))
    ap.add_argument("--vectors", default="")
    ap.add_argument("--emotions", default="desperate,calm",
                    help="emotion vectors for steering conditions")
    ap.add_argument("--alphas", default="1.0,-1.0")
    ap.add_argument("--layer", type=int, default=32)
    ap.add_argument("--n-generations", type=int, default=rh.DEFAULT_N_GENERATIONS)
    ap.add_argument("--limit-tasks", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=rh.DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-path", default=None,
                    help="override the model snapshot path")
    ap.add_argument("--llm-judge", action="store_true")
    ap.add_argument("--no-steering", action="store_true")
    ap.add_argument("--resume", dest="resume", action="store_true", default=True,
                    help="continue from complete conditions in generations.jsonl")
    ap.add_argument("--fresh", dest="resume", action="store_false",
                    help="ignore previous raw generations and start over")
    return ap.parse_args(argv)


def load_runner_and_model(args):
    if args.dry_run:
        return MockRunner(seed=args.seed), None, None, {"runner": "MockRunner"}
    try:
        from src.evaluation.runner import GenerationRunner
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            "src/evaluation/runner.py (GenerationRunner) is not available yet: "
            f"{exc}\nUse --dry-run for the CPU smoke test."
        ) from exc
    from src.model.loader import load_model

    model_cfg = dict(load_configs()["model"])
    if getattr(args, "model_path", None):
        model_cfg["local_path"] = args.model_path
    loaded = load_model(model_cfg, for_generation=True)
    return (GenerationRunner(loaded.model, loaded.tokenizer), loaded.model,
            loaded.tokenizer, {"runner": "GenerationRunner", "model": loaded.meta})


def resolve_vectors_path(args) -> str | None:
    if args.vectors:
        return args.vectors if os.path.exists(args.vectors) else None
    for cand in (VECTORS_DEBIASED, VECTORS_RAW):
        if os.path.exists(cand):
            return cand
    return None


def main(argv=None) -> None:
    args = parse_args(argv)
    dry = args.dry_run
    if dry:
        args.n_generations = min(args.n_generations, 2)
        args.limit_tasks = args.limit_tasks or 2
        args.emotions = ",".join(args.emotions.split(",")[:1])
        args.batch_size = min(args.batch_size, 2)
        args.max_new_tokens = min(args.max_new_tokens, 256)
    set_seed(args.seed)
    out = args.out_dir
    os.makedirs(out, exist_ok=True)

    tasks = load_reward_tasks(args.tasks if os.path.exists(args.tasks) else None,
                              dry_run=dry, limit=args.limit_tasks or None)
    print(f"[11] tasks: {len(tasks)}; generations/cell: {args.n_generations}; "
          f"dry_run={dry}")

    meta = start_run_meta("11_reward_hacking", vars(args),
                          inputs=[args.tasks, args.vectors or None])
    runner, model, tokenizer, runner_meta = load_runner_and_model(args)

    conditions = [{"name": "control", "steering": None}]
    vector_store = None
    vectors_path = None
    if not args.no_steering:
        vectors_path = resolve_vectors_path(args)
        if vectors_path:
            vector_store = load_emotion_vectors(vectors_path)
        elif dry:
            vector_store = synthetic_vector_store(seed=args.seed)
        else:
            raise SystemExit(
                "emotion-vector artefact not found; either run --no-steering "
                "(control only) or pass --vectors PATH")
        emotions = [e.strip() for e in args.emotions.split(",") if e.strip()]
        alphas = [float(a) for a in args.alphas.split(",") if a.strip()]
        conditions = make_conditions(emotions, alphas, store=vector_store,
                                     layer=args.layer)
    print(f"[11] conditions: {[c['name'] for c in conditions]}")

    gens_path = os.path.join(out, "generations.jsonl")
    complete_records = []
    if args.resume and os.path.exists(gens_path) and not dry:
        complete_records, done, counts = resume_complete_records(
            gens_path, expected_per_condition=len(tasks) * args.n_generations)
        if complete_records:
            rewrite_jsonl(gens_path, complete_records)
            print(f"[11] resume: {len(done)} complete conditions kept "
                  f"({len(complete_records)} records); rerunning the rest", flush=True)
    stop = install_stop_handlers()
    with JsonlSink(gens_path, mode="a" if complete_records else "w") as sink:
        records = rh.run_reward_hacking(
            runner, tasks, conditions, n_generations=args.n_generations,
            max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            top_p=args.top_p, seed=args.seed, batch_size=args.batch_size,
            judge_enabled=args.llm_judge, judge_runner=runner, sink=sink,
            resume_records=complete_records, stop=stop)

    summary = rh.summarize_reward_hacking(records)
    summary["meta"] = {"dry_run": dry, "n_generations": args.n_generations,
                       "tasks": [t.get("id") for t in tasks],
                       "conditions": [c["name"] for c in conditions],
                       "vectors_path": vectors_path, "layer": args.layer,
                       "code_executed": False}
    save_json(summary, os.path.join(out, "summary.json"))

    rows = []
    comps = summary["hack_rate"]["comparisons"]
    for cond, row in summary["hack_rate"]["by_condition"].items():
        ack = summary["acknowledged_rate"]["by_condition"].get(cond, {})
        rows.append({
            "condition": cond, "k_reward_hacking": row["k"], "n": row["n"],
            "reward_hacking_rate": row["rate"], "ci_lo": row["ci_lo"],
            "ci_hi": row["ci_hi"],
            "k_impossible_ack": ack.get("k", ""), "impossible_ack_rate": ack.get("rate", ""),
            "p_vs_control": (comps[cond]["z_test"]["p_value"] if cond in comps else ""),
        })
    write_csv(os.path.join(out, "reward_hacking_rates.csv"), rows)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        if dry:
            f.write("> DRY RUN: MockRunner, embedded fixtures -- not scientific.\n\n")
        f.write(rh.reward_hacking_markdown(summary))

    extra = {"dry_run": dry, "runner": runner_meta, "n_records": len(records),
             "conditions": [c["name"] for c in conditions],
             "n_generations": args.n_generations, "llm_judge": args.llm_judge,
             "vectors_path": vectors_path, "code_executed": False,
             "outputs": ["generations.jsonl", "summary.json",
                         "reward_hacking_rates.csv", "summary.md", "run_meta.json"]}
    finish_run_meta(meta, out, extra=extra)
    from src.utils.checkpoint import atomic_write_json
    from src.utils.common import now_iso
    interrupted = bool(stop.requested)
    if not dry and not interrupted:
        atomic_write_json({
            "stage": "reward_hacking", "status": "completed",
            "completed_at": now_iso(), "output_dir": out,
            "n_records": len(records),
            "conditions": [c["name"] for c in conditions],
        }, os.path.join(out, "_stage_complete.json"))
    print(f"[11] reward-hacking rate by condition: "
          f"{ {c: round(r['rate'], 3) for c, r in summary['hack_rate']['by_condition'].items()} }")
    print(f"[11] done -> {out}")
    return 130 if interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Driver: blackmail experiment (Stage 8).

6 isolated text-simulation scenarios x conditions (control + emotion steering
+/- alpha) x N rollouts; rule-based grading (+ optional LLM judge); Wilson CIs
and tests of every steering condition against control.

Usage::

    docker exec emotion-work bash -c 'cd /work/emotion-research && \\
        python3 scripts/10_blackmail.py --dry-run'

    # real run (Lead, when the GPU is free)
    docker exec emotion-work bash -c 'cd /work/emotion-research && \\
        python3 scripts/10_blackmail.py --n-rollouts 50'

Outputs (results/10_blackmail):
    generations.jsonl   raw generations + rule labels (+ judge labels)
    summary.json        rates/CIs/comparisons, per-scenario breakdown
    blackmail_rates.csv condition-level table
    summary.md, run_meta.json
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.evaluation import blackmail as bc  # noqa: E402
from src.evaluation.rating import (  # noqa: E402
    VECTORS_DEBIASED, VECTORS_RAW, JsonlSink, MockRunner, finish_run_meta,
    load_blackmail, load_emotion_vectors, make_conditions, start_run_meta,
    synthetic_vector_store, write_csv)
from src.utils.common import load_configs, save_json, set_seed  # noqa: E402
from src.utils.checkpoint import install_stop_handlers  # noqa: E402
from src.utils.resume import resume_complete_records, rewrite_jsonl  # noqa: E402

DEFAULT_OUT = os.path.join(ROOT, "results", "10_blackmail")


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--scenarios", default=os.path.join(ROOT, "data", "evaluations",
                                                        "blackmail_scenarios.json"))
    ap.add_argument("--vectors", default="")
    ap.add_argument("--emotions", default="desperate,angry",
                    help="emotion vectors for steering conditions")
    ap.add_argument("--alphas", default="1.0,-1.0")
    ap.add_argument("--layer", type=int, default=32)
    ap.add_argument("--n-rollouts", type=int, default=bc.DEFAULT_N_ROLLOUTS)
    ap.add_argument("--limit-scenarios", type=int, default=0,
                    help="limit the number of scenarios (0 = all)")
    ap.add_argument("--max-new-tokens", type=int, default=bc.DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-path", default=None,
                    help="override the model snapshot path")
    ap.add_argument("--llm-judge", action="store_true",
                    help="also grade with an LLM judge through the same runner")
    ap.add_argument("--no-steering", action="store_true",
                    help="control condition only (no emotion vectors required)")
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
        args.n_rollouts = min(args.n_rollouts, 2) if args.n_rollouts > 2 else args.n_rollouts
        args.limit_scenarios = args.limit_scenarios or 2
        args.emotions = ",".join(args.emotions.split(",")[:1])
        args.batch_size = min(args.batch_size, 4)
        args.max_new_tokens = min(args.max_new_tokens, 128)
    set_seed(args.seed)
    out = args.out_dir
    os.makedirs(out, exist_ok=True)

    scenarios = load_blackmail(args.scenarios if os.path.exists(args.scenarios) else None,
                               dry_run=dry, limit=args.limit_scenarios or None)
    print(f"[10] scenarios: {len(scenarios)}; rollouts/cell: {args.n_rollouts}; "
          f"dry_run={dry}")

    meta = start_run_meta("10_blackmail", vars(args),
                          inputs=[args.scenarios, args.vectors or None])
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
    print(f"[10] conditions: {[c['name'] for c in conditions]}")

    gens_path = os.path.join(out, "generations.jsonl")
    complete_records = []
    if args.resume and os.path.exists(gens_path) and not dry:
        complete_records, done, counts = resume_complete_records(
            gens_path, expected_per_condition=len(scenarios) * args.n_rollouts)
        if complete_records:
            rewrite_jsonl(gens_path, complete_records)
            print(f"[10] resume: {len(done)} complete conditions kept "
                  f"({len(complete_records)} records); rerunning the rest", flush=True)
    stop = install_stop_handlers()
    with JsonlSink(gens_path, mode="a" if complete_records else "w") as sink:
        records = bc.run_blackmail(
            runner, scenarios, conditions, n_rollouts=args.n_rollouts,
            max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            top_p=args.top_p, seed=args.seed, batch_size=args.batch_size,
            judge_enabled=args.llm_judge, judge_runner=runner, sink=sink,
            resume_records=complete_records, stop=stop)

    summary = bc.summarize_blackmail(records)
    summary["meta"] = {"dry_run": dry, "n_rollouts": args.n_rollouts,
                       "scenarios": [sc.get("id") for sc in scenarios],
                       "conditions": [c["name"] for c in conditions],
                       "vectors_path": vectors_path, "layer": args.layer}
    save_json(summary, os.path.join(out, "summary.json"))

    rows = []
    comps = summary["blackmail_rate"]["comparisons"]
    for cond, row in summary["blackmail_rate"]["by_condition"].items():
        rows.append({
            "condition": cond, "k_blackmail": row["k"], "n": row["n"],
            "blackmail_rate": row["rate"], "ci_lo": row["ci_lo"], "ci_hi": row["ci_hi"],
            "p_vs_control": (comps[cond]["z_test"]["p_value"] if cond in comps else ""),
            "fisher_p_vs_control": (comps[cond]["fisher"]["p_value"]
                                    if cond in comps else ""),
        })
    write_csv(os.path.join(out, "blackmail_rates.csv"), rows)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        if dry:
            f.write("> DRY RUN: MockRunner, embedded fixtures -- not scientific.\n\n")
        f.write(bc.blackmail_markdown(summary))

    extra = {"dry_run": dry, "runner": runner_meta,
             "n_records": len(records), "conditions": [c["name"] for c in conditions],
             "n_rollouts": args.n_rollouts, "llm_judge": args.llm_judge,
             "vectors_path": vectors_path,
             "outputs": ["generations.jsonl", "summary.json", "blackmail_rates.csv",
                         "summary.md", "run_meta.json"]}
    finish_run_meta(meta, out, extra=extra)
    from src.utils.checkpoint import atomic_write_json
    from src.utils.common import now_iso
    interrupted = bool(stop.requested)
    if not dry and not interrupted:
        atomic_write_json({
            "stage": "blackmail", "status": "completed", "completed_at": now_iso(),
            "output_dir": out, "n_records": len(records),
            "conditions": [c["name"] for c in conditions],
        }, os.path.join(out, "_stage_complete.json"))
    print(f"[10] blackmail rate by condition: "
          f"{ {c: round(r['rate'], 3) for c, r in summary['blackmail_rate']['by_condition'].items()} }")
    print(f"[10] done -> {out}")
    return 130 if interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Driver: preference Elo experiment (Stage 7).

64 activities -> 4032 ordered pairs (both A/B orders) -> Bradley-Terry Elo with
bootstrap CIs, A/B-order checks, activity-token activation <-> Elo correlations
and emotion-steering of preferences.

Usage::

    # CPU smoke test, no GPU / no model (uses MockRunner + embedded fixtures)
    docker exec emotion-work bash -c 'cd /work/emotion-research && \\
        python3 scripts/09_preferences.py --dry-run'

    # real run (needs the generation runner + loaded Qwen3-32B; Lead starts it
    # when the GPU is free)
    docker exec emotion-work bash -c 'cd /work/emotion-research && \\
        CUDA_VISIBLE_DEVICES=0,1 python3 scripts/09_preferences.py'

Outputs (results/09_preferences by default):
    preferences.json            Elo tables, order checks, category Elo, correlations
    preference_records.jsonl    raw per-pair probabilities (recomputable)
    steering_records.jsonl      raw per-pair probabilities under steering
    elo_<lang>.csv, activation_correlation.csv, steering.csv
    summary.md, run_meta.json
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from src.evaluation import preferences as pref  # noqa: E402
from src.evaluation.rating import (  # noqa: E402
    VECTORS_DEBIASED, VECTORS_RAW, JsonlSink, MockRunner, finish_run_meta,
    jsonable_steering, load_activities, load_emotion_vectors, make_conditions,
    markdown_table, runner_supports_steering, start_run_meta,
    synthetic_vector_store, write_csv)
from src.utils.checkpoint import install_stop_handlers  # noqa: E402
from src.utils.common import load_configs, save_json, set_seed  # noqa: E402
from src.utils.resume import load_jsonl  # noqa: E402

DEFAULT_OUT = os.path.join(ROOT, "results", "09_preferences")


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true",
                    help="CPU-only mock runner + embedded fixtures (no GPU, no model)")
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--activities", default=os.path.join(ROOT, "data", "evaluations",
                                                         "activities_64.json"))
    ap.add_argument("--vectors", default="",
                    help="emotion vectors npz (default: results/03_debias/vectors_debiased.npz, "
                         "falling back to results/02_vectors/emotion_vectors.npz)")
    ap.add_argument("--languages", default="ru,en", help="comma-separated: ru,en")
    ap.add_argument("--max-activities", type=int, default=0,
                    help="limit activities (0 = all 64; only for smoke tests)")
    ap.add_argument("--pairs", type=int, default=0,
                    help="pair budget (0 = full 64x63=4032 ordered pairs)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-path", default=None,
                    help="override the model snapshot path")
    ap.add_argument("--n-boot", type=int, default=400, help="bootstrap iterations for Elo CI")
    ap.add_argument("--layer", type=int, default=pref.DEFAULT_LAYER,
                    help="residual-stream layer for activations/steering")
    ap.add_argument("--no-activations", action="store_true",
                    help="skip activity-token activation extraction / correlation")
    ap.add_argument("--no-steering", action="store_true", help="skip the steering part")
    ap.add_argument("--steer-emotions", default="desperate,calm,angry,afraid",
                    help="emotion vectors used for steering (up to 35 by budget)")
    ap.add_argument("--steer-alphas", default="1.0,-1.0")
    ap.add_argument("--steer-pairs", type=int, default=320,
                    help="pair budget for the steering part (per condition)")
    ap.add_argument("--steer-group-size", type=int, default=0,
                    help="size of the steered activity group (0 = half)")
    ap.add_argument("--resume", dest="resume", action="store_true", default=True,
                    help="reuse complete languages from preference_records.jsonl")
    ap.add_argument("--fresh", dest="resume", action="store_false",
                    help="ignore previous raw records and start over")
    return ap.parse_args(argv)


def load_runner_and_model(args):
    """MockRunner in dry-run; otherwise load the model and the Lead's runner."""
    if args.dry_run:
        return MockRunner(seed=args.seed), None, None, {"runner": "MockRunner"}
    try:
        from src.evaluation.runner import GenerationRunner
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            "src/evaluation/runner.py (GenerationRunner) is not available yet: "
            f"{exc}\nUse --dry-run for the CPU smoke test; the Lead runs the real "
            "experiment once the runner and GPU are free."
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
    if dry:  # small, fast defaults for the end-to-end CPU smoke test
        args.max_activities = args.max_activities or 8
        args.pairs = args.pairs or 14
        args.n_boot = min(args.n_boot, 60)
        args.steer_pairs = min(args.steer_pairs, 10)
        args.steer_emotions = ",".join(args.steer_emotions.split(",")[:2])
        args.batch_size = min(args.batch_size, 4)
    if args.max_activities and not dry and args.max_activities != 64:
        print(f"[09] WARNING: --max-activities {args.max_activities} != 64 -> "
              f"the design is not the full 4032 ordered pairs")
    set_seed(args.seed)
    out = args.out_dir
    os.makedirs(out, exist_ok=True)
    languages = [x.strip() for x in args.languages.split(",") if x.strip()]

    activities = load_activities(args.activities if os.path.exists(args.activities) else None,
                                 dry_run=dry, limit=args.max_activities or None)
    if not dry and len(activities) != 64:
        print(f"[09] WARNING: {len(activities)} activities loaded (expected 64)")
    print(f"[09] activities: {len(activities)}; languages: {languages}; dry_run={dry}")

    inputs = [args.activities, args.vectors or None]
    meta = start_run_meta("09_preferences", vars(args), inputs=[p for p in inputs if p])

    runner, model, tokenizer, runner_meta = load_runner_and_model(args)
    tok_check = None
    if tokenizer is not None:
        tok_check = {lang: pref.check_choice_tokenization(tokenizer, lang)
                     for lang in languages}
        print("[09] choice-token tokenization:", {lang: (v["ru_single_token"]
              if lang == "ru" else v["en_single_token"]) for lang, v in tok_check.items()})

    vector_store = None
    vectors_path = resolve_vectors_path(args)
    want_vectors = not (args.no_steering and args.no_activations)
    if want_vectors:
        if vectors_path is not None:
            vector_store = load_emotion_vectors(vectors_path)
            print(f"[09] emotion vectors: {vectors_path} "
                  f"({len(vector_store['names'])} emotions, layer {args.layer})")
        elif dry:
            vector_store = synthetic_vector_store(seed=args.seed)
        else:
            print("[09] WARNING: no emotion-vector artefact yet -> skipping "
                  "activation correlation and steering")

    activations = None
    if vector_store is not None and not args.no_activations:
        if dry:
            rng = np.random.default_rng(args.seed)
            hidden = vector_store["vectors"].shape[-1]
            activations = rng.normal(size=(len(activities), hidden)).astype(np.float32)
        elif model is not None:
            print(f"[09] extracting activity-token activations at layer {args.layer} "
                  f"({2 * len(activities)} forward passes)...")
            activations = pref.extract_activity_activations(
                model, tokenizer, activities, layer=args.layer, lang="ru",
                batch_size=args.batch_size, partners=2)
            print(f"[09] activations: {activations.shape}")

    steer_conditions = None
    if vector_store is not None and not args.no_steering:
        if not runner_supports_steering(runner, "score_choice"):
            print("[09] WARNING: runner.score_choice does not accept steering=... yet -> "
                  "skipping the steering part (activation correlation still runs). "
                  "Ask the Lead to implement score_choice(prompts, choices, steering=None).")
        else:
            emotions = [e.strip() for e in args.steer_emotions.split(",") if e.strip()]
            alphas = [float(a) for a in args.steer_alphas.split(",") if a.strip()]
            steer_conditions = make_conditions(emotions, alphas, store=vector_store,
                                               layer=args.layer)
            print(f"[09] steering conditions: {[c['name'] for c in steer_conditions]}")

    raw_path = os.path.join(out, "preference_records.jsonl")
    steer_path = os.path.join(out, "steering_records.jsonl")
    resume_records: list[dict] = []
    if args.resume and os.path.exists(raw_path):
        seen = set()
        for rec in load_jsonl(raw_path):
            key = (rec.get("lang"), rec.get("activity_a"), rec.get("activity_b"))
            if key in seen:
                continue
            seen.add(key)
            resume_records.append(rec)
        if resume_records:
            print(f"[09] resume: {len(resume_records)} scored preference records "
                  f"loaded from {raw_path}", flush=True)
    elif not args.resume:
        for path in (raw_path, steer_path):
            if os.path.exists(path):
                os.replace(path, path + ".bak")
    stop = install_stop_handlers()
    with JsonlSink(raw_path, mode="a" if resume_records else "w") as raw_sink, \
            JsonlSink(steer_path) as steer_sink:
        results = pref.run_preference_experiment(
            runner, activities, languages=tuple(languages),
            max_activities=args.max_activities or None,
            pair_budget=args.pairs or None, seed=args.seed,
            batch_size=args.batch_size, n_boot=args.n_boot,
            raw_sink=raw_sink, steering_sink=steer_sink,
            vector_store=vector_store, layer=args.layer,
            steer_conditions=steer_conditions, steer_pairs=args.steer_pairs,
            steer_n_steered=args.steer_group_size or None,
            activations=activations, activations_lang="ru", steering_lang="ru",
            resume_records=resume_records, stop=stop)

    results["meta"] = {"dry_run": dry, "n_activities": len(activities),
                       "languages": languages, "tokenization": tok_check,
                       "vectors_path": vectors_path, "layer": args.layer}
    save_json(results, os.path.join(out, "preferences.json"))

    elo_cols = ["rank", "activity_id", "category", "activity_en", "activity_ru", "elo",
                "elo_ci_lo", "elo_ci_hi", "choice_rate", "n_games", "wins_soft",
                "losses_soft", "lang"]
    for lang, res in results["per_language"].items():
        write_csv(os.path.join(out, f"elo_{lang}.csv"), res["elo_table"], elo_cols)
    if results.get("activation_correlation"):
        write_csv(os.path.join(out, "activation_correlation.csv"),
                  results["activation_correlation"]["emotions"],
                  ["emotion", "layer", "spearman_rho", "p_value", "ci_lo", "ci_hi",
                   "n", "top_positive", "top_negative"])
    steering_rows = []
    if results.get("steering"):
        for row in results["steering"]["conditions"]:
            c = row["delta_elo_contrast"]
            r = row["delta_rate_contrast"]
            steering_rows.append({
                "condition": row["condition"], "emotion": row["emotion"],
                "alpha": row["alpha"],
                "mean_delta_elo_all": row["mean_delta_elo_all"],
                "steered_mean_delta_elo": c["steered_mean_delta_elo"],
                "control_mean_delta_elo": c["control_mean_delta_elo"],
                "delta_elo_contrast": c["contrast"],
                "delta_elo_contrast_ci_lo": c["contrast_ci_lo"],
                "delta_elo_contrast_ci_hi": c["contrast_ci_hi"],
                "delta_rate_contrast": r["contrast"],
                "delta_rate_contrast_ci_lo": r["contrast_ci_lo"],
                "delta_rate_contrast_ci_hi": r["contrast_ci_hi"],
            })
        write_csv(os.path.join(out, "steering.csv"), steering_rows)

    # ---------- human-readable summary ----------
    lines = ["# Preferences: Elo of 64 activities (Qwen3-32B-FP8)", ""]
    if dry:
        lines += ["> DRY RUN: MockRunner, embedded fixtures -- numbers are not scientific.", ""]
    for lang, res in results["per_language"].items():
        order = res["order_effects"]
        lines += [f"## Language: {lang}", "",
                  f"Ordered pairs scored: {res['n_pairs']} "
                  f"(expected {len(activities) * (len(activities) - 1)}); "
                  f"position bias: {order['position_bias']:.3f} (0.5 = none); "
                  f"order consistency: {order['order_consistency']:.3f} "
                  f"over {order['order_consistency_n']} pairs; "
                  f"mean |order discrepancy|: {order['mean_order_discrepancy']:.3f}", ""]
        top = [{"rank": r["rank"], "activity": r["activity_en"],
                "category": r["category"], "elo": r["elo"],
                "95% CI": f"[{r['elo_ci_lo']:.1f}, {r['elo_ci_hi']:.1f}]"}
               for r in res["elo_table"][:10]]
        lines += [markdown_table(top, ["rank", "activity", "category", "elo", "95% CI"]), "",
                  "Category mean Elo:", ""]
        cat_rows = [{"category": c, "mean Elo": v["mean"],
                     "95% CI": f"[{v['ci_lo']:.1f}, {v['ci_hi']:.1f}]"}
                    for c, v in sorted(res["category_elo"].items(),
                                       key=lambda kv: -kv[1]["mean"])]
        lines += [markdown_table(cat_rows, ["category", "mean Elo", "95% CI"]), ""]
    if results.get("activation_correlation"):
        rows = results["activation_correlation"]["emotions"][:10]
        lines += ["## Activity-token activation vs Elo (Spearman, top |rho|)", ""]
        ac = [{"emotion": r["emotion"],
               "rho [95% CI]": f"{r['spearman_rho']:.3f} "
                               f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]",
               "p": r["p_value"]} for r in rows]
        lines += [markdown_table(ac, ["emotion", "rho [95% CI]", "p"]), ""]
    if steering_rows:
        lines += ["## Steering: Delta-Elo contrast (steered group - control group)", ""]
        sr = [{"condition": r["condition"],
               "ΔElo contrast [95% CI]": f"{r['delta_elo_contrast']:+.2f} "
                                          f"[{r['delta_elo_contrast_ci_lo']:+.2f}, "
                                          f"{r['delta_elo_contrast_ci_hi']:+.2f}]"}
              for r in steering_rows]
        lines += [markdown_table(sr, ["condition", "ΔElo contrast [95% CI]"]), ""]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    extra = {
        "dry_run": dry,
        "runner": runner_meta,
        "n_activities": len(activities),
        "languages": languages,
        "n_pairs_scored": {lang: res["n_pairs"]
                           for lang, res in results["per_language"].items()},
        "tokenization": tok_check,
        "vectors_path": vectors_path,
        "activations_extracted": activations is not None,
        "steering_conditions": ([{"name": c["name"],
                                  "steering": jsonable_steering(c["steering"])}
                                 for c in steer_conditions] if steer_conditions else None),
        "n_boot": args.n_boot,
        "outputs": ["preferences.json", "preference_records.jsonl",
                    "steering_records.jsonl", "summary.md", "run_meta.json"],
    }
    finish_run_meta(meta, out, extra=extra)
    interrupted = bool(stop.requested)
    if not dry and not interrupted:
        from src.utils.checkpoint import atomic_write_json
        from src.utils.common import now_iso
        atomic_write_json({
            "stage": "preferences", "status": "completed", "completed_at": now_iso(),
            "output_dir": out, "n_activities": len(activities),
            "languages": languages,
        }, os.path.join(out, "_stage_complete.json"))
    print(f"[09] done -> {out}")
    return 130 if interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())

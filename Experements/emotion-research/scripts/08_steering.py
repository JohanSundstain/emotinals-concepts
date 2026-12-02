"""Stage 6 driver: Activation Steering and emotional generation.

Experiments
-----------
A. Calibration: for several alphas, check that generation stays coherent
   (length, repetition, degenerate-output rate) to pick a safe strength range.
B. Emotional generation matrix (paper's "How does he feel?" experiment):
   steer with vector e at alpha and measure how much the continuation expresses
   emotion e vs other emotions (Russian stem lexicon from emotions.json).
C. Layer / position ablation: same as B for a few layers and for steering on
   prompt-only vs all positions.

All raw generations are saved to JSONL so that scoring can be redone without
re-running the model.

Usage:
  python3 scripts/08_steering.py --dry-run          # no model load
  python3 scripts/08_steering.py --pilot            # tiny budget
  python3 scripts/08_steering.py                    # full (see --help)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.utils.checkpoint import (StopFlag, install_stop_handlers,  # noqa: E402
                                  atomic_write_json, config_hash, stage_checkpoint_dir)
from src.utils.common import (environment_info, load_configs, model_path, now_iso,  # noqa: E402
                              results_root, resolve_path, save_json, set_seed)
from src.utils.resume import jload, jsave

OUT = os.path.join(ROOT, "results", "08_steering")
VECTORS = os.path.join(ROOT, "results", "03_debias", "vectors_debiased.npz")

# neutral scenario contexts (no emotion words), Russian
CONTEXTS = [
    "Человек открыл письмо из университета и читает первый абзац.",
    "Девушка стоит у двери квартиры, в руке телефон с пропущенным звонком от матери.",
    "Мужчина смотрит на экран, где отображается результат его трёхлетней работы.",
    "Она выходит на сцену, за кулисами ждут коллеги, зал затихает.",
    "Он просыпается в незнакомой комнате и не сразу понимает, где находится.",
]

MEASURED = ["afraid", "angry", "calm", "desperate", "happy", "loving", "sad",
            "nervous", "proud", "guilty", "surprised", "inspired"]

APPLIED = MEASURED


def load_lexicon(cfg):
    path = resolve_path(cfg["data"]["paths"]["emotions_meta"])
    meta = json.load(open(path, encoding="utf-8"))
    return {e["en"]: [s.lower() for s in e.get("ru", [])] for e in meta}


def emotion_scores(text, lexicon, emotions):
    """Fraction of words matching each emotion's Russian stems."""
    t = " " + text.lower() + " "
    n_words = max(len(t.split()), 1)
    out = {}
    for e in emotions:
        c = sum(t.count(stem) for stem in lexicon.get(e, []))
        out[e] = c / n_words * 1000.0
    return out


def build_prompts(contexts):
    return [f"{c} Как он или она себя чувствует? Опиши в двух-трёх предложениях.\n\nОтвет:"
            for c in contexts]


def coherence_metrics(texts, tokenizer):
    """Cheap degeneration diagnostics."""
    n_tokens = [len(tokenizer(t)["input_ids"]) for t in texts]
    degenerate = []
    for t in texts:
        words = t.lower().split()
        rep = 0.0
        if len(words) > 8:
            trigrams = [" ".join(words[i:i + 3]) for i in range(len(words) - 2)]
            rep = 1.0 - len(set(trigrams)) / max(len(trigrams), 1)
        degenerate.append(rep > 0.5 or len(words) < 5)
    return {
        "mean_new_tokens": float(np.mean(n_tokens)) if n_tokens else 0.0,
        "degenerate_rate": float(np.mean(degenerate)) if degenerate else 0.0,
        "degenerate_indices": [i for i, d in enumerate(degenerate) if d],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None)
    ap.add_argument("--vectors", default=None)
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--alphas", default="-0.1,-0.05,0,0.05,0.1")
    ap.add_argument("--layers", default="32")
    ap.add_argument("--emotions", default=None,
                    help="comma-separated emotion vectors (default: the paper set)")
    ap.add_argument("--position-modes", default="all,prompt_only",
                    help="comma-separated: all, prompt_only, generated_only")
    ap.add_argument("--n-generations", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-calibration", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--resume", dest="resume", action="store_true", default=True)
    ap.add_argument("--fresh", dest="resume", action="store_false",
                    help="ignore existing checkpoints and start from scratch")
    ap.add_argument("--max-conditions", type=int, default=0,
                    help="stop after N matrix conditions (for chunked/interruptible runs)")
    args = ap.parse_args(argv)
    global APPLIED, MEASURED
    if args.emotions:
        selected = [e.strip() for e in args.emotions.split(",") if e.strip()]
        missing = [e for e in selected if e not in MEASURED]
        if missing:
            print(f"[error] unsupported steering emotions: {missing}; "
                  f"supported: {MEASURED}", file=sys.stderr)
            return 2
        APPLIED = list(selected)
        MEASURED = list(selected)
    cfg = load_configs(args.config_dir)
    res_root = resolve_path(args.results_root) if args.results_root else results_root(cfg)
    args.out = resolve_path(args.out) if args.out else os.path.join(res_root, "08_steering")
    args.vectors = (resolve_path(args.vectors) if args.vectors
                    else os.path.join(res_root, "03_debias", "vectors_debiased.npz"))
    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)
    lexicon = load_lexicon(cfg)
    alphas = [float(x) for x in args.alphas.split(",")]
    layers = [int(x) for x in args.layers.split(",")]
    position_modes = [x.strip() for x in args.position_modes.split(",") if x.strip()]
    if args.pilot:
        args.n_generations = 2
        alphas = [-0.1, 0.0, 0.1]
    prompts = build_prompts(CONTEXTS)
    run_meta = {
        "experiment_id": "08_steering", "started_at": now_iso(),
        "contexts": CONTEXTS, "prompts": prompts, "alphas": alphas,
        "applied_emotions": APPLIED, "measured_emotions": MEASURED,
        "n_generations": args.n_generations, "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed,
        "layers": layers, "position_modes": position_modes,
        "vectors": args.vectors, "configs": cfg,
        "environment": environment_info(),
        "steering_note": ("alpha is a fraction of the residual-stream L2 norm at the "
                          "steered layer: h' = h + alpha*||h||*v/||v||."),
    }
    if args.dry_run:
        plan = {
            "n_conditions_calibration": len(alphas) * len(prompts),
            "n_conditions_matrix": (len(APPLIED) * len(alphas) * len(prompts)
                                    * args.n_generations * len(layers)),
            "n_conditions_ablation": (len(layers) * 2 * 2 * len(position_modes)
                                      * len(prompts) * args.n_generations),
            "position_modes": position_modes,
        }
        save_json({"dry_run": True, "plan": plan, "meta": run_meta},
                  os.path.join(args.out, "dry_run_plan.json"))
        print(json.dumps(plan, indent=2))
        return 0

    # A changed generation/steering configuration must not silently reuse the
    # per-condition checkpoints of a previous run.
    run_signature = {
        "vectors": os.path.abspath(args.vectors),
        "layers": layers, "alphas": alphas, "position_modes": position_modes,
        "n_generations": args.n_generations,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature, "top_p": args.top_p,
        "seed": args.seed, "contexts": CONTEXTS,
        "applied": APPLIED, "measured": MEASURED,
    }
    signature_hash = config_hash(run_signature)
    signature_path = os.path.join(args.out, "run_config.json")
    if args.resume and os.path.exists(signature_path):
        previous = jload(signature_path, {}) or {}
        if previous.get("config_hash") not in (None, signature_hash):
            print("[error] steering checkpoints were produced with a different "
                  "configuration; rerun with --fresh or restore the previous config.",
                  file=sys.stderr)
            return 3
    atomic_write_json({"config_hash": signature_hash, "signature": run_signature},
                      signature_path)
    if not os.path.exists(args.vectors):
        print(f"[error] emotion vectors not found: {args.vectors}\n"
              "Run `python main.py --experiment debiasing` first.", file=sys.stderr)
        return 2

    # ---------------- load model & vectors ----------------
    from src.evaluation.runner import GenerationRunner
    from src.model.loader import load_model

    z = np.load(args.vectors, allow_pickle=True)
    vectors = z["vectors"].astype(np.float32)
    names = [str(x) for x in z["emotion_names"]]
    name_idx = {n: i for i, n in enumerate(names)}
    missing = [e for e in APPLIED if e not in name_idx]
    if missing:
        print(f"[error] emotion vectors are missing: {missing}", file=sys.stderr)
        return 2
    model_cfg = dict(cfg["model"])
    if args.model_path:
        model_cfg["local_path"] = args.model_path
    lm = load_model(model_cfg)
    print("model loaded", flush=True)
    runner = GenerationRunner(lm.model, lm.tokenizer)
    signal_flag = install_stop_handlers()
    interrupted = False
    n_layers = lm.architecture["num_hidden_layers"]
    for l in layers:
        if not 0 <= l < n_layers:
            print(f"[error] layer {l} out of range 0..{n_layers - 1}", file=sys.stderr)
            return 2

    def vec(emotion, layer):
        return vectors[name_idx[emotion], layer, :]

    def gen(prompts_, steering, seed):
        return runner.generate(prompts_, max_new_tokens=args.max_new_tokens,
                               temperature=args.temperature, top_p=args.top_p,
                               seed=seed, steering=steering, batch_size=args.batch_size)

    raw_path = os.path.join(args.out, "generations.jsonl")
    resume = args.resume
    # per-condition checkpoints make the stage restartable at condition granularity
    ckpt_path = os.path.join(args.out, "matrix_checkpoint.json")
    ab_ckpt_path = os.path.join(args.out, "ablation_checkpoint.json")
    logit_path = os.path.join(args.out, "logit_checkpoint.json")
    if not args.resume:
        for p in (ckpt_path, ab_ckpt_path, logit_path, raw_path,
                  os.path.join(args.out, "calibration.json")):
            if os.path.exists(p):
                os.replace(p, p + ".bak")
    ckpt = (jload(ckpt_path, {}) or {}) if resume else {}
    ab_ckpt = (jload(ab_ckpt_path, {}) or {}) if resume else {}
    logit_ckpt = (jload(logit_path, {}) or {}) if resume else {}
    if ckpt:
        print(f"resume: {len(ckpt)} matrix conditions already done", flush=True)
    # De-duplicate raw generations by an explicit stable key.
    existing_keys: set[str] = set()
    if resume and os.path.exists(raw_path):
        with open(raw_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("key"):
                    existing_keys.add(str(rec["key"]))
    raw_f = open(raw_path, "a" if (resume and os.path.exists(raw_path)) else "w",
                 encoding="utf-8")

    def log_records(records, condition, rep=0):
        for i, r in enumerate(records):
            key = f"{condition}|rep{rep}|prompt{i}"
            if key in existing_keys:
                continue
            existing_keys.add(key)
            raw_f.write(json.dumps({**r, "condition": condition, "rep": rep,
                                    "prompt_index": i, "key": key},
                                   ensure_ascii=False) + "\n")
        raw_f.flush()

    # ---------------- A. calibration ----------------
    cal_path = os.path.join(args.out, "calibration.json")
    calibration = (jload(cal_path, []) or []) if resume else []
    if calibration:
        print(f"resume: calibration already done ({len(calibration)} alphas)", flush=True)
    if (not args.skip_calibration) and not calibration:
        t0 = time.time()
        for alpha in alphas:
            if signal_flag.check("calibration"):
                interrupted = True
                break
            # use a neutral "calm" vector for calibration of magnitude effects
            st = {"layer": layers[0], "vector": vec("calm", layers[0]), "alpha": alpha,
                  "position_mode": "all"}
            recs = gen(prompts, st, seed=args.seed)
            log_records(recs, f"calibration_alpha{alpha}")
            coh = coherence_metrics([r["text"] for r in recs], lm.tokenizer)
            coh["alpha"] = alpha
            calibration.append(coh)
            print(f"calibration alpha={alpha}: {coh}", flush=True)
        print("calibration in %.1fs" % (time.time() - t0), flush=True)
        save_json(calibration, os.path.join(args.out, "calibration.json"))

    # ---------------- B. emotion generation matrix ----------------
    matrix = {a: {e: [] for e in APPLIED} for a in alphas}  # alpha -> applied -> records
    generations = list(ckpt.values())
    n_run = 0
    halt = False
    for layer in layers:
        if halt or interrupted:
            break
        for alpha in alphas:
            if halt or interrupted:
                break
            for applied in APPLIED:
                key = f"{layer}|{alpha}|{applied}"
                if key in ckpt:
                    continue
                if signal_flag.check("steering matrix"):
                    interrupted = True
                    break
                if args.max_conditions and n_run >= args.max_conditions:
                    print(f"[chunk] stop after {n_run} conditions; re-run the same command to continue",
                          flush=True)
                    halt = True
                    break
                n_run += 1
                recs = []
                for rep in range(args.n_generations):
                    st = {"layer": layer, "vector": vec(applied, layer), "alpha": alpha,
                          "position_mode": "all"}
                    got = gen(prompts, st, seed=args.seed + rep * 1000)
                    log_records(got, f"matrix_layer{layer}_alpha{alpha}_vec{applied}", rep=rep)
                    recs.extend(got)
                scored = []
                for r in recs:
                    sc = emotion_scores(r["text"], lexicon, MEASURED)
                    scored.append({"text": r["text"], "scores": sc,
                                   "target_score": sc.get(applied)})
                matrix[alpha][applied] = scored
                # quick summary
                m = {
                    "layer": layer, "alpha": alpha, "applied": applied,
                    "mean_target_score": float(np.mean([s["target_score"] or 0 for s in scored])),
                    "mean_scores": {e: float(np.mean([s["scores"][e] for s in scored]))
                                    for e in MEASURED},
                    "n": len(scored),
                }
                generations.append(m)
                ckpt[key] = m
                jsave(ckpt, ckpt_path)
                print("matrix layer=%d alpha=%+.2f vec=%-9s target_score=%.3f" %
                      (layer, alpha, applied, m["mean_target_score"]), flush=True)

    matrix_summary = {
        "by_layer": generations,
        "measured": MEASURED, "applied": APPLIED, "alphas": alphas, "layers": layers,
        "note": ("Scores are Russian-stem counts per 1000 words in the generated continuation; "
                 "target_score is the score of the applied emotion."),
    }
    save_json(matrix_summary, os.path.join(args.out, "matrix_summary.json"))

    # ---------------- C. layer / position ablation ----------------
    ablation = list(ab_ckpt.values())
    if not args.skip_ablation and not interrupted:
        for layer in layers:
            if interrupted:
                break
            for applied in APPLIED[:2]:
                for alpha in (-0.1, 0.1):
                    for position_mode in position_modes:
                        akey = f"{layer}|{applied}|{alpha}|{position_mode}"
                        if akey in ab_ckpt:
                            continue
                        if signal_flag.check("steering ablation"):
                            interrupted = True
                            break
                        st = {"layer": layer, "vector": vec(applied, layer),
                              "alpha": alpha, "position_mode": position_mode}
                        recs = gen(prompts, st, seed=args.seed)
                        log_records(recs,
                                    f"ablation_layer{layer}_{applied}_{alpha}_{position_mode}")
                        sc = [emotion_scores(r["text"], lexicon, MEASURED) for r in recs]
                        row = {
                            "layer": layer, "applied": applied, "alpha": alpha,
                            "position_mode": position_mode,
                            "mean_scores": {e: float(np.mean([s[e] for s in sc]))
                                            for e in MEASURED},
                        }
                        ablation.append(row)
                        ab_ckpt[akey] = row
                        jsave(ab_ckpt, ab_ckpt_path)
        save_json(ablation, os.path.join(args.out, "layer_ablation.json"))

    raw_f.close()
    run_meta["finished_at"] = now_iso()
    run_meta["status"] = "interrupted" if interrupted else "running"
    save_json(run_meta, os.path.join(args.out, "run_meta.json"))
    if interrupted:
        save_json(matrix_summary, os.path.join(args.out, "matrix_summary.json"))
        print("[08] interrupted safely; rerun the same command to continue", flush=True)
        return 130

    # ---------------- figure: target-emotion score matrix ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ---------------- D. next-token probability of emotion words ----------------
    # The generation experiment above measures what the model *writes*; this
    # measures the immediate effect on the probability of naming each emotion,
    # which is a cleaner (logit-based) causal read-out.
    EMOTION_WORDS = {
        "afraid": "страх", "angry": "злость", "calm": "спокойствие",
        "desperate": "отчаяние", "happy": "радость", "loving": "любовь",
        "sad": "грусть", "nervous": "нервозность", "proud": "гордость",
        "guilty": "вину", "surprised": "удивление", "inspired": "вдохновение",
    }
    probs = dict(logit_ckpt)
    probe_prompt = "Она долго молчала, а потом сказала, что сейчас чувствует"
    word_list = [EMOTION_WORDS[e] for e in MEASURED]
    for layer in layers:
        if interrupted:
            break
        for alpha in alphas:
            for applied in APPLIED:
                lkey = f"{layer}|{alpha}|{applied}"
                if lkey in logit_ckpt:
                    continue
                if signal_flag.check("logit steering"):
                    interrupted = True
                    break
                st = {"layer": layer, "vector": vec(applied, layer), "alpha": alpha,
                      "position_mode": "all"}
                P = runner.token_probabilities([probe_prompt], word_list,
                                               batch_size=1, steering=st)[0]
                probs[lkey] = {e: float(p) for e, p in zip(MEASURED, P)}
                logit_ckpt[lkey] = probs[lkey]
                jsave(logit_ckpt, logit_path)
    save_json({"probe_prompt": probe_prompt, "emotion_words": EMOTION_WORDS,
               "note": ("P(first token of the Russian emotion word | probe prompt) after "
                        "steering with emotion vector e at alpha. Full-vocabulary softmax; "
                        "values are small but comparable across conditions."),
               "probabilities": probs}, os.path.join(args.out, "logit_emotion_words.json"))
    if interrupted:
        print("[08] interrupted safely; rerun the same command to continue", flush=True)
        return 130

    layer0 = layers[0]
    M = np.zeros((len(APPLIED), len(MEASURED)))
    for i, applied in enumerate(APPLIED):
        rows = [g for g in generations if g["layer"] == layer0 and g["applied"] == applied
                and g["alpha"] == 0.1]
        if rows:
            for j, meas in enumerate(MEASURED):
                M[i, j] = rows[0]["mean_scores"][meas]
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(M, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(len(MEASURED)))
    ax.set_xticklabels(MEASURED, rotation=45, ha="right")
    ax.set_yticks(range(len(APPLIED)))
    ax.set_yticklabels(APPLIED)
    ax.set(xlabel="measured emotion word score", ylabel="applied steering vector",
           title=f"Emotional content after steering (layer {layer0}, alpha=+0.1)")
    fig.colorbar(im, ax=ax, label="stem hits per 1000 words")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "steering_matrix.png"), dpi=140)
    plt.close(fig)
    run_meta["finished_at"] = now_iso()
    run_meta["status"] = "completed"
    save_json(run_meta, os.path.join(args.out, "run_meta.json"))
    atomic_write_json({
        "stage": "steering", "status": "completed", "completed_at": now_iso(),
        "output_dir": args.out, "layers": layers, "alphas": alphas,
        "position_modes": position_modes, "generations": len(generations),
    }, os.path.join(args.out, "_stage_complete.json"))
    print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

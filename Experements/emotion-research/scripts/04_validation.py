"""Stage 4 driver: validate emotion vectors on independent corpora.

Inputs:
  results/03_debias/vectors_debiased.npz      (primary; raw also loaded)
  results/04_corpora_activations/{validation_generated,goemotions_ru,goemotions_en,neutral}.npz
  data/validation/validation_generated.jsonl  (ids/texts; or npz ids)
Outputs -> results/04_validation/
  metrics_{corpus}.json  top_texts_{corpus}_layer{L}.json  figures/*.png  summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.evaluation.validation import (GOEMOTIONS_MAP, GOEMOTIONS_SKIPPED,
                                       auc_per_emotion, labelled_metrics,
                                       neutral_stats, projections, top_texts,
                                       wilson_ci, zscore_projections)
from src.utils.checkpoint import atomic_write_json, stage_checkpoint_dir
from src.utils.common import environment_info, load_configs, now_iso, results_root, resolve_path, save_json

CORPUS_ACT = os.environ.get("CORPUS_ACT",
                            os.path.join(ROOT, "results", "04_corpora_activations"))


def load_vec(path):
    z = np.load(path, allow_pickle=True)
    layers = (np.asarray(z["layer_indices"], dtype=np.int32)
              if "layer_indices" in z.files else None)
    return z["vectors"].astype(np.float32), [str(x) for x in z["emotion_names"]], layers


CORPUS_JSONL = {
    "validation_generated": os.environ.get(
        "VALIDATION_GENERATED",
        os.path.join(ROOT, "data", "validation", "validation_generated.jsonl")),
    "goemotions_ru": os.path.join(ROOT, "data", "validation", "goemotions_ru.jsonl"),
    "goemotions_en": os.path.join(ROOT, "data", "validation", "goemotions_en.jsonl"),
    "neutral": os.path.join(ROOT, "data", "neutral", "neutral.jsonl"),
}


def load_corpus_texts(name, n_expected=None):
    """Texts aligned with the npz row order (the npz stores ids only)."""
    path = CORPUS_JSONL.get(name)
    if not path or not os.path.exists(path):
        return None
    texts = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        texts.append(json.loads(line).get("text", ""))
    if n_expected is not None and len(texts) != n_expected:
        return None
    return texts


def corpus_labels(z):
    """Read per-text labels from the npz (goemotions: '|'-separated)."""
    if "labels" in z.files:
        return [str(x) for x in z["labels"]]
    return [str(x) for x in z["emotions"]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vectors", default=None,
                    help="emotion vectors (default: results/03_debias/vectors_debiased.npz)")
    ap.add_argument("--raw-vectors", default=None,
                    help="raw vectors for comparison (default: results/02_vectors/emotion_vectors.npz)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--corpus-activations", default=None)
    ap.add_argument("--pool-key", default="pooled_0", choices=["pooled_0", "pooled_50"])
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_configs(args.config_dir)
    res_root = resolve_path(args.results_root) if args.results_root else results_root(cfg)
    act_dir = (resolve_path(args.corpus_activations) if args.corpus_activations
               else os.path.join(res_root, "04_corpora_activations"))
    args.vectors = resolve_path(args.vectors) if args.vectors else os.path.join(
        res_root, "03_debias", "vectors_debiased.npz")
    args.raw_vectors = (resolve_path(args.raw_vectors) if args.raw_vectors
                        else os.path.join(res_root, "02_vectors", "emotion_vectors.npz"))
    args.out = resolve_path(args.out) if args.out else os.path.join(res_root, "04_validation")
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)
    if not os.path.exists(args.vectors):
        print(f"[error] emotion vectors not found: {args.vectors}\n"
              "Run `python main.py --experiment debiasing` (or pass --vectors).",
              file=sys.stderr)
        return 2
    if not os.path.isdir(act_dir):
        print(f"[error] corpus activations not found: {act_dir}\n"
              "Run `python main.py --experiment corpora` first.", file=sys.stderr)
        return 2
    if os.path.exists(os.path.join(args.out, "summary.json")) and not args.force:
        print(f"[skip] {args.out}/summary.json already exists (use --force to redo)", flush=True)
        return 0

    available_corpora = [name for name in
                         ("validation_generated", "goemotions_ru", "goemotions_en")
                         if os.path.exists(os.path.join(act_dir, f"{name}.npz"))]
    if not available_corpora:
        print(f"[error] no validation corpus activations found in {act_dir}\n"
              "Expected validation_generated.npz and/or goemotions_{ru,en}.npz. "
              "Prepare the corpora and run `python main.py --experiment corpora`.",
              file=sys.stderr)
        return 2
    print("[04] corpora:", available_corpora, flush=True)

    vectors, names, layers_idx = load_vec(args.vectors)
    if layers_idx is not None and len(layers_idx) != vectors.shape[1]:
        print(f"[warn] layer_indices length {len(layers_idx)} != n_layers "
              f"{vectors.shape[1]}", flush=True)
        layers_idx = None
    E, L, D = vectors.shape
    layer_map = (np.asarray(layers_idx, dtype=np.int64)
                 if layers_idx is not None and len(layers_idx) == L else None)

    def select_layers(arr: np.ndarray) -> np.ndarray:
        """Align a full-depth activation array with a selected-layer vector set."""
        if layer_map is None or arr.shape[1] == L:
            return arr
        if int(layer_map.max()) >= arr.shape[1]:
            raise SystemExit(f"layer_indices {layer_map.tolist()} exceed corpus depth "
                             f"{arr.shape[1]}")
        return arr[:, layer_map, :]

    # Prefer the raw vectors stored next to the debiased ones: they share the
    # same layer selection.  Fall back to the Stage-2 artefact.
    vectors_raw = None
    with np.load(args.vectors, allow_pickle=True) as zz:
        if "vectors_raw" in zz.files:
            vectors_raw = zz["vectors_raw"].astype(np.float32)
    if vectors_raw is None and os.path.exists(args.raw_vectors):
        vectors_raw, names_raw, _ = load_vec(args.raw_vectors)
        if names_raw != names:
            print("[warn] raw and debiased vectors use different emotion orders; "
                  "raw comparison skipped", flush=True)
            vectors_raw = None
    if vectors_raw is None:
        print(f"[warn] raw vectors not available ({args.raw_vectors}); "
              "using the primary vectors for the raw comparison", flush=True)
        vectors_raw = vectors
    else:
        vectors_raw = select_layers(vectors_raw)

    print("vectors", vectors.shape, flush=True)

    # neutral statistics for z-scoring
    neutral_path = os.path.join(act_dir, "neutral.npz")
    stats = None
    if os.path.exists(neutral_path):
        nz = np.load(neutral_path, allow_pickle=True)
        if args.pool_key in nz.files:
            neut = select_layers(nz[args.pool_key]).astype(np.float32)
            stats = neutral_stats(neut, vectors)
            print("neutral texts:", neut.shape[0], flush=True)

    summary = {"experiment_id": "04_validation", "created_at": now_iso(),
               "vectors": args.vectors, "raw_vectors": args.raw_vectors,
               "pool_key": args.pool_key, "layers": (layers_idx.tolist()
                                                     if layers_idx is not None else None),
               "corpora": {}, "environment": environment_info()}

    # ---------------- generated validation corpus (all 171 emotions) ----------
    gen_path = os.path.join(act_dir, "validation_generated.npz")
    if os.path.exists(gen_path):
        z = np.load(gen_path, allow_pickle=True)
        corpus_act = select_layers(z[args.pool_key]).astype(np.float32)
        P = projections(corpus_act, vectors)
        Praw = projections(corpus_act, vectors_raw)
        labels = [[e] if e else [] for e in [str(x) for x in z["emotions"]]]
        by_layer = []
        for l in range(L):
            m = labelled_metrics(P, labels, names, l)
            by_layer.append({k: v for k, v in m.items() if k != "per_example"})
        accs = [b.get("top1_accuracy", 0.0) for b in by_layer]
        best_layer = int(np.argmax(accs))
        aucs = auc_per_emotion(P, labels, names, best_layer)
        auc_raw = auc_per_emotion(Praw, labels, names, best_layer)
        # specificity of each emotion at its labelled texts
        spec = {}
        for e, name in enumerate(names):
            idx = [i for i, lab in enumerate(labels) if name in lab]
            if not idx:
                continue
            own = P[idx, e, best_layer]
            others = np.delete(P[:, :, best_layer], e, axis=1)[idx].mean(axis=1)
            diff = own - others
            spec[name] = {"n": len(idx), "own_mean": float(own.mean()),
                          "others_mean": float(others.mean()),
                          "diff_mean": float(diff.mean()),
                          "diff_std": float(diff.std()),
                          "cohens_d": float(diff.mean() / max(diff.std(), 1e-12))}
        save_json({"by_layer": by_layer, "best_layer": best_layer,
                   "auc_at_best_layer": aucs, "auc_raw_at_best_layer": auc_raw,
                   "specificity_at_best_layer": spec,
                   "note": ("validation_generated texts were produced by the same model from "
                            "held-out topics/prompts (independent from the story dataset, but "
                            "model-generated).")},
                  os.path.join(args.out, "metrics_validation_generated.json"))
        for l in (best_layer, 32, 48, 63):
            if 0 <= l < L:
                _texts = load_corpus_texts("validation_generated", P.shape[0]) or [""] * P.shape[0]
                tt = top_texts(P, _texts, z["ids"], names, l, args.top_k)
                save_json(tt, os.path.join(args.out, f"top_texts_generated_layer{l}.json"))
        summary["corpora"]["validation_generated"] = {
            "n": int(P.shape[0]), "best_layer": best_layer,
            "best_top1": float(accs[best_layer]),
            "top1_by_layer": accs,
            "mean_auc_best": float(np.mean(list(aucs.values()))) if aucs else None,
            "mean_auc_raw_best": float(np.mean(list(auc_raw.values()))) if auc_raw else None,
            "chance_top1": 1.0 / E,
        }
        print("generated: best layer", best_layer, "top1", accs[best_layer], flush=True)

    # ---------------- GoEmotions (human, subset of 23 emotions) --------------
    for corpus in ("goemotions_ru", "goemotions_en"):
        path = os.path.join(act_dir, f"{corpus}.npz")
        if not os.path.exists(path):
            print(f"[skip] {corpus}", flush=True)
            continue
        z = np.load(path, allow_pickle=True)
        P = projections(select_layers(z[args.pool_key]).astype(np.float32), vectors)
        raw_labels = corpus_labels(z)
        mapped = []
        for lab in raw_labels:
            items = [GOEMOTIONS_MAP[x] for x in lab.split("|") if x in GOEMOTIONS_MAP]
            mapped.append(items)
        n_lab = sum(1 for m in mapped if m)
        print(f"{corpus}: {P.shape[0]} texts, {n_lab} with mapped labels", flush=True)
        cand = [e for e in names if any(e in m for m in mapped)]
        by_layer = []
        for l in range(L):
            m = labelled_metrics(P, mapped, names, l)
            if m:
                # also rank restricted to candidate set
                name_to_idx = {n: i for i, n in enumerate(names)}
                ranks_c = []
                for i, lab in enumerate(mapped):
                    if not lab:
                        continue
                    for t in lab:
                        proj = np.asarray([P[i, name_to_idx[c], l] for c in cand])
                        rank = 1 + int((proj > P[i, name_to_idx[t], l]).sum())
                        ranks_c.append(rank)
                m["top1_accuracy_candidate_set"] = float(np.mean([r == 1 for r in ranks_c])) if ranks_c else None
                m["chance_top1_candidate_set"] = 1.0 / max(len(cand), 1)
            by_layer.append({k: v for k, v in m.items() if k != "per_example"})
        accs = [b.get("top1_accuracy", 0.0) for b in by_layer]
        best = int(np.argmax(accs))
        aucs = auc_per_emotion(P, mapped, names, best)
        save_json({"by_layer": by_layer, "best_layer": best, "auc_at_best_layer": aucs,
                   "candidates": cand, "mapping": GOEMOTIONS_MAP,
                   "skipped_labels": GOEMOTIONS_SKIPPED,
                   "note": ("Human-written texts (GoEmotions). Multi-label; only labels with a "
                            "confident counterpart among the 171 emotions are used.")},
                  os.path.join(args.out, f"metrics_{corpus}.json"))
        summary["corpora"][corpus] = {
            "n": int(P.shape[0]), "n_labeled": n_lab, "best_layer": best,
            "best_top1_all171": float(accs[best]),
            "best_top1_candidates": by_layer[best].get("top1_accuracy_candidate_set"),
            "n_candidates": len(cand),
            "mean_auc_best": float(np.mean(list(aucs.values()))) if aucs else None,
        }
        # top texts for all emotions on this unlabeled-ish corpus at best layer
        _texts = load_corpus_texts(corpus, P.shape[0]) or [""] * P.shape[0]
        tt = top_texts(P, _texts, z["ids"], names, best, args.top_k)
        save_json(tt, os.path.join(args.out, f"top_texts_{corpus}_layer{best}.json"))

    save_json(summary, os.path.join(args.out, "summary.json"))

    # ---------------- figures ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for corpus, info in summary["corpora"].items():
        arr = info.get("top1_by_layer")
        if arr:
            ax.plot(range(len(arr)), arr, label=f"{corpus} (all 171)")
    ax.set(xlabel="layer (residual after block)", ylabel="top-1 accuracy",
           title="Validation: target-emotion top-1 accuracy across layers")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "figures", "top1_by_layer.png"), dpi=140)
    plt.close(fig)
    atomic_write_json({
        "stage": "validation", "status": "completed", "completed_at": now_iso(),
        "output_dir": args.out, "corpora": sorted(summary["corpora"]),
        "n_vectors": int(E), "layers": summary.get("layers"),
    }, os.path.join(args.out, "_stage_complete.json"))
    print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

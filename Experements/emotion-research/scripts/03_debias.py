"""Stage 3 — remove neutral PCA components from the Emotion Vectors.

Method (paper, Appendix): compute PCA of residual-stream activations on an
emotionally neutral corpus, keep the minimal number of components that explain
``variance_threshold`` (default 50%) of the variance, and project every emotion
vector onto the orthogonal complement of that subspace.

    v_clean = v - P_k v,   P_k = sum_i u_i u_i^T

The neutral activations come from Stage 1b (``01b_extract_corpora.py``).  PCA is
computed independently per layer.  Each layer is checkpointed
(``partial/layer_XXX.npz``), so an interrupted run resumes at the first
unfinished layer; the merged artifact is written only when every selected layer
is done.

Usage:
    python3 scripts/03_debias.py
    python3 scripts/03_debias.py --variance-threshold 0.5 --pool-key pooled_0
    python3 scripts/03_debias.py --layers 24,32,40,48   # diagnostics only
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.utils.checkpoint import (CheckpointConfigMismatch, CheckpointManager,  # noqa: E402
                                  StopFlag, atomic_save_npz, atomic_write_json,
                                  stage_checkpoint_dir)
from src.utils.common import (environment_info, load_configs, now_iso,  # noqa: E402
                              results_root, resolve_path)
from src.vectors.debiasing import debias_layer, similarity_matrix  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vectors", default=None)
    ap.add_argument("--neutral-activations", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--variance-threshold", type=float, default=0.5)
    ap.add_argument("--pool-key", default="pooled_0", choices=["pooled_0", "pooled_50"])
    ap.add_argument("--layers", default="all",
                    help="'all' or comma-separated layers (partial analysis)")
    ap.add_argument("--resume", dest="resume", action="store_true", default=True)
    ap.add_argument("--fresh", dest="resume", action="store_false")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def _parse_layers(spec: str, n_layers: int) -> list[int]:
    if str(spec).strip().lower() in ("all", "*", ""):
        return list(range(n_layers))
    layers = sorted({int(x) for x in str(spec).split(",") if x.strip()})
    if min(layers) < 0 or max(layers) >= n_layers:
        raise ValueError(f"layers out of range 0..{n_layers - 1}: {layers}")
    return layers


def _layer_path(partial_dir: str, layer: int) -> str:
    return os.path.join(partial_dir, f"layer_{layer:03d}.npz")


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_configs(args.config_dir)
    res_root = resolve_path(args.results_root) if args.results_root else results_root(cfg)
    vec_path = resolve_path(args.vectors) if args.vectors \
        else os.path.join(res_root, "02_vectors", "emotion_vectors.npz")
    neutral_path = resolve_path(args.neutral_activations) if args.neutral_activations \
        else os.path.join(res_root, "04_corpora_activations", "neutral.npz")
    out_dir = resolve_path(args.out) if args.out else os.path.join(res_root, "03_debias")
    partial_dir = os.path.join(out_dir, "partial")
    os.makedirs(partial_dir, exist_ok=True)

    if not os.path.exists(vec_path):
        print(f"[error] emotion vectors not found: {vec_path}\n"
              "Run `python main.py --experiment vectors` first.", file=sys.stderr)
        return 2
    if not os.path.exists(neutral_path):
        print(f"[error] neutral-corpus activations not found: {neutral_path}\n"
              "Run `python main.py --experiment corpora` (Stage 1b) first.",
              file=sys.stderr)
        return 2

    z = np.load(vec_path, allow_pickle=True)
    vectors = np.asarray(z["vectors"], dtype=np.float64)
    names = [str(x) for x in z["emotion_names"]]
    counts = z["counts"] if "counts" in z.files else None
    layer_indices = (np.asarray(z["layer_indices"], dtype=np.int32)
                     if "layer_indices" in z.files
                     else np.arange(vectors.shape[1], dtype=np.int32))
    E, L, D = vectors.shape
    selected = _parse_layers(args.layers, L)
    if args.dry_run:
        print({"vectors": vec_path, "shape": vectors.shape,
               "neutral": neutral_path, "layers": selected, "out": out_dir})
        return 0

    nz = np.load(neutral_path, allow_pickle=True)
    if args.pool_key not in nz.files:
        print(f"[error] {neutral_path} has no {args.pool_key!r} "
              f"(keys: {nz.files})", file=sys.stderr)
        return 2
    neutral_count = int(nz[args.pool_key].shape[0])
    # Prefer the plain .npy saved by Stage 1b: it can be memory-mapped, so only
    # one layer's [N, D] slice is materialised at a time.
    npy_path = neutral_path[:-4] + args.pool_key.replace("pooled", "") + ".npy"
    if os.path.exists(npy_path):
        neutral_all = np.load(npy_path, mmap_mode="r")
        neutral_source = npy_path
    else:
        neutral_all = np.asarray(nz[args.pool_key])
        neutral_source = neutral_path

    def input_sig():
        return {
            "vectors": {"path": os.path.abspath(vec_path),
                        "size": os.path.getsize(vec_path),
                        "mtime_ns": os.stat(vec_path).st_mtime_ns},
            "neutral": {"path": os.path.abspath(neutral_path),
                        "size": os.path.getsize(neutral_path),
                        "mtime_ns": os.stat(neutral_path).st_mtime_ns},
        }

    compat = {
        "inputs": input_sig(),
        "variance_threshold": float(args.variance_threshold),
        "pool_key": args.pool_key,
        "layers": selected,
        "emotion_names": names,
    }
    manager = CheckpointManager(
        "debiasing", "debiasing", stage_checkpoint_dir(res_root, "debiasing"),
        config=cfg, compat_config=compat,
        compute={"variance_threshold": args.variance_threshold,
                 "pool_key": args.pool_key, "layers": selected},
    )
    if args.force or not args.resume:
        manager.reset(archive=True)
        # Archive per-layer partial results too (never delete them).
        archive = os.path.join(out_dir, "archive")
        if os.path.isdir(partial_dir) and os.listdir(partial_dir):
            os.makedirs(archive, exist_ok=True)
            stamp = __import__("time").strftime("%Y%m%dT%H%M%S")
            os.replace(partial_dir, os.path.join(archive, f"partial_{stamp}"))
            os.makedirs(partial_dir, exist_ok=True)
    try:
        state = manager.load(require_config_match=not args.force)
    except CheckpointConfigMismatch as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 3
    if state and state.get("status") == "completed" and args.resume \
            and os.path.exists(os.path.join(out_dir, "vectors_debiased.npz")):
        print(f"[skip] debiasing already completed in {out_dir} (use --fresh to redo)")
        return 0
    if state is None and args.resume and not args.force \
            and os.path.exists(os.path.join(out_dir, "vectors_debiased.npz")):
        out_mtime = os.path.getmtime(os.path.join(out_dir, "vectors_debiased.npz"))
        if all(os.path.getmtime(p) <= out_mtime for p in (vec_path, neutral_path)):
            print(f"[skip] {out_dir}/vectors_debiased.npz is newer than its inputs "
                  f"(legacy run without a manifest; use --fresh to redo)")
            return 0
    done_layers = {int(x) for x in (manager.extra().get("done_layers", []) or [])}

    # Neutral activations for one layer at a time (N is ~2000; this is ~40 MB
    # per layer and avoids holding all layers at once in the accumulation).
    neutral_all = np.asarray(nz[args.pool_key])
    if neutral_all.shape[1] != L:
        print(f"[error] layer mismatch: neutral {neutral_all.shape} vs vectors "
              f"{vectors.shape}", file=sys.stderr)
        return 2

    deb = np.zeros((E, len(selected), D), dtype=np.float32)
    pca_info = {}
    comparison = []
    status = "completed"

    with StopFlag() as stop:
        for out_l, layer in enumerate(selected):
            path = _layer_path(partial_dir, layer)
            if layer in done_layers and os.path.exists(path):
                with np.load(path, allow_pickle=True) as zz:
                    deb[:, out_l, :] = zz["vectors"]
                    pca_info[str(layer)] = dict(zz["info"].item())
                continue
            if stop.check(f"debiasing layer {layer}"):
                status = "interrupted"
                break
            res = debias_layer(vectors[:, layer, :],
                               neutral_all[:, layer, :].astype(np.float64),
                               variance_threshold=args.variance_threshold)
            deb[:, out_l, :] = res["vectors"].astype(np.float32)
            S_raw = similarity_matrix(vectors[:, layer, :])
            S_deb = similarity_matrix(deb[:, out_l, :])
            iu = np.triu_indices(E, k=1)
            info = {
                "n_components": int(res["n_components"]),
                "total_explained": float(res["total_explained"]),
                "explained_variance_ratio": res["explained_variance_ratio"].tolist(),
                "cumulative_variance": res["cumulative_variance"].tolist(),
                "norm_before_mean": float(res["norm_before_mean"]),
                "norm_after_mean": float(res["norm_after_mean"]),
                "norm_retained_mean": float(res["norm_retained_mean"]),
                "cosine_raw_debiased_mean": float(res["cosine_raw_debiased_mean"]),
                "similarity_matrix_corr_raw_vs_debiased":
                    float(np.corrcoef(S_raw[iu], S_deb[iu])[0, 1]),
            }
            atomic_save_npz(path, {
                "vectors": res["vectors"].astype(np.float32),
                "components": res["components"].astype(np.float32),
                "info": np.asarray(info, dtype=object),
                "layer": np.asarray([layer], dtype=np.int32),
            }, compressed=True, backup=True)
            pca_info[str(layer)] = info
            comparison.append({"layer": layer,
                               "similarity_matrix_corr_raw_vs_debiased":
                                   info["similarity_matrix_corr_raw_vs_debiased"]})
            done_layers.add(layer)
            manager.mark_processed([f"layer_{layer}"])
            manager.add_extra(done_layers=sorted(done_layers))
            manager.save(extra={"done_layers": sorted(done_layers),
                                "current_layer": layer})
            if layer % 8 == 0 or layer == selected[-1]:
                print(f"layer {layer}: k={info['n_components']} "
                      f"explained={info['total_explained']:.3f} "
                      f"norm retained={info['norm_retained_mean']:.3f}", flush=True)

    if status != "completed":
        manager.interrupt(f"interrupted after {len(done_layers)} layers")
        print(f"[stage3] interrupted; {len(done_layers)}/{len(selected)} layers saved. "
              "Rerun with --resume.", file=sys.stderr)
        return 130

    missing = [l for l in selected if l not in done_layers]
    if missing:
        manager.fail(f"layers missing during merge: {missing}")
        print(f"[error] missing layers during merge: {missing}", file=sys.stderr)
        return 4
    # Merge the per-layer checkpoints (reload from disk for crash consistency).
    for out_l, layer in enumerate(selected):
        with np.load(_layer_path(partial_dir, layer), allow_pickle=True) as zz:
            deb[:, out_l, :] = zz["vectors"]

    arrays = {
        "vectors": deb.astype(np.float32),
        "vectors_raw": vectors[:, selected, :].astype(np.float32),
        "emotion_names": np.asarray(names, dtype=object),
        "layer_indices": np.asarray([layer_indices[l] for l in selected], dtype=np.int32),
    }
    if counts is not None:
        arrays["counts"] = counts
    atomic_save_npz(os.path.join(out_dir, "vectors_debiased.npz"), arrays,
                    compressed=True, backup=True)
    ncomp = [pca_info[str(l)]["n_components"] for l in selected]
    atomic_write_json({
        "method": ("Per-layer PCA on pooled residual-stream activations of emotionally "
                   "neutral texts; keep the minimal number of components explaining >= "
                   f"{args.variance_threshold:.0%} of variance; project emotion vectors "
                   "onto the orthogonal complement."),
        "variance_threshold": args.variance_threshold,
        "pool_key": args.pool_key,
        "layers": selected,
        "n_components_per_layer": {str(l): pca_info[str(l)]["n_components"]
                                   for l in selected},
        "n_components_min": int(min(ncomp)),
        "n_components_max": int(max(ncomp)),
        "per_layer": pca_info,
        "neutral_corpus": neutral_path,
        "n_neutral_texts": neutral_count,
        "formula": "v_clean = (I - U_k U_k^T) v",
    }, os.path.join(out_dir, "pca_info.json"))
    atomic_write_json({
        "by_layer": [
            {"layer": l,
             "similarity_matrix_corr_raw_vs_debiased":
                 pca_info[str(l)].get("similarity_matrix_corr_raw_vs_debiased")}
            for l in selected
        ],
        "mean_similarity_matrix_corr": float(np.mean([
            pca_info[str(l)]["similarity_matrix_corr_raw_vs_debiased"]
            for l in selected
        ])) if selected else None,
    }, os.path.join(out_dir, "comparison.json"))
    atomic_write_json({
        "experiment_id": "03_debias", "created_at": now_iso(), "configs": cfg,
        "environment": environment_info(), "checkpoint": manager.describe(),
    }, os.path.join(out_dir, "meta.json"))
    atomic_write_json({
        "stage": "debiasing", "status": "completed", "completed_at": now_iso(),
        "output_dir": out_dir, "layers": selected,
        "n_components_per_layer": {str(l): pca_info[str(l)]["n_components"]
                                   for l in selected},
    }, os.path.join(out_dir, "_stage_complete.json"))
    manager.complete(extra={"done_layers": sorted(done_layers)})
    print("wrote", out_dir, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

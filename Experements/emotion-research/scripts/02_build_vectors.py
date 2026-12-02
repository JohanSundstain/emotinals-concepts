"""Stage 2 — build Emotion Vectors for every emotion and layer.

    mu_{e,l} = (1/N_e) sum_{i in e} h_{i,l}
    mu_l     = (1/|E|) sum_e mu_{e,l}
    v_{e,l}  = mu_{e,l} - mu_l

Inputs are the per-emotion sums written by Stage 1; the full dataset is never
loaded.  The command verifies that Stage 1 covered every expected emotion and
refuses to build partially-computed vectors unless ``--allow-partial`` is
given.  Output files are written atomically, and the stage manifest allows a
rerun to skip completed work.

Usage:
    python3 scripts/02_build_vectors.py
    python3 scripts/02_build_vectors.py --resume
    python3 scripts/02_build_vectors.py --activations results/01_pilot/partial \\
        --out results/02_pilot --allow-partial
"""
from __future__ import annotations

import argparse
import glob
import json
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
from src.vectors.construction import (IncompleteActivations, build_vectors,  # noqa: E402
                                      compare_start_positions, layer_statistics,
                                      load_partial_sums)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--activations", default=None,
                    help="Stage-1 output directory (default: results/01_activations)")
    ap.add_argument("--out", default=None, help="output directory (default: results/02_vectors)")
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--emotions", default=None,
                    help="optional comma-separated subset to build (diagnostics only)")
    ap.add_argument("--allow-partial", action="store_true",
                    help="do not fail when some emotions are missing (NOT for the real run)")
    ap.add_argument("--resume", dest="resume", action="store_true", default=True)
    ap.add_argument("--fresh", dest="resume", action="store_false")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)


def _input_signature(files) -> list[dict]:
    out = []
    for path in sorted(files):
        st = os.stat(path)
        out.append({"file": os.path.abspath(path), "size": st.st_size,
                    "mtime_ns": st.st_mtime_ns})
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_configs(args.config_dir)
    res_root = resolve_path(args.results_root) if args.results_root else results_root(cfg)
    act_dir = resolve_path(args.activations) if args.activations \
        else os.path.join(res_root, "01_activations")
    out_dir = resolve_path(args.out) if args.out else os.path.join(res_root, "02_vectors")
    os.makedirs(out_dir, exist_ok=True)

    partial_root = os.path.join(act_dir, "partial")
    partial_dirs = sorted(glob.glob(os.path.join(partial_root, "shard*")))
    if not partial_dirs:
        partial_dirs = [partial_root]
    if not os.path.isdir(partial_root):
        print(f"[error] Stage 1 artifacts not found: {partial_root}\n"
              "Run `python main.py --experiment extraction` first.", file=sys.stderr)
        return 2

    # Expected emotion list from Stage 1 (global list is shard-independent).
    names_path = os.path.join(act_dir, "emotion_names.json")
    expected = None
    if os.path.exists(names_path):
        with open(names_path, "r", encoding="utf-8") as f:
            expected = [str(x) for x in json.load(f)]
    if args.emotions:
        wanted = {e.strip() for e in args.emotions.split(",") if e.strip()}
        expected = [e for e in (expected or []) if e in wanted]

    files = []
    for d in partial_dirs:
        files.extend(sorted(glob.glob(os.path.join(d, "group_*.npz"))))
    files = [f for f in files if ".partial." not in os.path.basename(f)]
    if args.dry_run:
        print(json.dumps({"activations": act_dir, "out": out_dir,
                          "group_files": files,
                          "expected_emotions": len(expected) if expected else None},
                         ensure_ascii=False, indent=2))
        return 0

    compat = {
        "inputs": _input_signature(files),
        "expected_emotions": expected,
        "allow_partial": bool(args.allow_partial),
    }
    manager = CheckpointManager(
        "vectors", "vectors", stage_checkpoint_dir(res_root, "vectors"),
        config=cfg, compat_config=compat,
        compute={"aggregation_dtype": "float64"},
    )
    if args.force or not args.resume:
        manager.reset(archive=True)
    try:
        state = manager.load(require_config_match=not args.force)
    except CheckpointConfigMismatch as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 3
    if state and state.get("status") == "completed" and args.resume \
            and os.path.exists(os.path.join(out_dir, "emotion_vectors.npz")):
        print(f"[skip] emotion vectors already built in {out_dir} "
              f"(use --fresh to redo)")
        return 0
    if state is None and args.resume and not args.force \
            and os.path.exists(os.path.join(out_dir, "emotion_vectors.npz")):
        out_mtime = os.path.getmtime(os.path.join(out_dir, "emotion_vectors.npz"))
        if files and all(os.path.getmtime(f) <= out_mtime for f in files):
            print(f"[skip] {out_dir}/emotion_vectors.npz is newer than all Stage-1 "
                  f"inputs (legacy run without a manifest; use --fresh to redo)")
            return 0

    with StopFlag() as stop:
        try:
            data = load_partial_sums(partial_dirs, expected_emotions=expected,
                                     require_all=not args.allow_partial)
        except IncompleteActivations as exc:
            manager.fail(str(exc))
            print(f"[error] {exc}", file=sys.stderr)
            return 4
        manager.add_extra(n_groups=data["n_groups"],
                          emotion_names=data["emotion_names"])
        manager.mark_processed(data["emotion_names"])
        manager.save(status="running", extra={"phase": "loaded"})
        if stop.check("vectors"):
            manager.interrupt()
            return 130

        names = data["emotion_names"]
        counts = data["counts_50"]
        sums = data["sums_50"]
        print(f"emotions={len(names)} sums_50={sums.shape} "
              f"counts range=({counts.min()},{counts.max()})", flush=True)
        means, global_mean, vectors = build_vectors(sums, counts, names)
        vectors0 = None
        means0 = gm0 = counts_0 = None
        if "sums_0" in data:
            counts_0 = data["counts_0"]
            means0, gm0, vectors0 = build_vectors(data["sums_0"], counts_0, names)

        layers_idx = np.asarray(data.get("layer_indices",
                                        np.arange(vectors.shape[1])), dtype=np.int32)
        arrays = {
            "vectors": vectors.astype(np.float32),
            "emotion_means": means.astype(np.float32),
            "global_mean": global_mean.astype(np.float32),
            "counts": counts.astype(np.int32),
            "counts_50": counts.astype(np.int32),
            "emotion_names": np.asarray(names, dtype=object),
            "layer_indices": layers_idx,
        }
        if counts_0 is not None:
            arrays["counts_0"] = counts_0.astype(np.int32)
        atomic_save_npz(os.path.join(out_dir, "emotion_vectors.npz"), arrays,
                        compressed=True, backup=True)
        manager.save(status="running", extra={"phase": "primary_saved"})

        layer_stats = layer_statistics(vectors, means, names)
        atomic_write_json({"layers": layer_stats,
                           "layer_indices": layers_idx.tolist()},
                          os.path.join(out_dir, "layer_stats.json"))

        if vectors0 is not None:
            arrays0 = {
                "vectors": vectors0.astype(np.float32),
                "emotion_means": means0.astype(np.float32),
                "global_mean": gm0.astype(np.float32),
                "counts": counts_0.astype(np.int32),
                "emotion_names": np.asarray(names, dtype=object),
                "layer_indices": layers_idx,
            }
            atomic_save_npz(os.path.join(out_dir, "emotion_vectors_start0.npz"),
                            arrays0, compressed=True, backup=True)
            sens = compare_start_positions(vectors, vectors0, names)
            atomic_write_json({
                "by_layer": sens,
                "note": ("start=50 pooling averages tokens [50, T); start=0 averages "
                         "all tokens. Vectors themselves differ only slightly; the "
                         "cosine-similarity structure of emotion space is preserved."),
            }, os.path.join(out_dir, "sensitivity_start_position.json"))

        meta = {
            "experiment_id": "02_build_vectors",
            "created_at": now_iso(),
            "source_activations": act_dir,
            "n_emotions": len(names),
            "n_layers": int(vectors.shape[1]),
            "hidden_size": int(vectors.shape[2]),
            "layer_indices": layers_idx.tolist(),
            "pooling": cfg["data"]["extraction"].get("pooling", {}),
            "formula": "mu_e,l = mean_i h_i,l ; mu_l = mean_e mu_e,l ; v_e,l = mu_e,l - mu_l",
            "counts": {n: int(c) for n, c in zip(names, counts)},
            "input_files": data["files"],
            "environment": environment_info(),
            "checkpoint": manager.describe(),
        }
        atomic_write_json(meta, os.path.join(out_dir, "meta.json"))
        atomic_write_json({
            "stage": "vectors", "status": "completed", "completed_at": now_iso(),
            "output_dir": out_dir, "n_emotions": len(names),
        }, os.path.join(out_dir, "_stage_complete.json"))
        manager.complete(extra={"phase": "done", "output_dir": out_dir})
        print("wrote", out_dir, flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

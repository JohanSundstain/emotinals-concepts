#!/usr/bin/env python3
"""Stage 6 -- logit lens of emotion vectors through the Qwen3-32B unembedding.

For selected emotions and layers we project the mean emotion directions (raw
and PCA-debiased) onto ``lm_head`` and report the tokens that are most
boosted / suppressed by that direction.  We also compute the cosine between
emotion-vector directions and the unembedding directions of the corresponding
emotion words, and how well the residual-stream emotion geometry agrees with
the unembedding geometry (Spearman correlation of pairwise similarities).

Approximation caveat (also documented in ``reports/06_logit_lens.md``)
-----------------------------------------------------------------------
Qwen3 applies a final RMSNorm to every residual-stream vector before
``lm_head``.  Our vectors are *means over tokens/stories*, so applying RMSNorm
to the mean is not identical to averaging normalised activations.  Two variants
are produced:
  * ``raw_projection``  -- v @ W.T (classical logit lens, approximate);
  * ``final_rmsnorm``   -- RMSNorm(v; model.norm.weight) @ W.T (closer to the
    model's actual computation).
Both are saved; neither is an exact forward-pass logit.

Hardware: CPU only.  Nothing is sent to a GPU; ``torch`` is used only to read
and dequantise the safetensors weights via mmap on CPU.

Examples
--------
    python3 scripts/06_logit_lens.py --help
    python3 scripts/06_logit_lens.py --synthetic \
        --synthetic-dir results/05_geometry/synthetic_demo/synthetic_inputs \
        --out-dir results/06_logit_lens/synthetic_demo \
        --fig-prefix 06_demo_synth_
    python3 scripts/06_logit_lens.py        # real run, once stages 2-3 are done
"""
from __future__ import annotations

import argparse
import os
import sys
import time

# Projection is one large matmul per (layer, variant, norm) chunk; a few BLAS
# threads are much faster than the default one-per-core setting, which
# oversubscribes a shared machine.  Overridable by env.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.analysis import logit_lens as ll  # noqa: E402
from src.analysis import plots, similarity  # noqa: E402
from src.utils.common import (environment_info, load_configs, now_iso,  # noqa: E402
                              save_json)

NORM_LABELS = {"raw_projection": False, "final_rmsnorm": True}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--vectors", default=similarity.DEFAULT_VECTORS,
                   help="stage-2 artifact (default: %(default)s)")
    p.add_argument("--debiased", default=similarity.DEFAULT_DEBIASED,
                   help="stage-3 artifact with raw+debiased vectors (default: %(default)s)")
    p.add_argument("--model-dir", default=ll.DEFAULT_MODEL_DIR,
                   help="local HF snapshot directory (default: %(default)s)")
    p.add_argument("--lm-head-safetensors", default=None,
                   help="override path to the safetensors shard holding lm_head.weight")
    p.add_argument("--tokenizer", default=None,
                   help="tokenizer directory (default: --model-dir)")
    p.add_argument("--out-dir", default=os.path.join("results", "06_logit_lens"))
    p.add_argument("--figures-dir", default=os.path.join("reports", "figures"))
    p.add_argument("--fig-prefix", default="06_")
    p.add_argument("--layers", default="8,16,24,32,40,48,56,63")
    p.add_argument("--main-layer", type=int, default=40,
                   help="layer used for the headline heatmaps (default: %(default)s)")
    p.add_argument("--emotions", default=",".join(ll.DEFAULT_EMOTIONS),
                   help="comma-separated emotion names for the detailed token tables")
    p.add_argument("--top-k", type=int, default=20,
                   help="tokens per direction in the tables (default: %(default)s)")
    p.add_argument("--final-norm", choices=["both", "raw", "final"], default="both",
                   help="which projection variant(s) to run (default: both)")
    p.add_argument("--primary-norm", choices=list(NORM_LABELS), default="raw_projection",
                   help="variant used in the markdown headline tables (default: raw)")
    p.add_argument("--vocab-chunk", type=int, default=32768)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-figures", action="store_true")
    p.add_argument("--synthetic", action="store_true",
                   help="run the whole pipeline on synthetic vectors + synthetic lm_head")
    p.add_argument("--synthetic-dir", default=None,
                   help="directory with (or for) synthetic vector artifacts "
                        "(default: <out-dir>/synthetic_inputs)")
    p.add_argument("--synthetic-lm-head-dir", default=None,
                   help="where to store the synthetic lm_head npz "
                        "(default: same as --synthetic-dir)")
    p.add_argument("--synthetic-vocab", type=int, default=4096)
    p.add_argument("--synthetic-quantized", action="store_true",
                   help="store the synthetic lm_head as FP8 block-wise + scale_inv "
                        "(exercises the dequantisation path)")
    p.add_argument("--lm-head", choices=["auto", "synthetic", "real"], default="auto",
                   help="which unembedding to use: 'auto' = synthetic iff --synthetic, "
                        "otherwise the real /app/model checkpoint (default: %(default)s). "
                        "Use '--synthetic --lm-head real' for a full-scale CPU preflight "
                        "of the real unembedding with synthetic emotion vectors.")
    p.add_argument("--synthetic-emotions", type=int, default=171)
    p.add_argument("--synthetic-layers", type=int, default=64)
    p.add_argument("--synthetic-dim", type=int, default=5120)
    p.add_argument("--force-synthetic", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--quiet", action="store_true")
    return p


class Reporter:
    def __init__(self, quiet: bool = False):
        self.quiet = quiet
        self.t0 = time.time()

    def __call__(self, msg: str) -> None:
        if not self.quiet:
            print(f"[06_logit_lens +{time.time() - self.t0:6.1f}s] {msg}", flush=True)


def parse_emotions(spec: str, names: list[str]) -> tuple[list[str], list[int]]:
    present = {n: i for i, n in enumerate(names)}
    wanted = [s.strip() for s in str(spec).split(",") if s.strip()]
    found = [w for w in wanted if w in present]
    missing = [w for w in wanted if w not in present]
    if not found:
        found = names[:min(19, len(names))]
    return found, [present[w] for w in found]


# --------------------------------------------------------------------------- #
# Projector setup
# --------------------------------------------------------------------------- #

def use_synthetic_lm_head(args) -> bool:
    """Decide whether to build the synthetic unembedding (see ``--lm-head``)."""
    if args.lm_head == "synthetic":
        return True
    if args.lm_head == "real":
        return False
    return bool(args.synthetic)


def make_projector(args, artifacts: dict, resp: Reporter) -> tuple[ll.LmHeadProjector, dict]:
    """Load (or synthesise) the unembedding and return a projector + info dict."""
    names = artifacts["names"]
    dim = artifacts["dim"]

    if use_synthetic_lm_head(args):
        syn_dir = similarity.project_path(args.synthetic_dir) if args.synthetic_dir \
            else os.path.join(similarity.project_path(args.out_dir), "synthetic_inputs")
        head_dir = similarity.project_path(args.synthetic_lm_head_dir) \
            if args.synthetic_lm_head_dir else syn_dir
        os.makedirs(syn_dir, exist_ok=True)
        os.makedirs(head_dir, exist_ok=True)
        head_path = os.path.join(
            head_dir,
            f"synthetic_lm_head_v{args.synthetic_vocab}_d{dim}"
            f"{'_fp8' if args.synthetic_quantized else ''}.npz")
        if args.force_synthetic or not os.path.exists(head_path):
            resp(f"building synthetic lm_head {head_path}")
            # Use the stage-3 debiased vectors at the main layer to give the
            # emotion-word tokens a meaningful direction.
            vecs = artifacts["sources"].get("debiased", artifacts["sources"]["raw"])
            layer = int(max(0, min(args.main_layer, artifacts["n_layers"] - 1)))
            data = ll.save_synthetic_lm_head(
                head_path,
                vocab_size=max(args.synthetic_vocab, len(names) + 64),
                dim=dim,
                seed=args.seed,
                emotion_names=names,
                vectors=vecs,
                layer=layer,
                quantize=args.synthetic_quantized,
            )
            token_labels = data["token_labels"]
        else:
            token_labels = None
            resp(f"reusing synthetic lm_head {head_path}")
        head = ll.load_lm_head_npz(head_path)
        if token_labels is None:
            with np.load(head_path, allow_pickle=False) as z:
                token_labels = [str(x) for x in z["token_labels"].tolist()]
        token_utils = ll.synthetic_token_utils(token_labels)
        projector = ll.LmHeadProjector(
            head["weight"], token_utils=token_utils,
            norm_weight=head["norm_weight"], eps=1e-6,
            name="synthetic_lm_head", source_info=head["meta"])
        info = {"synthetic": True, "head_meta": head["meta"], "tokenizer_vocab": len(token_labels),
                "head_path": head_path}
        return projector, info

    # ---- real checkpoint ---- #
    if args.lm_head_safetensors:
        spec = ll.find_lm_head_spec(args.model_dir)
        spec["safetensors"] = args.lm_head_safetensors
    else:
        spec = ll.find_lm_head_spec(args.model_dir)
    resp(f"loading lm_head from {spec['safetensors']} ({spec['tensor_name']}) on CPU")
    head = ll.load_lm_head(spec)
    tokenizer_dir = args.tokenizer or args.model_dir
    resp(f"loading tokenizer from {tokenizer_dir} on CPU")
    token_utils = ll.load_tokenizer_utils(tokenizer_dir)
    if int(head["weight"].shape[0]) != int(token_utils["vocab_size"]):
        resp(f"  ! warning: lm_head vocab {head['weight'].shape[0]} != tokenizer vocab "
             f"{token_utils['vocab_size']}")
    projector = ll.LmHeadProjector(
        head["weight"], token_utils=token_utils,
        norm_weight=head["norm_weight"], eps=float(head["meta"].get("rms_norm_eps", 1e-6)),
        name="lm_head", source_info=head["meta"])
    info = {"synthetic": False, "head_meta": head["meta"], "spec": spec,
            "tokenizer_vocab": int(token_utils["vocab_size"])}
    return projector, info


# --------------------------------------------------------------------------- #
# Main analysis
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    resp = Reporter(args.quiet)
    started = now_iso()
    out_dir = similarity.project_path(args.out_dir)
    figures_dir = similarity.project_path(args.figures_dir)
    os.makedirs(out_dir, exist_ok=True)
    if not args.skip_figures:
        os.makedirs(figures_dir, exist_ok=True)
    fig_prefix = args.fig_prefix

    # ---- load emotion vectors (real or synthetic) ---- #
    if args.synthetic:
        syn_dir = similarity.project_path(args.synthetic_dir) if args.synthetic_dir \
            else os.path.join(out_dir, "synthetic_inputs")
        meta_path = os.path.join(syn_dir, "synthetic_meta.json")
        if args.force_synthetic or not os.path.exists(meta_path):
            resp(f"generating synthetic vectors in {syn_dir}")
            paths = similarity.save_synthetic_artifacts(
                syn_dir, n_emotions=args.synthetic_emotions,
                n_layers=args.synthetic_layers, dim=args.synthetic_dim,
                n_families=12, seed=args.seed)
        else:
            import json

            with open(meta_path, "r", encoding="utf-8") as f:
                paths = json.load(f)["paths"]
            resp(f"reusing synthetic vectors from {syn_dir}")
        artifacts = similarity.load_vector_artifacts(paths["vectors"], paths["debiased"])
        input_paths = [paths["vectors"], paths["debiased"]]
        synthetic = True
    else:
        artifacts = similarity.load_vector_artifacts(args.vectors, args.debiased)
        input_paths = artifacts["paths"]
        synthetic = False

    names: list[str] = artifacts["names"]
    n_emotions, n_layers, dim = artifacts["n_emotions"], artifacts["n_layers"], artifacts["dim"]
    layers = ll.parse_int_list(args.layers, ll.DEFAULT_LAYERS)
    layers = sorted({int(l) for l in layers if 0 <= int(l) < n_layers})
    main_layer = int(max(0, min(args.main_layer, n_layers - 1)))
    if main_layer not in layers:
        layers = sorted(set(layers) | {main_layer})
    selected, selected_idx = parse_emotions(args.emotions, names)
    resp(f"vectors: {n_emotions} emotions x {n_layers} layers x {dim}; "
         f"layers={layers}; selected emotions={len(selected)}")

    # ---- unembedding projector ---- #
    projector, proj_info = make_projector(args, artifacts, resp)
    V = projector.vocab_size
    n_valid = projector.n_valid
    resp(f"unembedding: vocab={V} (tokenizer-valid ids: {n_valid}), dim={projector.dim}, "
         f"dtype={proj_info['head_meta'].get('orig_dtype')}, "
         f"quantized={proj_info['head_meta'].get('quantized')}")
    if args.synthetic and not use_synthetic_lm_head(args):
        resp("PREFLIGHT MODE: synthetic emotion vectors projected on the REAL unembedding "
             "(validates the full-size CPU path; not a scientific result)")

    # ---- emotion-word token directions ---- #
    meta_by_name = similarity.emotion_meta_by_name()
    ids_by_name: dict[str, list[int]] = {}
    for name in names:
        word = meta_by_name.get(name, {}).get("en", name)
        ids = [i for i in projector.token_utils.get("word_ids", lambda w: [])(word)
               if 0 <= i < n_valid]
        if ids:
            ids_by_name[name] = ids
    dir_names, dirs = projector.mean_token_directions(ids_by_name)
    dir_index_global = {nm: names.index(nm) for nm in dir_names}
    dir_global_idx = np.array([dir_index_global[nm] for nm in dir_names], dtype=np.int64)
    resp(f"emotion-word token directions: {len(dir_names)}/{len(names)} words tokenised")

    norm_labels = list(NORM_LABELS) if args.final_norm == "both" else (
        ["raw_projection"] if args.final_norm == "raw" else ["final_rmsnorm"])
    primary_variant = "debiased" if "debiased" in artifacts["source_names"] else artifacts["source_names"][0]
    primary_norm = args.primary_norm if args.primary_norm in norm_labels else norm_labels[0]
    # Column indices of layer_summary_rows (see the CSV header written below).
    COL_MEDIAN_PCT, COL_MEAN_PCT, COL_MEDIAN_SEL_PCT, COL_MEAN_Z, COL_MEAN_Z_SEL = 5, 6, 7, 8, 9
    resp(f"sources={artifacts['source_names']}, norm variants={norm_labels}, "
         f"primary=({primary_variant},{primary_norm})")

    # ---- output containers ---- #
    records: dict = {variant: {norm: {} for norm in norm_labels}
                     for variant in artifacts["source_names"]}
    up_rows: list[list] = []
    down_rows: list[list] = []
    own_rank_rows: list[list] = []
    layer_summary_rows: list[list] = []
    alignment_rows: list[list] = []
    cos_by_variant: dict[str, np.ndarray] = {}
    special_ids = set(int(x) for x in projector.token_utils.get("special_ids", set()))

    # ---- cosine(emotion vector, emotion-word direction) + alignment ---- #
    for variant in artifacts["source_names"]:
        vecs = artifacts["sources"][variant]
        cos_stack = np.empty((len(layers), n_emotions, len(dir_names)), dtype=np.float32)
        token_sim = (dirs @ dirs.T).astype(np.float64)
        for li, layer in enumerate(layers):
            cos_stack[li] = projector.cosine_to_directions(vecs[:, layer, :], dirs,
                                                           apply_final_norm=False)
            sub = similarity.cosine_similarity_matrix(vecs[dir_global_idx, layer, :])
            res = ll.alignment_score(sub, token_sim)
            alignment_rows.append([layer, variant, similarity.fmt(res["spearman"], 6),
                                   similarity.fmt(res["p_value"], 8), res["n_pairs"]])
        cos_by_variant[variant] = cos_stack
    resp("emotion-token cosine and geometry alignment computed")

    # ---- main projection loop ---- #
    for variant in artifacts["source_names"]:
        vecs = artifacts["sources"][variant]
        for layer in layers:
            x = vecs[:, layer, :]
            for norm_label in norm_labels:
                apply_norm = NORM_LABELS[norm_label]
                logits = projector.project(x, apply_final_norm=apply_norm,
                                           chunk_vocab=args.vocab_chunk)
                z = projector.zscore_rows(logits)
                # detailed top tokens for selected emotions
                for emo, eidx in zip(selected, selected_idx):
                    top = projector.top_tokens(logits[eidx], k=args.top_k, z=z[eidx],
                                              exclude_ids=special_ids)
                    up = []
                    for rank, (tid, val) in enumerate(top["top_up"], start=1):
                        tok = projector.decode([tid])[0]
                        up.append({"rank": rank, "token": tok, "id": int(tid),
                                   "logit": float(val), "z": float(z[eidx, tid]),
                                   "is_special": bool(tid in special_ids)})
                        up_rows.append([variant, norm_label, layer, emo, rank, "up",
                                        int(tid), tok, similarity.fmt(val, 5),
                                        similarity.fmt(z[eidx, tid], 4)])
                    down = []
                    for rank, (tid, val) in enumerate(top["top_down"], start=1):
                        tok = projector.decode([tid])[0]
                        down.append({"rank": rank, "token": tok, "id": int(tid),
                                     "logit": float(val), "z": float(z[eidx, tid]),
                                     "is_special": bool(tid in special_ids)})
                        down_rows.append([variant, norm_label, layer, emo, rank, "down",
                                          int(tid), tok, similarity.fmt(val, 5),
                                          similarity.fmt(z[eidx, tid], 4)])
                    records[variant][norm_label].setdefault(str(layer), {})[emo] = {
                        "top_up": up, "top_down": down}

                # own-token rank / z for every tokenised emotion
                own_ranks, own_ranks_sel, own_z, own_z_sel = [], [], [], []
                for nm, ids in ids_by_name.items():
                    eidx = names.index(nm)
                    res = ll.rank_of_token(logits[eidx], ids, n_valid=n_valid)
                    if res["rank"] is None:
                        continue
                    pct = float(res["rank"]) / float(res["vocab_size"])
                    best = projector.decode([res["best_id"]])[0]
                    own_rank_rows.append([
                        variant, norm_label, layer, nm, res["rank"], similarity.fmt(pct, 8),
                        similarity.fmt(res["best_logit"], 5),
                        similarity.fmt(z[eidx, res["best_id"]], 4), best,
                        int(nm in selected),
                    ])
                    own_ranks.append(pct)
                    own_z.append(float(z[eidx, res["best_id"]]))
                    if nm in selected:
                        own_ranks_sel.append(pct)
                        own_z_sel.append(float(z[eidx, res["best_id"]]))
                layer_summary_rows.append([
                    variant, norm_label, layer,
                    similarity.fmt(float(logits.mean()), 5),
                    similarity.fmt(float(logits.std()), 5),
                    similarity.fmt(float(np.median(own_ranks)) if own_ranks else float("nan"), 8),
                    similarity.fmt(float(np.mean(own_ranks)) if own_ranks else float("nan"), 8),
                    similarity.fmt(float(np.median(own_ranks_sel)) if own_ranks_sel else float("nan"), 8),
                    similarity.fmt(float(np.mean(own_z)) if own_z else float("nan"), 5),
                    similarity.fmt(float(np.mean(own_z_sel)) if own_z_sel else float("nan"), 5),
                ])
                del logits, z
            resp(f"[{variant}] layer {layer} done")
        resp(f"[{variant}] projection complete")

    # ---- write artifacts ---- #
    files: dict[str, str] = {}
    files["top_tokens"] = os.path.join(out_dir, "top_tokens.json")
    save_json({
        "variant_note": "top_up = tokens with the highest logit (most boosted by the emotion "
                        "direction); top_down = lowest logits (most suppressed); "
                        "z = per-row z-score across the vocabulary",
        "norm_variants": {k: {"apply_final_norm": v} for k, v in NORM_LABELS.items()},
        "layers": layers,
        "selected_emotions": selected,
        "sources": list(artifacts["source_names"]),
        "records": records,
    }, files["top_tokens"])

    files["top_up_csv"] = os.path.join(out_dir, "top_tokens_up.csv")
    similarity.write_csv(files["top_up_csv"], up_rows,
                         header=["variant", "norm", "layer", "emotion", "rank", "direction",
                                 "token_id", "token", "logit", "z"])
    files["top_down_csv"] = os.path.join(out_dir, "top_tokens_down.csv")
    similarity.write_csv(files["top_down_csv"], down_rows,
                         header=["variant", "norm", "layer", "emotion", "rank", "direction",
                                 "token_id", "token", "logit", "z"])
    files["own_rank_csv"] = os.path.join(out_dir, "own_token_rank.csv")
    similarity.write_csv(files["own_rank_csv"], own_rank_rows,
                         header=["variant", "norm", "layer", "emotion", "rank",
                                 "rank_percentile", "own_logit", "own_z", "own_token",
                                 "is_selected"])
    files["layer_summary_csv"] = os.path.join(out_dir, "layer_summary.csv")
    similarity.write_csv(files["layer_summary_csv"], layer_summary_rows,
                         header=["variant", "norm", "layer", "logit_mean", "logit_std",
                                 "median_own_rank_pct", "mean_own_rank_pct",
                                 "median_own_rank_pct_selected", "mean_own_z",
                                 "mean_own_z_selected"])
    files["alignment_csv"] = os.path.join(out_dir, "alignment.csv")
    similarity.write_csv(files["alignment_csv"], alignment_rows,
                         header=["layer", "variant", "spearman", "p_value", "n_pairs"])

    files["emotion_token_cosines"] = os.path.join(out_dir, "emotion_token_cosines.npz")
    np.savez_compressed(
        files["emotion_token_cosines"],
        layers=np.array(layers, dtype=np.int32),
        cos=cos_by_variant[primary_variant],
        row_names=np.array(names, dtype="U64"),
        col_names=np.array(dir_names, dtype="U64"),
        source=np.array([primary_variant]),
    )
    cos_rows = []
    cos_primary = cos_by_variant[primary_variant]
    for li, layer in enumerate(layers):
        for i, nm in enumerate(names):
            for j, dn in enumerate(dir_names):
                cos_rows.append([layer, nm, dn, similarity.fmt(cos_primary[li, i, j], 6)])
    files["emotion_token_cosines_csv"] = os.path.join(out_dir, "emotion_token_cosines.csv")
    similarity.write_csv(files["emotion_token_cosines_csv"], cos_rows,
                         header=["layer", "emotion", "target_word", "cosine"])

    # ---- summary numbers ---- #
    def mean_by_layer(variant: str, norm: str, col: int) -> dict[int, float]:
        out = {}
        for row in layer_summary_rows:
            if row[0] == variant and row[1] == norm:
                try:
                    out[int(row[2])] = float(row[col])
                except (TypeError, ValueError):
                    out[int(row[2])] = float("nan")
        return out

    align_by_variant = {}
    for variant in artifacts["source_names"]:
        vals = [float(r[2]) for r in alignment_rows if r[1] == variant and r[2] != "nan"]
        align_by_variant[variant] = {
            "mean_spearman": float(np.mean(vals)) if vals else float("nan"),
            "max_spearman": float(np.max(vals)) if vals else float("nan"),
            "best_layer": int([r[0] for r in alignment_rows
                               if r[1] == variant and r[2] != "nan"][int(np.argmax(vals))]) if vals else None,
        }

    summary = {
        "experiment_id": "06_logit_lens" + (f"_{args.tag}" if args.tag else ""),
        "synthetic": synthetic,
        "sources": list(artifacts["source_names"]),
        "selected_emotions": selected,
        "layers": layers,
        "main_layer": main_layer,
        "top_k": args.top_k,
        "norm_variants": {k: {"apply_final_norm": v} for k, v in NORM_LABELS.items()},
        "primary": {"variant": primary_variant, "norm": primary_norm},
        "unembedding": {
            "synthetic": proj_info["synthetic"],
            "vocab_size": int(V),
            "n_valid_token_ids": int(n_valid),
            "dim": int(projector.dim),
            "meta": proj_info["head_meta"],
            "tokenizer_vocab": proj_info["tokenizer_vocab"],
            "n_emotion_words_tokenised": len(dir_names),
            "note": "rows with id >= n_valid_token_ids are padding/reserved "
                    "embedding rows; they are excluded from top-token tables and ranks",
        },
        "approximation": {
            "final_rmsnorm_before_lm_head": True,
            "rms_norm_eps": float(getattr(projector, "eps", 1e-6)),
            "note": "vectors are means; RMSNorm of a mean is not the mean of "
                    "normalised activations, so both variants are approximate logit lens",
        },
        "alignment": align_by_variant,
        "own_token": {
            variant: {
                norm: {
                    "median_rank_pct": mean_by_layer(variant, norm, COL_MEDIAN_PCT),
                    "median_rank_pct_selected": mean_by_layer(variant, norm, COL_MEDIAN_SEL_PCT),
                    "mean_own_z": mean_by_layer(variant, norm, COL_MEAN_Z),
                } for norm in norm_labels
            } for variant in artifacts["source_names"]
        },
        "artifact_files": files,
    }

    # ---- figures ---- #
    figs: list[str] = []
    if not args.skip_figures:
        try:
            series = {}
            for variant in artifacts["source_names"]:
                series[f"{variant} (raw proj.)"] = [
                    float(r[2]) for r in alignment_rows
                    if r[1] == variant and r[2] != "nan"]
            plots.plot_layer_series(
                layers, {k: v for k, v in series.items()},
                os.path.join(figures_dir, f"{fig_prefix}alignment_by_layer.png"),
                title="Agreement between residual-stream and unembedding emotion geometry",
                ylabel="Spearman rho (pairwise cosine similarity)")
        except Exception as exc:
            resp(f"  ! alignment figure failed: {exc}")
        else:
            figs.append(os.path.join(figures_dir, f"{fig_prefix}alignment_by_layer.png"))

        for variant in artifacts["source_names"]:
            for norm in norm_labels:
                try:
                    p = os.path.join(figures_dir,
                                     f"{fig_prefix}own_token_rank_{variant}_{norm}.png")
                    plots.plot_layer_series(
                        layers,
                        {"median over all emotions":
                             [mean_by_layer(variant, norm, COL_MEDIAN_PCT).get(l, float("nan"))
                              for l in layers],
                         "median over selected emotions":
                             [mean_by_layer(variant, norm, COL_MEDIAN_SEL_PCT).get(l, float("nan"))
                              for l in layers]},
                        p,
                        title=f"{variant}, {norm}: rank of the emotion's own word token",
                        ylabel="rank percentile (0 = token 1, 1 = last token)")
                except Exception as exc:
                    resp(f"  ! own-rank figure failed: {exc}")
                else:
                    figs.append(p)
                try:
                    p = os.path.join(figures_dir,
                                     f"{fig_prefix}own_token_logit_{variant}_{norm}.png")
                    plots.plot_layer_series(
                        layers,
                        {"all emotions": [mean_by_layer(variant, norm, COL_MEAN_Z).get(l, float("nan"))
                                          for l in layers],
                         "selected emotions": [mean_by_layer(variant, norm, COL_MEAN_Z_SEL)
                                               .get(l, float("nan")) for l in layers]},
                        p,
                        title=f"{variant}, {norm}: mean z-score of the own emotion-word token",
                        ylabel="mean z of best own token")
                except Exception as exc:
                    resp(f"  ! own-logit figure failed: {exc}")
                else:
                    figs.append(p)

        # selected-emotion own-rank curves (primary config)
        try:
            p = os.path.join(figures_dir,
                             f"{fig_prefix}selected_own_rank_{primary_variant}_{primary_norm}.png")
            series2 = {}
            for emo in selected:
                vals = []
                for l in layers:
                    found = None
                    for row in own_rank_rows:
                        if (row[0] == primary_variant and row[1] == primary_norm
                                and int(row[2]) == l and row[3] == emo):
                            found = float(row[5])
                            break
                    vals.append(found if found is not None else float("nan"))
                series2[emo] = vals
            plots.plot_layer_series(layers, series2, p,
                                    title="Rank of each selected emotion's own word token "
                                          f"({primary_variant}, {primary_norm})",
                                    ylabel="rank percentile")
        except Exception as exc:
            resp(f"  ! selected own-rank figure failed: {exc}")
        else:
            figs.append(p)

        # own-rank heatmap: selected emotions x layers (primary config)
        try:
            mat = np.full((len(selected), len(layers)), np.nan, dtype=np.float64)
            for i, emo in enumerate(selected):
                for j, l in enumerate(layers):
                    for row in own_rank_rows:
                        if (row[0] == primary_variant and row[1] == primary_norm
                                and int(row[2]) == l and row[3] == emo):
                            mat[i, j] = float(row[5])
                            break
            p = os.path.join(figures_dir,
                             f"{fig_prefix}own_rank_heatmap_{primary_variant}_{primary_norm}.png")
            plots.plot_matrix_heatmap(mat, selected, [str(l) for l in layers], p,
                                      title="Own emotion-word token rank percentile by layer",
                                      cmap="viridis_r", vmin=0.0, vmax=float(np.nanmax(mat)),
                                      xlabel="layer", ylabel="emotion",
                                      colorbar_label="rank percentile")
        except Exception as exc:
            resp(f"  ! rank heatmap failed: {exc}")
        else:
            figs.append(p)

        # emotion-token cosine heatmap at the main layer
        try:
            li = layers.index(main_layer)
            p = os.path.join(figures_dir,
                             f"{fig_prefix}emotion_token_cosine_{primary_variant}_layer{main_layer}.png")
            plots.plot_emotion_token_heatmap(
                cos_primary[li], names, dir_names, p,
                title=f"{primary_variant}: cosine(emotion vector, emotion-word token direction), "
                      f"layer {main_layer}")
        except Exception as exc:
            resp(f"  ! cosine heatmap failed: {exc}")
        else:
            figs.append(p)
    summary["figures"] = figs

    save_json(summary, os.path.join(out_dir, "summary.json"))
    save_json({
        "experiment_id": summary["experiment_id"],
        "started_at": started,
        "finished_at": now_iso(),
        "seed": args.seed,
        "synthetic": synthetic,
        "inputs": {
            "vector_paths": input_paths,
            "vectors_meta": artifacts.get("meta"),
            "shapes": {k: list(v.shape) for k, v in artifacts["sources"].items()},
            "unembedding": proj_info["head_meta"],
        },
        "config_snapshot": {
            "model_dir": args.model_dir, "lm_head_safetensors": args.lm_head_safetensors,
            "lm_head_source": args.lm_head,
            "tokenizer": args.tokenizer, "layers": layers, "main_layer": main_layer,
            "emotions": selected, "top_k": args.top_k, "final_norm": args.final_norm,
            "primary_norm": args.primary_norm, "vocab_chunk": args.vocab_chunk,
            "seed": args.seed, "synthetic": args.synthetic,
            "synthetic_vocab": args.synthetic_vocab,
            "synthetic_quantized": args.synthetic_quantized,
        },
        "configs": {"model": load_configs().get("model")},
        "environment": environment_info(),
    }, os.path.join(out_dir, "run_meta.json"))

    # ---- markdown tables ---- #
    tables_path = os.path.join(out_dir, "tables.md")
    write_markdown_tables(
        tables_path, records, layers, selected, primary_variant, primary_norm,
        args.top_k, align_by_variant, layer_summary_rows, own_rank_rows,
        primary_variant, projector)
    files["tables_md"] = tables_path
    summary["artifact_files"] = files
    save_json(summary, os.path.join(out_dir, "summary.json"))

    # ---- console summary ---- #
    for variant in artifacts["source_names"]:
        al = align_by_variant[variant]
        resp(f"[{variant}] mean Spearman(geometry, unembedding) = {al['mean_spearman']:.3f} "
             f"(best layer {al['best_layer']}: {al['max_spearman']:.3f})")
    for variant in artifacts["source_names"]:
        for norm in norm_labels:
            m = mean_by_layer(variant, norm, COL_MEDIAN_PCT)
            best_l = min(m, key=lambda l: (m[l] if np.isfinite(m[l]) else np.inf))
            resp(f"[{variant},{norm}] median own-word rank percentile by layer: "
                 f"min {m.get(best_l, float('nan')):.4f} at layer {best_l}; "
                 f"at main layer {main_layer}: {m.get(main_layer, float('nan')):.4f}")
    resp(f"wrote {out_dir} ({len(figs)} figures)")
    return 0


def write_markdown_tables(
    path: str,
    records: dict,
    layers: list[int],
    selected: list[str],
    variant: str,
    norm: str,
    top_k: int,
    align_by_variant: dict,
    layer_summary_rows: list[list],
    own_rank_rows: list[list],
    primary_variant: str,
    projector,
) -> str:
    """Write human-readable markdown tables (top-5 per layer + summary stats)."""
    lines: list[str] = []
    lines.append("# Logit lens -- markdown tables\n")
    lines.append(f"Primary configuration: **variant={variant}, norm={norm}**.  "
                 f"`top_up` = tokens most boosted by the emotion direction, "
                 f"`top_down` = most suppressed. Full top-{top_k} tables are in "
                 f"`top_tokens_up.csv` / `top_tokens_down.csv` / `top_tokens.json`.\n")
    lines.append("## Geometry alignment (residual stream vs unembedding)\n")
    lines.append("| variant | mean Spearman rho | best layer | best rho |")
    lines.append("|---|---|---|---|")
    for var, al in align_by_variant.items():
        lines.append(f"| {var} | {al['mean_spearman']:.3f} | {al['best_layer']} | "
                     f"{al['max_spearman']:.3f} |")
    lines.append("")
    lines.append("## Own emotion-word token rank percentile (primary config)\n")
    lines.append("| emotion | " + " | ".join(f"L{l}" for l in layers) + " |")
    lines.append("|---|" + "|".join(["---"] * len(layers)) + "|")
    own_lookup = {}
    for row in own_rank_rows:
        if row[0] == variant and row[1] == norm:
            own_lookup[(row[3], int(row[2]))] = row[5]
    for emo in selected:
        cells = [own_lookup.get((emo, l), "nan") for l in layers]
        cells = [f"{float(c):.4f}" if c not in ("nan", None) else "nan" for c in cells]
        lines.append(f"| {emo} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Top-5 boosted / suppressed tokens per emotion and layer "
                 f"(variant={variant}, norm={norm})\n")
    for emo in selected:
        lines.append(f"### {emo}\n")
        lines.append("| layer | top-5 boosted tokens | top-5 suppressed tokens |")
        lines.append("|---|---|---|")
        for layer in layers:
            rec = records.get(variant, {}).get(norm, {}).get(str(layer), {}).get(emo)
            if not rec:
                continue
            up = ", ".join(f"`{t['token']}` ({t['z']:+.2f})" for t in rec["top_up"][:5])
            down = ", ".join(f"`{t['token']}` ({t['z']:+.2f})" for t in rec["top_down"][:5])
            lines.append(f"| {layer} | {up} | {down} |")
        lines.append("")
    text = "\n".join(lines)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


if __name__ == "__main__":
    raise SystemExit(main())

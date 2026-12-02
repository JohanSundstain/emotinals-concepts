#!/usr/bin/env python3
"""Stage 5 -- geometry of the Qwen3-32B emotion space (CPU only).

Analyses (for every available vector artifact: raw and/or debiased)
--------------------------------------------------------------------
1. Cosine similarity between the 171 emotion directions for **every layer**
   -> ``[L, E, E]`` stack + nearest-neighbour tables + orderable heatmaps.
2. Synonym / emotion-family grouping: are afraid-scared-frightened closer to
   each other than random emotion pairs at each depth?  Per-layer within- vs
   between-family cosine, k-NN family purity and antonym-pair cosines.
3. PCA per layer: explained variance, PC1-PC3 projections at the "main" layer,
   2-D/3-D visualisations, k-means clustering (k=10 plus elbow/silhouette scan),
   t-SNE/UMAP embeddings.
4. Layer-wise structure: mean pairwise cosine, vector norms, participation
   ratio / effective rank, per-layer silhouette of a fixed clustering + fresh
   k-means silhouette; plots over depth.

Inputs (``docs/INTERFACES.md``)
------------------------------
``results/02_vectors/emotion_vectors.npz`` and/or
``results/03_debias/vectors_debiased.npz``.

If they do not exist yet, use ``--synthetic`` to generate matching synthetic
artifacts (CPU, deterministic) and run the whole pipeline end-to-end.

Outputs -> ``<out-dir>`` (default ``results/05_geometry``): CSV/JSON/NPZ
artifacts; figures -> ``<figures-dir>/05_*.png`` (default ``reports/figures``).

Examples
--------
    python3 scripts/05_geometry.py --help
    python3 scripts/05_geometry.py --synthetic \
        --out-dir results/05_geometry/synthetic_demo \
        --fig-prefix 05_demo_synth_
    python3 scripts/05_geometry.py            # real artifacts, once available
"""
from __future__ import annotations

import argparse
import os
import sys
import time

# The numeric stack defaults to one BLAS thread per core, which on a shared
# CPU (other jobs running) makes small LAPACK calls pathologically slow due to
# thread oversubscription.  Keep the thread counts modest; overridable by env.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.analysis import clustering, pca, plots, similarity  # noqa: E402
from src.utils.common import (environment_info, load_configs, now_iso,  # noqa: E402
                              save_json)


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
    p.add_argument("--out-dir", default=os.path.join("results", "05_geometry"),
                   help="artifact directory (default: %(default)s)")
    p.add_argument("--figures-dir", default=os.path.join("reports", "figures"),
                   help="figure directory (default: %(default)s)")
    p.add_argument("--fig-prefix", default="05_",
                   help="figure filename prefix (default: %(default)s)")
    p.add_argument("--layers", default="0,8,16,24,32,40,48,56,63",
                   help="layers for detailed geometry/neighbour tables, or 'all'")
    p.add_argument("--fig-layers", default="0,16,32,40,56,63",
                   help="layers for similarity heatmap figures, or 'all'")
    p.add_argument("--main-layer", default="auto",
                   help="layer used for the 'reference' view ('auto' = layer with "
                        "the best silhouette of a fresh k-means clustering; falls "
                        "back to max top-10 PCA variance share if undefined)")
    p.add_argument("--n-pca-components", type=int, default=10,
                   help="number of PCs reported per layer (default: %(default)s)")
    p.add_argument("--n-cluster-pcs", type=int, default=20,
                   help="PCA dimensions used for clustering (default: %(default)s)")
    p.add_argument("--k", type=int, default=10, help="fixed k for the main clustering")
    p.add_argument("--k-range", default="2-20", help="k scan range for elbow/silhouette")
    p.add_argument("--top-k-neighbors", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-figures", action="store_true")
    p.add_argument("--synthetic", action="store_true",
                   help="generate synthetic stage-2/3 npz files and run on them")
    p.add_argument("--synthetic-dir", default=None,
                   help="where to write synthetic inputs (default: <out-dir>/synthetic_inputs)")
    p.add_argument("--synthetic-emotions", type=int, default=171)
    p.add_argument("--synthetic-layers", type=int, default=64)
    p.add_argument("--synthetic-dim", type=int, default=5120)
    p.add_argument("--synthetic-families", type=int, default=12)
    p.add_argument("--force-synthetic", action="store_true",
                   help="regenerate synthetic inputs even if they exist")
    p.add_argument("--tag", default="", help="optional experiment id suffix / run label")
    p.add_argument("--quiet", action="store_true")
    return p


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def parse_layers(spec: str, n_layers: int) -> list[int]:
    spec = (spec or "").strip()
    if spec.lower() == "all":
        return list(range(n_layers))
    layers = sorted({int(x) for x in spec.split(",") if x.strip()})
    return [l for l in layers if 0 <= l < n_layers]


def fig_path(figures_dir: str, prefix: str, name: str) -> str:
    return os.path.join(figures_dir, f"{prefix}{name}.png")


class Reporter:
    """Tiny logging helper honouring ``--quiet``."""

    def __init__(self, quiet: bool = False):
        self.quiet = quiet
        self.t0 = time.time()

    def __call__(self, msg: str) -> None:
        if not self.quiet:
            print(f"[05_geometry +{time.time() - self.t0:6.1f}s] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Per-source analysis
# --------------------------------------------------------------------------- #

def analyse_source(
    source_name: str,
    vectors: np.ndarray,
    names: list[str],
    args,
    resp: Reporter,
    figures_dir: str,
    fig_prefix: str,
    do_figures: bool,
) -> dict:
    """Run the whole geometry pipeline for one source array [E, L, D]."""
    n_emotions, n_layers, dim = vectors.shape
    resp(f"[{source_name}] vectors {vectors.shape}")
    all_layers = list(range(n_layers))
    detail_layers = parse_layers(args.layers, n_layers)
    fig_layers = parse_layers(args.fig_layers, n_layers)

    # ---------------- cosine similarity stack ---------------- #
    sim_stack = similarity.cosine_similarity_stack(vectors)
    resp(f"[{source_name}] cosine stack {sim_stack.shape}")
    files: dict[str, str] = {}

    # ---------------- PCA per layer ---------------- #
    pca_by_layer = pca.pca_per_layer(vectors, n_components=args.n_pca_components)
    variance_summary = pca.pca_variance_summary(pca_by_layer, n_report=args.n_pca_components)

    # ---------------- fresh k-means per layer (also used to pick the main layer) ---------------- #
    # The main layer is selected by the *silhouette score of a fresh k-means
    # clustering* of the emotion cloud, which measures emotional structure
    # directly (unlike PCA variance concentration, which can be dominated by a
    # single global bias direction in early layers).
    layer_space: dict[int, dict] = {}
    for l in all_layers:
        z_l, _, _ = clustering.reduce_for_clustering(
            vectors[:, l, :], args.n_cluster_pcs, whiten=False)
        fit_l = clustering.kmeans_fit(z_l, args.k, seed=args.seed)
        layer_space[l] = {
            "z": z_l,
            "labels": fit_l["labels"],
            "inertia": float(fit_l["inertia"]),
            "silhouette": clustering.safe_silhouette(z_l, fit_l["labels"]),
        }
    fresh_sils = [layer_space[l]["silhouette"] for l in all_layers]
    finite_sils = [s for s in fresh_sils if np.isfinite(s)]
    if str(args.main_layer).lower() == "auto":
        if finite_sils:
            main_layer = int(all_layers[int(np.argmax(fresh_sils))])
            main_layer_selection = "max fresh k-means silhouette"
        else:  # degenerate data: fall back to PCA variance concentration
            main_layer = pca.most_structured_layer(variance_summary, metric="top10_cumulative")
            main_layer_selection = "fallback: max top-10 PCA variance share"
    else:
        main_layer = int(args.main_layer)
        main_layer_selection = "explicit --main-layer"
    main_layer = int(max(0, min(main_layer, n_layers - 1)))
    z_main = layer_space[main_layer]["z"]
    labels_main = layer_space[main_layer]["labels"]
    sil_main = layer_space[main_layer]["silhouette"]
    resp(f"[{source_name}] main layer = {main_layer} ({main_layer_selection}; "
         f"fresh silhouette {sil_main:.4f}, max over layers {np.nanmax(fresh_sils):.4f})")

    # ---------------- clustering scan at the main layer ---------------- #
    scan = clustering.k_scan(z_main, clustering.parse_k_range(args.k_range), seed=args.seed)
    best_k_sil = clustering.best_k(scan, "silhouette")
    elbow = clustering.elbow_k(scan)
    fit_main = {
        "labels": labels_main,
        "inertia": layer_space[main_layer]["inertia"],
        "k": int(args.k),
    }
    report_main = clustering.cluster_report(
        z_main, labels_main, names, k=args.k, silhouette=sil_main,
        inertia=fit_main["inertia"],
        extra={"layer": main_layer, "source": source_name,
               "space": f"top-{z_main.shape[1]} PCs", "seed": args.seed},
    )
    files["clusters_main"] = os.path.join(args.out_dir, f"clusters_{source_name}_layer{main_layer}_k{args.k}.json")
    save_json(report_main, files["clusters_main"])

    # k chosen by silhouette (if different from the fixed k)
    clusters_bestk = None
    if best_k_sil != args.k:
        fit_best = clustering.kmeans_fit(z_main, best_k_sil, seed=args.seed)
        sil_best = clustering.safe_silhouette(z_main, fit_best["labels"])
        clusters_bestk = clustering.cluster_report(
            z_main, fit_best["labels"], names, k=best_k_sil, silhouette=sil_best,
            inertia=fit_best["inertia"],
            extra={"layer": main_layer, "source": source_name,
                   "space": f"top-{z_main.shape[1]} PCs", "seed": args.seed,
                   "chosen_by": "max silhouette over k scan"},
        )
        files["clusters_bestk"] = os.path.join(
            args.out_dir, f"clusters_{source_name}_layer{main_layer}_bestk{best_k_sil}.json")
        save_json(clusters_bestk, files["clusters_bestk"])

    # silhouette of the main-layer labelling re-evaluated in every layer's PCA
    # space + agreement (ARI) of the fresh per-layer clustering with it.
    from sklearn.metrics import adjusted_rand_score

    layer_clustering = []
    for l in all_layers:
        z_l = layer_space[l]["z"]
        layer_clustering.append({
            "layer": int(l),
            "silhouette_transfer": clustering.safe_silhouette(z_l, labels_main),
            "silhouette_fresh": layer_space[l]["silhouette"],
            "ari_vs_main_layer": float(adjusted_rand_score(labels_main, layer_space[l]["labels"])),
            "inertia_fresh": layer_space[l]["inertia"],
        })
    files["clustering_by_layer"] = os.path.join(args.out_dir, f"clustering_by_layer_{source_name}.csv")
    rows = [["layer", "silhouette_transfer", "silhouette_fresh", "ari_vs_main_layer", "inertia_fresh"]]
    for r in layer_clustering:
        rows.append([
            r["layer"],
            similarity.fmt(r["silhouette_transfer"], 6),
            similarity.fmt(r["silhouette_fresh"], 6),
            similarity.fmt(r["ari_vs_main_layer"], 6),
            similarity.fmt(r["inertia_fresh"], 4),
        ])
    similarity.write_csv(files["clustering_by_layer"], rows[1:], header=rows[0])

    # ---------------- vector artefacts: similarity / pca / clusters ---------------- #
    files["similarity_stack"] = os.path.join(args.out_dir, f"similarity_stack_{source_name}.npz")
    np.savez_compressed(
        files["similarity_stack"],
        sim=sim_stack,
        layers=np.arange(n_layers, dtype=np.int32),
        source=np.array([source_name]),
    )

    # nearest neighbours (long CSV)
    nn_rows: list[list] = []
    for l in detail_layers:
        nn_rows += similarity.neighbor_rows(sim_stack[l], names, f"layer_{l}", k=args.top_k_neighbors)
    mean_sim = similarity.mean_similarity_over_layers(sim_stack)
    nn_rows += similarity.neighbor_rows(mean_sim, names, "mean_all_layers", k=args.top_k_neighbors)
    files["neighbors"] = os.path.join(args.out_dir, f"nearest_neighbors_{source_name}.csv")
    similarity.write_csv(files["neighbors"], nn_rows,
                         header=["layer", "emotion", "rank", "neighbor", "cosine"])

    # layer statistics
    layer_stats = similarity.layer_statistics(vectors, names)
    for row in layer_stats:
        row["source"] = source_name
    files["layer_stats_csv"] = os.path.join(args.out_dir, f"layer_stats_{source_name}.csv")
    header = ["layer", "mean_pairwise_cosine", "std_pairwise_cosine", "mean_abs_cosine",
              "mean_norm", "std_norm", "median_norm", "participation_ratio",
              "effective_rank_entropy", "total_variance", "top1_variance_share",
              "max_abs_cosine"]
    rows = [[r["layer"]] + [similarity.fmt(r[k], 6) for k in header[1:]] for r in layer_stats]
    similarity.write_csv(files["layer_stats_csv"], rows, header=header)
    files["layer_stats_json"] = os.path.join(args.out_dir, f"layer_stats_{source_name}.json")
    save_json({"source": source_name, "layers": layer_stats}, files["layer_stats_json"])

    # PCA variance tables
    pca_summary = pca.pca_variance_summary(pca_by_layer, n_report=args.n_pca_components)
    files["pca_summary_csv"] = os.path.join(args.out_dir, f"pca_summary_{source_name}.csv")
    rows = pca.pca_summary_rows(pca_summary, args.n_pca_components)
    similarity.write_csv(files["pca_summary_csv"], rows[1:], header=rows[0])
    files["pca_variance_csv"] = os.path.join(args.out_dir, f"pca_variance_{source_name}.csv")
    rows = pca.pca_variance_rows(pca_summary, args.n_pca_components)
    similarity.write_csv(files["pca_variance_csv"], rows[1:], header=rows[0])
    files["pca_variance_json"] = os.path.join(args.out_dir, f"pca_variance_{source_name}.json")
    save_json({"source": source_name, "layers": pca_summary}, files["pca_variance_json"])

    # main-layer projection (PC1..N) + 3-D coords
    p_main = pca_by_layer[main_layer]
    coords_main = p_main["scores"][:, :args.n_pca_components]
    files["pca_projection"] = os.path.join(args.out_dir, f"pca_projection_{source_name}_layer{main_layer}.npz")
    np.savez(
        files["pca_projection"],
        coords=coords_main,
        components=p_main["components"],
        explained_variance_ratio=p_main["explained_variance_ratio"],
        names=np.array(names, dtype="U64"),
        layer=np.array([main_layer]),
        source=np.array([source_name]),
    )

    # 2-D embedding (t-SNE, UMAP if installed) + 3-D PCA
    x_main = vectors[:, main_layer, :]
    coords2d, embed_method, embed_info = clustering.embedding_2d(
        x_main, method="auto", seed=args.seed)
    files["embedding2d"] = os.path.join(
        args.out_dir, f"embedding2d_{source_name}_layer{main_layer}_{embed_method}.npz")
    np.savez(
        files["embedding2d"],
        coords=coords2d,
        method=np.array([embed_method]),
        info=np.array([str(embed_info)]),
        names=np.array(names, dtype="U64"),
        layer=np.array([main_layer]),
        source=np.array([source_name]),
        cluster_labels=labels_main,
    )

    # ---------------- family / synonym analysis ---------------- #
    families = similarity.infer_families(names)
    family_analysis = similarity.family_analysis_by_layer(sim_stack, names, families)
    files["family_csv"] = os.path.join(args.out_dir, f"family_stats_{source_name}.csv")
    rows = similarity.family_stats_rows(family_analysis)
    similarity.write_csv(files["family_csv"], rows[1:], header=rows[0])
    files["family_json"] = os.path.join(args.out_dir, f"family_analysis_{source_name}.json")
    save_json({
        "source": source_name,
        "families": families,
        "antonym_pairs": [list(p) for p in similarity.ANTONYM_PAIRS],
        "layers": [{k: v for k, v in r.items() if k != "families"} for r in family_analysis],
    }, files["family_json"])

    # tight synonym pairs: cosine per layer
    present = set(names)
    syn_pairs = [(a, b) for a, b in similarity.SYNONYM_PAIRS if a in present and b in present]
    index = {n: i for i, n in enumerate(names)}
    syn_mean_by_layer, rand_mean_by_layer = [], []
    syn_rows = []
    rng = np.random.default_rng(args.seed)
    n = len(names)
    rand_pairs = []
    for _ in range(max(1, len(syn_pairs))):
        a = int(rng.integers(n))
        b = int(rng.integers(n - 1))
        if b >= a:
            b += 1
        rand_pairs.append((a, b))
    for l in range(n_layers):
        vals = [float(sim_stack[l, index[a], index[b]]) for a, b in syn_pairs]
        syn_mean_by_layer.append(float(np.mean(vals)) if vals else float("nan"))
        rand_mean_by_layer.append(float(np.mean([float(sim_stack[l, a, b]) for a, b in rand_pairs])))
        for (a, b), v in zip(syn_pairs, vals):
            syn_rows.append([l, f"{a}|{b}", similarity.fmt(v, 6)])
    files["synonym_csv"] = os.path.join(args.out_dir, f"synonym_pairs_{source_name}.csv")
    similarity.write_csv(files["synonym_csv"], syn_rows, header=["layer", "pair", "cosine"])

    # ---------------- figures ---------------- #
    figs: list[str] = []
    if do_figures:
        # heatmaps at key layers + mean, ordered by the main-layer clustering
        order = plots.cluster_order(labels_main)
        for l in fig_layers:
            p = fig_path(figures_dir, fig_prefix,
                         f"similarity_heatmap_{source_name}_layer{l}")
            try:
                plots.plot_similarity_heatmap(
                    sim_stack[l], names, p, order=order,
                    title=f"{source_name} cosine similarity, layer {l}")
                figs.append(p)
            except Exception as exc:
                resp(f"  ! heatmap layer {l} failed: {exc}")
        p = fig_path(figures_dir, fig_prefix, f"similarity_heatmap_{source_name}_mean")
        try:
            plots.plot_similarity_heatmap(mean_sim, names, p, order=order,
                                          title=f"{source_name} cosine similarity, mean over layers")
            figs.append(p)
        except Exception as exc:
            resp(f"  ! mean heatmap failed: {exc}")

        # dendrogram / neighbour graph at the main layer
        p = fig_path(figures_dir, fig_prefix, f"dendrogram_{source_name}_layer{main_layer}")
        try:
            plots.plot_dendrogram(sim_stack[main_layer], names, p,
                                  title=f"{source_name}, layer {main_layer}")
            figs.append(p)
        except Exception as exc:
            resp(f"  ! dendrogram failed: {exc}")
        p = fig_path(figures_dir, fig_prefix, f"graph_{source_name}_layer{main_layer}")
        try:
            plots.plot_neighbor_graph(sim_stack[main_layer], names, p,
                                      title=f"{source_name} layer {main_layer}")
            figs.append(p)
        except Exception as exc:
            resp(f"  ! graph failed: {exc}")

        # PCA variance / layer stats / silhouette curves
        layers = [r["layer"] for r in pca_summary]
        p = fig_path(figures_dir, fig_prefix, f"pca_variance_{source_name}")
        try:
            plots.plot_layer_series(
                layers,
                {"PC1": [r["pc1_ratio"] for r in pca_summary],
                 "PC2": [r["pc2_ratio"] for r in pca_summary],
                 "PC3": [r["pc3_ratio"] for r in pca_summary],
                 "top-10 cumulative": [r["top10_cumulative"] for r in pca_summary]},
                p, title=f"{source_name}: variance concentration in the emotion cloud",
                ylabel="explained variance ratio")
            figs.append(p)
        except Exception as exc:
            resp(f"  ! pca variance figure failed: {exc}")

        p = fig_path(figures_dir, fig_prefix, f"layer_stats_{source_name}")
        try:
            plots.plot_metric_panels(
                [r["layer"] for r in layer_stats],
                [("mean pairwise cosine", {"raw": [r["mean_pairwise_cosine"] for r in layer_stats]},
                  "cosine"),
                 ("vector norm", {"mean": [r["mean_norm"] for r in layer_stats]}, "L2 norm"),
                 ("participation ratio", {"PR": [r["participation_ratio"] for r in layer_stats]},
                  "effective dim")],
                p, suptitle=f"{source_name}: layer-wise geometry",
                figsize=(13.0, 3.6))
            figs.append(p)
        except Exception as exc:
            resp(f"  ! layer stats figure failed: {exc}")

        p = fig_path(figures_dir, fig_prefix, f"layer_silhouette_{source_name}")
        try:
            plots.plot_layer_series(
                [r["layer"] for r in layer_clustering],
                {"fresh k-means (k=%d)" % args.k: [r["silhouette_fresh"] for r in layer_clustering],
                 "fixed main-layer labels": [r["silhouette_transfer"] for r in layer_clustering]},
                p, title=f"{source_name}: how emotionally structured is each layer?",
                ylabel="silhouette score")
            figs.append(p)
        except Exception as exc:
            resp(f"  ! silhouette figure failed: {exc}")

        p = fig_path(figures_dir, fig_prefix, f"ari_{source_name}")
        try:
            plots.plot_layer_series(
                [r["layer"] for r in layer_clustering],
                {"ARI vs main-layer clusters": [r["ari_vs_main_layer"] for r in layer_clustering]},
                p, title=f"{source_name}: cluster agreement across depth",
                ylabel="adjusted Rand index")
            figs.append(p)
        except Exception as exc:
            resp(f"  ! ARI figure failed: {exc}")

        # family analysis figures
        p = fig_path(figures_dir, fig_prefix, f"family_similarity_{source_name}")
        try:
            plots.plot_family_analysis(family_analysis, p,
                                       title=f"{source_name}: within- vs between-family cosine")
            figs.append(p)
        except Exception as exc:
            resp(f"  ! family figure failed: {exc}")
        p = fig_path(figures_dir, fig_prefix, f"family_purity_{source_name}")
        try:
            plots.plot_purity_curve(family_analysis, p,
                                    title=f"{source_name}: k-NN family purity by layer")
            figs.append(p)
        except Exception as exc:
            resp(f"  ! purity figure failed: {exc}")
        p = fig_path(figures_dir, fig_prefix, f"synonyms_{source_name}")
        try:
            plots.plot_layer_series(
                list(range(n_layers)),
                {"tight synonym pairs": syn_mean_by_layer,
                 "random pairs": rand_mean_by_layer},
                p, title=f"{source_name}: cosine of synonym pairs vs random pairs",
                ylabel="mean cosine")
            figs.append(p)
        except Exception as exc:
            resp(f"  ! synonym figure failed: {exc}")

        # 2-D / 3-D embeddings and k scan
        p = fig_path(figures_dir, fig_prefix, f"{embed_method}_{source_name}_layer{main_layer}")
        try:
            plots.plot_scatter2d(
                coords2d, names, p, labels=labels_main,
                title=f"{source_name}: {embed_method.upper()} of emotion vectors, layer {main_layer}\n"
                      f"colour = k-means(k={args.k}) cluster",
                xlabel=f"{embed_method} 1", ylabel=f"{embed_method} 2")
            figs.append(p)
        except Exception as exc:
            resp(f"  ! {embed_method} figure failed: {exc}")

        p = fig_path(figures_dir, fig_prefix, f"pca2d_{source_name}_layer{main_layer}")
        try:
            ev = p_main["explained_variance_ratio"]
            plots.plot_scatter2d(
                coords_main[:, :2], names, p, labels=labels_main,
                title=f"{source_name}: PC1-PC2, layer {main_layer} "
                      f"(EV {ev[0]:.1%} / {ev[1]:.1%})",
                xlabel="PC1", ylabel="PC2")
            figs.append(p)
        except Exception as exc:
            resp(f"  ! pca2d figure failed: {exc}")

        p = fig_path(figures_dir, fig_prefix, f"pca3d_{source_name}_layer{main_layer}")
        try:
            plots.plot_scatter3d(coords_main[:, :3], names, p, labels=labels_main,
                                 title=f"{source_name}: PC1-PC3, layer {main_layer}")
            figs.append(p)
        except Exception as exc:
            resp(f"  ! pca3d figure failed: {exc}")

        p = fig_path(figures_dir, fig_prefix, f"k_scan_{source_name}_layer{main_layer}")
        try:
            plots.plot_k_scan(scan, p,
                              title=f"{source_name}: k-means scan at layer {main_layer}",
                              chosen_k=args.k, elbow_k=elbow)
            figs.append(p)
        except Exception as exc:
            resp(f"  ! k scan figure failed: {exc}")

    # ---------------- summary ---------------- #
    mean_stats = {
        "mean_pairwise_cosine": float(np.mean([r["mean_pairwise_cosine"] for r in layer_stats])),
        "participation_ratio": float(np.mean([r["participation_ratio"] for r in layer_stats])),
    }
    most_structured = max(layer_clustering, key=lambda r: (r["silhouette_fresh"]
                                                           if np.isfinite(r["silhouette_fresh"]) else -1))
    summary = {
        "source": source_name,
        "shape": [int(n_emotions), int(n_layers), int(dim)],
        "main_layer": int(main_layer),
        "main_layer_selection": main_layer_selection,
        "detail_layers": detail_layers,
        "fig_layers": fig_layers,
        "clustering": {
            "k": int(args.k),
            "space": f"top-{z_main.shape[1]} PCs of layer {main_layer}",
            "silhouette": float(sil_main),
            "inertia": float(fit_main["inertia"]),
            "best_k_by_silhouette": int(best_k_sil),
            "elbow_k": int(elbow),
            "cluster_sizes": report_main["cluster_sizes"],
            "clusters": report_main["clusters"],
            "best_k_clusters": None if clusters_bestk is None else clusters_bestk["clusters"],
        },
        "layer_structure": {
            "mean_pairwise_cosine": mean_stats["mean_pairwise_cosine"],
            "participation_ratio": mean_stats["participation_ratio"],
            "most_structured_layer_by_fresh_silhouette": int(most_structured["layer"]),
            "best_fresh_silhouette": float(most_structured["silhouette_fresh"]),
            "max_top10_variance_share": max(r["top10_cumulative"] for r in pca_summary),
            "pca_most_structured_layer": int(main_layer),
        },
        "families": {
            "n_families": len(families),
            "within_minus_between_at_main_layer": float(
                family_analysis[main_layer]["within_minus_between"]),
            "purity_at_main_layer": float(family_analysis[main_layer]["neighbor_family_purity"]),
            "purity_mean": float(np.mean([r["neighbor_family_purity"] for r in family_analysis])),
            "antonym_mean_at_main_layer": float(family_analysis[main_layer]["antonym_mean"]),
            "random_pair_mean_at_main_layer": float(family_analysis[main_layer]["random_pair_mean"]),
        },
        "synonyms": {
            "n_pairs": len(syn_pairs),
            "mean_cosine_at_main_layer": float(syn_mean_by_layer[main_layer]),
            "random_baseline_at_main_layer": float(rand_mean_by_layer[main_layer]),
        },
        "embedding": {"method": embed_method, "info": embed_info},
        "artifact_files": files,
        "figures": figs,
    }
    return summary


# --------------------------------------------------------------------------- #
# Main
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

    # ---- inputs ---- #
    if args.synthetic:
        syn_dir = args.synthetic_dir or os.path.join(out_dir, "synthetic_inputs")
        syn_dir = similarity.project_path(syn_dir)
        meta_path = os.path.join(syn_dir, "synthetic_meta.json")
        if args.force_synthetic or not os.path.exists(meta_path):
            resp(f"generating synthetic inputs in {syn_dir} "
                 f"(E={args.synthetic_emotions}, L={args.synthetic_layers}, "
                 f"D={args.synthetic_dim})")
            paths = similarity.save_synthetic_artifacts(
                syn_dir, n_emotions=args.synthetic_emotions,
                n_layers=args.synthetic_layers, dim=args.synthetic_dim,
                n_families=args.synthetic_families, seed=args.seed)
        else:
            import json

            with open(meta_path, "r", encoding="utf-8") as f:
                paths = json.load(f)["paths"]
            resp(f"reusing synthetic inputs from {syn_dir}")
        artifacts = similarity.load_vector_artifacts(paths["vectors"], paths["debiased"])
        synthetic = True
        input_paths = [paths["vectors"], paths["debiased"]]
    else:
        artifacts = similarity.load_vector_artifacts(args.vectors, args.debiased)
        synthetic = False
        input_paths = artifacts["paths"]

    names = artifacts["names"]
    n_emotions, n_layers, dim = artifacts["n_emotions"], artifacts["n_layers"], artifacts["dim"]
    resp(f"loaded {n_emotions} emotions, {n_layers} layers, hidden size {dim}")
    resp(f"sources: {artifacts['source_names']}")

    experiment_id = "05_geometry" + (f"_{args.tag}" if args.tag else "")
    configs = load_configs()

    summaries: dict[str, dict] = {}
    all_figures: list[str] = []
    for source_name in artifacts["source_names"]:
        vectors = artifacts["sources"][source_name]
        summary = analyse_source(
            source_name, vectors, names, args, resp,
            figures_dir, args.fig_prefix, not args.skip_figures)
        summaries[source_name] = summary
        all_figures.extend(summary["figures"])

    # ---- write run metadata + summary ---- #
    summary_path = os.path.join(out_dir, "summary.json")
    save_json({
        "experiment_id": experiment_id,
        "synthetic": synthetic,
        "input_paths": input_paths,
        "uses_debias_artifact": not artifacts["meta"].get("no_debias_artifact", True),
        "started_at": started,
        "finished_at": now_iso(),
        "seed": args.seed,
        "names": names,
        "sources": {k: v for k, v in summaries.items()},
        "figures": all_figures,
    }, summary_path)

    meta = {
        "experiment_id": experiment_id,
        "started_at": started,
        "finished_at": now_iso(),
        "seed": args.seed,
        "synthetic": synthetic,
        "configs": {"model": configs.get("model"), "data": configs.get("data")},
        "config_snapshot": {
            "vectors": args.vectors, "debiased": args.debiased,
            "layers": args.layers, "fig_layers": args.fig_layers,
            "main_layer": args.main_layer, "n_pca_components": args.n_pca_components,
            "n_cluster_pcs": args.n_cluster_pcs, "k": args.k, "k_range": args.k_range,
            "top_k_neighbors": args.top_k_neighbors, "seed": args.seed,
            "synthetic": args.synthetic, "synthetic_params": {
                "emotions": args.synthetic_emotions, "layers": args.synthetic_layers,
                "dim": args.synthetic_dim, "families": args.synthetic_families,
            } if args.synthetic else None,
        },
        "inputs": {
            "paths": input_paths,
            "artifacts": artifacts.get("meta"),
            "shapes": {k: list(v.shape) for k, v in artifacts["sources"].items()},
        },
        "environment": environment_info(),
        "git_revision": environment_info().get("git_revision"),
    }
    save_json(meta, os.path.join(out_dir, "run_meta.json"))

    resp(f"wrote {summary_path}")
    for src, s in summaries.items():
        c = s["clustering"]
        ls = s["layer_structure"]
        fam = s["families"]
        resp(
            f"[{src}] main layer {s['main_layer']}, k={c['k']} silhouette={c['silhouette']:.3f} "
            f"(best k={c['best_k_by_silhouette']}, elbow k={c['elbow_k']}); "
            f"most structured layer {ls['most_structured_layer_by_fresh_silhouette']} "
            f"(silhouette {ls['best_fresh_silhouette']:.3f}); "
            f"within-between family cosine {fam['within_minus_between_at_main_layer']:+.4f}, "
            f"kNN purity {fam['purity_at_main_layer']:.3f}; "
            f"synonym cos {s['synonyms']['mean_cosine_at_main_layer']:.3f} "
            f"vs random {s['synonyms']['random_baseline_at_main_layer']:.3f}"
        )
    resp(f"figures: {len(all_figures)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

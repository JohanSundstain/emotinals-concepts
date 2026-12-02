"""Matplotlib plotting helpers for the geometry / logit-lens stages.

All figures are written to disk (Agg backend, no interactive display) and the
functions are defensive: a plotting failure must never crash a long analysis
run, so the scripts call these helpers inside ``try/except``.

Figure naming convention (see task scope): ``reports/figures/05_*.png`` for the
geometry stage and ``reports/figures/06_*.png`` for the logit-lens stage.
"""
from __future__ import annotations

import os
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DEFAULT_DPI = 150


def _makedirs(path: str) -> None:
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)


def savefig(fig, path: str, dpi: int = DEFAULT_DPI) -> str:
    """Save and close ``fig`` atomically (``.tmp`` then replace)."""
    _makedirs(path)
    fmt = os.path.splitext(path)[1].lstrip(".").lower() or "png"
    tmp = path + ".tmp"
    fig.tight_layout()
    fig.savefig(tmp, dpi=dpi, bbox_inches="tight", format=fmt)
    plt.close(fig)
    os.replace(tmp, path)
    return path


def _sparse_ticks(n: int, every: int | None = None) -> np.ndarray:
    if every is None:
        every = max(1, int(round(n / 25)))
    return np.arange(0, n, every)


def cluster_order(labels: np.ndarray) -> np.ndarray:
    """Ordering that groups equal labels together (for sorted heatmaps)."""
    labels = np.asarray(labels)
    return np.argsort(labels, kind="stable")


# --------------------------------------------------------------------------- #
# Similarity heatmaps / dendrogram / graph
# --------------------------------------------------------------------------- #

def plot_similarity_heatmap(
    sim: np.ndarray,
    names: Sequence[str],
    path: str,
    title: str = "cosine similarity",
    order: np.ndarray | None = None,
    boundary_labels: np.ndarray | None = None,
    figsize: tuple[float, float] = (14.0, 12.0),
    vmin: float = -1.0,
    vmax: float = 1.0,
) -> str:
    """Heatmap of an [E, E] cosine matrix with sparse emotion-name ticks."""
    sim = np.asarray(sim)
    n = sim.shape[0]
    if order is not None:
        sim = sim[np.ix_(order, order)]
        names = [names[i] for i in order]
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(sim, cmap="RdBu_r", vmin=vmin, vmax=vmax, interpolation="nearest")
    ticks = _sparse_ticks(n)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([str(names[i]) for i in ticks], rotation=90, fontsize=6)
    ax.set_yticklabels([str(names[i]) for i in ticks], fontsize=6)
    ax.set_title(title, fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="cosine")
    return savefig(fig, path)


def plot_dendrogram(
    sim: np.ndarray,
    names: Sequence[str],
    path: str,
    title: str = "hierarchical clustering",
    method: str = "average",
    figsize: tuple[float, float] = (16.0, 8.0),
    color_threshold: float | None = None,
) -> str:
    """Dendrogram from ``1 - cosine`` distances (scipy linkage)."""
    from scipy.cluster.hierarchy import dendrogram, linkage

    sim = np.asarray(sim, dtype=np.float64)
    dist = np.clip(1.0 - sim, 0.0, None)
    np.fill_diagonal(dist, 0.0)
    # scipy wants a condensed distance vector; symmetrise defensively.
    dist = (dist + dist.T) / 2.0
    iu = np.triu_indices(dist.shape[0], k=1)
    z = linkage(dist[iu], method=method)
    fig, ax = plt.subplots(figsize=figsize)
    dendrogram(
        z,
        labels=[str(n) for n in names],
        leaf_rotation=90,
        leaf_font_size=4.2,
        color_threshold=color_threshold,
        ax=ax,
    )
    ax.set_title(f"{title} (linkage={method}, distance=1-cosine)", fontsize=11)
    ax.set_ylabel("1 - cosine")
    return savefig(fig, path)


def plot_neighbor_graph(
    sim: np.ndarray,
    names: Sequence[str],
    path: str,
    k: int = 5,
    min_edge: float = 0.2,
    title: str = "emotion nearest-neighbour graph",
    figsize: tuple[float, float] = (18.0, 15.0),
    seed: int = 0,
) -> str:
    """Nearest-neighbour graph (spring layout) drawn with networkx + matplotlib.

    Each node is connected to its ``k`` most similar emotions.  Edges weaker
    than ``min_edge`` are dropped; if that leaves the graph empty (possible in
    early layers where all cosines are small), the candidates are kept anyway
    so the figure still shows the strongest local relations.
    """
    try:
        import networkx as nx
    except Exception:
        return ""
    sim = np.asarray(sim, dtype=np.float64)
    n = sim.shape[0]
    candidates: list[tuple[int, int, float]] = []
    for i in range(n):
        row = sim[i].copy()
        row[i] = -np.inf
        for j in np.argsort(-row)[:k]:
            candidates.append((i, int(j), float(row[j])))
    kept = [(i, j, w) for i, j, w in candidates if w >= min_edge]
    used_min_edge = min_edge
    if not kept:
        kept = candidates
        used_min_edge = float(min(w for _, _, w in candidates)) if candidates else 0.0

    g = nx.Graph()
    g.add_nodes_from(range(n))
    for i, j, w in kept:
        g.add_edge(i, j, weight=w)
    pos = nx.spring_layout(g, seed=seed, k=0.35, iterations=120, weight="weight")
    degrees = np.array([g.degree(i) for i in range(n)])
    edge_weights = np.array([g[u][v]["weight"] for u, v in g.edges()], dtype=np.float64)
    if len(edge_weights):
        span = max(1e-9, edge_weights.max() - edge_weights.min())
        norm_w = (edge_weights - edge_weights.min()) / span
        widths = 0.4 + 2.0 * norm_w
        alphas = 0.25 + 0.5 * norm_w
    else:
        widths = np.array([], dtype=np.float64)
        alphas = np.array([], dtype=np.float64)
    fig, ax = plt.subplots(figsize=figsize)
    for (u, v), w, a in zip(g.edges(), widths, alphas):
        x = [pos[u][0], pos[v][0]]
        y = [pos[u][1], pos[v][1]]
        ax.plot(x, y, color="tab:blue", linewidth=float(w), alpha=float(a), zorder=1)
    xs = [pos[i][0] for i in range(n)]
    ys = [pos[i][1] for i in range(n)]
    ax.scatter(xs, ys, s=12 + 8 * degrees, color="tab:orange", edgecolor="black",
               linewidth=0.3, zorder=2)
    if n <= 260:
        for i in range(n):
            ax.text(pos[i][0], pos[i][1], str(names[i]), fontsize=3.8,
                    ha="center", va="center", zorder=3, alpha=0.9)
    ax.set_title(f"{title} (k={k}, min cosine={used_min_edge:.2f})", fontsize=11)
    ax.axis("off")
    return savefig(fig, path)


# --------------------------------------------------------------------------- #
# Scatter / embeddings
# --------------------------------------------------------------------------- #

def _colors_for(labels: np.ndarray | None, values: np.ndarray | None, n: int):
    if labels is not None:
        labels = np.asarray(labels)
        uniq = {v: i for i, v in enumerate(sorted(set(labels.tolist())))}
        cat = np.array([uniq[v] for v in labels.tolist()])
        cmap = plt.get_cmap("tab20" if len(uniq) <= 20 else "hsv")
        return cat, cmap, "cluster"
    if values is not None:
        return np.asarray(values), plt.get_cmap("viridis"), "value"
    return np.arange(n), plt.get_cmap("tab20"), "index"


def plot_scatter2d(
    coords: np.ndarray,
    names: Sequence[str],
    path: str,
    title: str = "emotion embedding",
    labels: np.ndarray | None = None,
    values: np.ndarray | None = None,
    annotate: bool = True,
    figsize: tuple[float, float] = (16.0, 14.0),
    xlabel: str = "dim 1",
    ylabel: str = "dim 2",
) -> str:
    """2-D scatter with optional per-point labels and colouring."""
    coords = np.asarray(coords)
    n = coords.shape[0]
    colors, cmap, what = _colors_for(labels, values, n)
    fig, ax = plt.subplots(figsize=figsize)
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=colors, cmap=cmap, s=40,
                    edgecolor="black", linewidth=0.3, zorder=2)
    if annotate and n <= 400:
        for i in range(n):
            ax.annotate(str(names[i]), (coords[i, 0], coords[i, 1]),
                        fontsize=3.8, alpha=0.85,
                        xytext=(2, 2), textcoords="offset points")
    if labels is not None:
        handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap(i / max(1, len(set(labels.tolist())) - 1)),
                              markersize=7, label=str(c)) for i, c in
                   enumerate(sorted(set(labels.tolist())))]
        ax.legend(handles=handles, fontsize=6, loc="best", ncol=2, title="cluster")
    elif values is not None:
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02, label=what)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.2)
    return savefig(fig, path)


def plot_scatter3d(
    coords: np.ndarray,
    names: Sequence[str],
    path: str,
    title: str = "emotion embedding (3-D)",
    labels: np.ndarray | None = None,
    values: np.ndarray | None = None,
    annotate: bool = False,
    figsize: tuple[float, float] = (16.0, 13.0),
) -> str:
    """3-D scatter (PC1-PC3) of the emotion space."""
    coords = np.asarray(coords)
    n = coords.shape[0]
    colors, cmap, what = _colors_for(labels, values, n)
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2], c=colors, cmap=cmap,
                    s=35, edgecolor="black", linewidth=0.3, depthshade=True)
    if annotate and n <= 200:
        for i in range(n):
            ax.text(coords[i, 0], coords[i, 1], coords[i, 2], str(names[i]),
                    fontsize=3.5, alpha=0.8)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title(title, fontsize=11)
    if values is not None and labels is None:
        fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.05, label=what)
    return savefig(fig, path)


# --------------------------------------------------------------------------- #
# Layer curves / scans
# --------------------------------------------------------------------------- #

def plot_layer_series(
    layers: Sequence[int],
    series: dict[str, Sequence[float]],
    path: str,
    title: str = "",
    ylabel: str = "",
    xlabel: str = "layer (residual stream after block l)",
    figsize: tuple[float, float] = (11.0, 5.5),
    markers: bool = True,
    hline: float | None = None,
) -> str:
    """Line plot of one or more layer-indexed series."""
    fig, ax = plt.subplots(figsize=figsize)
    for name, values in series.items():
        vals = np.asarray(values, dtype=float)
        ax.plot(layers, vals, marker="o" if markers else None, markersize=3,
                linewidth=1.4, label=name)
    if hline is not None:
        ax.axhline(hline, color="grey", linestyle="--", linewidth=0.8)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.25)
    if len(series) > 1:
        ax.legend(fontsize=8)
    return savefig(fig, path)


def plot_metric_panels(
    layers: Sequence[int],
    panels: list[tuple[str, dict[str, Sequence[float]], str]],
    path: str,
    suptitle: str = "",
    figsize: tuple[float, float] = (14.0, 3.2),
) -> str:
    """Row of line-plot panels sharing the layer axis."""
    n = max(1, len(panels))
    fig, axes = plt.subplots(1, n, figsize=(figsize[0], figsize[1] * max(1.0, n / 3.0)),
                             sharex=True, squeeze=False)
    for ax, (title, series, ylabel) in zip(axes[0], panels):
        for name, vals in series.items():
            ax.plot(layers, np.asarray(vals, dtype=float), marker="o", markersize=2.5,
                    linewidth=1.3, label=name)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("layer", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.grid(alpha=0.25)
        if len(series) > 1:
            ax.legend(fontsize=7)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    return savefig(fig, path)


def plot_k_scan(scan: Sequence[dict], path: str, title: str = "k-means scan",
                chosen_k: int | None = None, elbow_k: int | None = None) -> str:
    """Inertia (elbow) and silhouette vs k, side by side."""
    ks = [r["k"] for r in scan]
    inertia = [r["inertia"] for r in scan]
    sil = [r["silhouette"] for r in scan]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))
    ax1.plot(ks, inertia, marker="o", markersize=3, color="tab:blue")
    ax1.set_xlabel("k")
    ax1.set_ylabel("inertia")
    ax1.set_title("elbow", fontsize=10)
    ax1.grid(alpha=0.25)
    ax2.plot(ks, sil, marker="o", markersize=3, color="tab:green")
    ax2.set_xlabel("k")
    ax2.set_ylabel("silhouette")
    ax2.set_title("silhouette", fontsize=10)
    ax2.grid(alpha=0.25)
    for ax in (ax1, ax2):
        if elbow_k is not None:
            ax.axvline(elbow_k, color="tab:orange", linestyle="--", linewidth=0.9, label="elbow k")
        if chosen_k is not None:
            ax.axvline(chosen_k, color="tab:red", linestyle=":", linewidth=0.9, label="chosen k")
    if chosen_k is not None or elbow_k is not None:
        ax2.legend(fontsize=7)
    fig.suptitle(title, fontsize=11)
    return savefig(fig, path)


def plot_family_analysis(analysis: Sequence[dict], path: str, title: str = "family similarity by layer") -> str:
    """Within/between-family, antonym and random-baseline cosines vs layer."""
    layers = [r["layer"] for r in analysis]
    series = {
        "within-family": [r["within_mean"] for r in analysis],
        "between-family": [r["between_mean"] for r in analysis],
        "antonym pairs": [r["antonym_mean"] for r in analysis],
        "random pairs": [r["random_pair_mean"] for r in analysis],
    }
    return plot_layer_series(layers, series, path, title=title, ylabel="mean cosine")


def plot_purity_curve(analysis: Sequence[dict], path: str, title: str = "nearest-neighbour family purity") -> str:
    layers = [r["layer"] for r in analysis]
    series = {"purity@k": [r["neighbor_family_purity"] for r in analysis]}
    return plot_layer_series(layers, series, path, title=title, ylabel="fraction of k-NN in same family")


# --------------------------------------------------------------------------- #
# Logit-lens specific plots
# --------------------------------------------------------------------------- #

def plot_matrix_heatmap(
    matrix: np.ndarray,
    row_names: Sequence[str],
    col_names: Sequence[str],
    path: str,
    title: str = "",
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    figsize: tuple[float, float] = (14.0, 8.0),
    xlabel: str = "",
    ylabel: str = "",
    colorbar_label: str = "",
) -> str:
    """Generic row x column heatmap (e.g. emotions x layers)."""
    matrix = np.asarray(matrix, dtype=np.float64)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto",
                   interpolation="nearest")
    tc = _sparse_ticks(len(col_names))
    tr = _sparse_ticks(len(row_names))
    ax.set_xticks(tc)
    ax.set_xticklabels([str(col_names[i]) for i in tc], fontsize=7, rotation=0)
    ax.set_yticks(tr)
    ax.set_yticklabels([str(row_names[i]) for i in tr], fontsize=6)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label=colorbar_label)
    return savefig(fig, path)


def plot_emotion_token_heatmap(
    cos: np.ndarray,
    row_names: Sequence[str],
    col_names: Sequence[str],
    path: str,
    title: str = "cosine(emotion vector, emotion-word token direction)",
    figsize: tuple[float, float] = (16.0, 14.0),
) -> str:
    """[E, E] heatmap between residual emotion vectors and token directions."""
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cos, cmap="RdBu_r", vmin=-1.0, vmax=1.0, interpolation="nearest")
    tr = _sparse_ticks(len(row_names))
    tc = _sparse_ticks(len(col_names))
    ax.set_yticks(tr)
    ax.set_yticklabels([str(row_names[i]) for i in tr], fontsize=5.5)
    ax.set_xticks(tc)
    ax.set_xticklabels([str(col_names[i]) for i in tc], fontsize=5.5, rotation=90)
    ax.set_title(title, fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="cosine")
    return savefig(fig, path)

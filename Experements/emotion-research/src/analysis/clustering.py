"""Clustering and low-dimensional embedding of the emotion space.

k-means (with an elbow / silhouette scan over k), t-SNE or UMAP when available,
and per-layer "how well do emotion clusters hold together" diagnostics using
the silhouette score.  All computations are CPU-only and deterministic given
the seed.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.analysis.similarity import fmt

DEFAULT_K_RANGE = (2, 20)


def parse_k_range(spec) -> list[int]:
    """Parse ``"2-20"`` / ``"2,4,6"`` / ``[2,3]`` into a list of ints."""
    if isinstance(spec, (list, tuple)):
        return [int(x) for x in spec]
    if spec is None:
        return list(range(DEFAULT_K_RANGE[0], DEFAULT_K_RANGE[1] + 1))
    if isinstance(spec, int):
        return [spec]
    text = str(spec).strip()
    if not text:
        return list(range(DEFAULT_K_RANGE[0], DEFAULT_K_RANGE[1] + 1))
    if "-" in text:
        lo, hi = text.split("-", 1)
        return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in text.split(",") if x.strip()]


def reduce_for_clustering(x: np.ndarray, n_components: int = 20, whiten: bool = False):
    """PCA-reduce [N, D] for clustering; returns ``(z, pca_model, explained)``.

    Clustering in the top principal subspace is more stable than in 5120 raw
    dimensions and matches the usual practice of clustering emotion vectors in
    a PCA basis.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    k = int(max(1, min(n_components, n - 1, x.shape[1])))
    model = PCA(n_components=k, whiten=whiten, random_state=0)
    z = model.fit_transform(x)
    return z.astype(np.float64), model, model.explained_variance_ratio_


def kmeans_fit(z: np.ndarray, k: int, seed: int = 0, n_init: int = 20) -> dict:
    """Fit k-means and return labels/inertia/centres."""
    k = int(max(2, min(k, z.shape[0] - 1)))
    km = KMeans(n_clusters=k, random_state=seed, n_init=n_init)
    labels = km.fit_predict(z)
    return {
        "labels": labels.astype(np.int32),
        "inertia": float(km.inertia_),
        "centers": km.cluster_centers_.astype(np.float64),
        "k": k,
    }


def safe_silhouette(z: np.ndarray, labels: np.ndarray) -> float:
    """Silhouette score, ``nan`` when undefined (e.g. a single cluster)."""
    labels = np.asarray(labels)
    n_labels = len(set(labels.tolist()))
    if n_labels < 2 or n_labels >= len(labels):
        return float("nan")
    try:
        return float(silhouette_score(z, labels))
    except Exception:
        return float("nan")


def k_scan(z: np.ndarray, k_range: Sequence[int] = DEFAULT_K_RANGE, seed: int = 0) -> list[dict]:
    """Elbow + silhouette scan over candidate cluster counts."""
    rows = []
    for k in k_range:
        if k >= z.shape[0]:
            continue
        fit = kmeans_fit(z, k, seed=seed)
        rows.append({
            "k": int(fit["k"]),
            "inertia": fit["inertia"],
            "silhouette": safe_silhouette(z, fit["labels"]),
        })
    return rows


def best_k(scan: Sequence[dict], method: str = "silhouette") -> int:
    """Pick k by max silhouette (default) or the elbow heuristic on inertia."""
    if not scan:
        return 2
    if method == "elbow":
        return elbow_k(scan)
    best, best_val = scan[0]["k"], -np.inf
    for row in scan:
        val = row["silhouette"]
        if np.isfinite(val) and val > best_val:
            best, best_val = row["k"], val
    return int(best)


def elbow_k(scan: Sequence[dict]) -> int:
    """Simple kneedle-ish elbow: point of max distance to the k-inertia chord."""
    ks = np.array([r["k"] for r in scan], dtype=np.float64)
    inertia = np.array([r["inertia"] for r in scan], dtype=np.float64)
    if len(ks) < 3:
        return int(ks[0]) if len(ks) else 2
    x = (ks - ks.min()) / max(1e-12, ks.max() - ks.min())
    y = (inertia - inertia.min()) / max(1e-12, inertia.max() - inertia.min())
    # Distance to the straight line from the first to the last point.
    x1, y1, x2, y2 = x[0], y[0], x[-1], y[-1]
    denom = np.hypot(y2 - y1, x2 - x1)
    dist = np.abs((y2 - y1) * x - (x2 - x1) * y + x2 * y1 - y2 * x1) / max(1e-12, denom)
    return int(ks[int(np.argmax(dist))])


def cluster_report(
    z: np.ndarray,
    labels: np.ndarray,
    names: Sequence[str],
    k: int | None = None,
    silhouette: float | None = None,
    inertia: float | None = None,
    extra: dict | None = None,
) -> dict:
    """Human-readable cluster assignment: cluster id -> sorted emotion names."""
    labels = np.asarray(labels)
    order = np.argsort(labels, kind="stable")
    clusters: dict[str, list[str]] = {}
    for i in order:
        clusters.setdefault(str(int(labels[i])), []).append(str(names[i]))
    sizes = {cid: len(members) for cid, members in clusters.items()}
    out = {
        "k": int(k if k is not None else labels.max() + 1),
        "silhouette": float(silhouette) if silhouette is not None else safe_silhouette(z, labels),
        "inertia": float(inertia) if inertia is not None else None,
        "cluster_sizes": sizes,
        "clusters": dict(sorted(clusters.items(), key=lambda kv: int(kv[0]))),
    }
    if extra:
        out.update(extra)
    return out


def embedding_2d(
    x: np.ndarray,
    method: str = "auto",
    seed: int = 0,
    n_pca_components: int = 30,
) -> tuple[np.ndarray, str, dict]:
    """2-D embedding of [N, D] points; returns ``(coords, method_used, info)``.

    ``method``: ``"auto"`` (UMAP if installed, else t-SNE), ``"umap"``,
    ``"tsne"`` or ``"pca"``.  High-dimensional input is first reduced with PCA
    for t-SNE/UMAP (standard practice for 5120-d vectors).
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    info: dict = {"requested": method, "n_points": int(n)}
    method = (method or "auto").lower()

    if method in ("auto", "umap"):
        try:
            import umap  # type: ignore

            k = int(max(2, min(n_pca_components, n - 1)))
            z = PCA(n_components=k, random_state=seed).fit_transform(x) if x.shape[1] > k else x
            reducer = umap.UMAP(n_components=2, random_state=seed, n_neighbors=15, min_dist=0.1)
            coords = reducer.fit_transform(z).astype(np.float64)
            info["method"] = "umap"
            info["pca_components"] = int(z.shape[1])
            return coords, "umap", info
        except Exception as exc:  # umap not installed / failed
            info["umap_error"] = f"{type(exc).__name__}: {exc}"
            if method == "umap":
                method = "auto"

    if method in ("auto", "tsne"):
        k = int(max(2, min(n_pca_components, n - 1)))
        z = PCA(n_components=k, random_state=seed).fit_transform(x) if x.shape[1] > k else x
        perp = float(min(30.0, max(5.0, (n - 1) / 3.0)))
        tsne = TSNE(
            n_components=2,
            perplexity=perp,
            learning_rate="auto",
            init="pca",
            random_state=seed,
            max_iter=1000,
        )
        coords = tsne.fit_transform(z).astype(np.float64)
        info.update({"method": "tsne", "pca_components": int(z.shape[1]), "perplexity": perp})
        return coords, "tsne", info

    # Fallback: PCA(2).
    k = int(min(2, n - 1, x.shape[1]))
    model = PCA(n_components=k, random_state=seed)
    coords = model.fit_transform(x)
    if k < 2:  # degenerate: pad
        coords = np.hstack([coords, np.zeros((n, 2 - k))])
    info.update({"method": "pca", "explained_variance_ratio": model.explained_variance_ratio_.tolist()})
    return coords.astype(np.float64), "pca", info


def silhouette_per_layer(
    vectors: np.ndarray,
    labels: np.ndarray,
    n_components: int = 20,
    seed: int = 0,
) -> list[dict]:
    """Silhouette of a *fixed* labelling evaluated in each layer's PCA space.

    Measures how consistently the emotion grouping of a reference layer is
    expressed across depth (higher = the grouping geometry persists).
    """
    n_emotions, n_layers, _ = vectors.shape
    rows = []
    for l in range(n_layers):
        z, _, _ = reduce_for_clustering(vectors[:, l, :], n_components, whiten=False)
        rows.append({
            "layer": int(l),
            "silhouette_transfer": safe_silhouette(z, labels),
        })
    return rows


def clustering_per_layer(
    vectors: np.ndarray,
    k: int = 10,
    n_components: int = 20,
    seed: int = 0,
    reference_labels: np.ndarray | None = None,
) -> list[dict]:
    """Fresh k-means per layer + agreement with a reference labelling (ARI)."""
    n_emotions, n_layers, _ = vectors.shape
    rows = []
    for l in range(n_layers):
        z, _, _ = reduce_for_clustering(vectors[:, l, :], n_components, whiten=False)
        fit = kmeans_fit(z, k, seed=seed)
        row = {
            "layer": int(l),
            "k": int(fit["k"]),
            "inertia": float(fit["inertia"]),
            "silhouette_fresh": safe_silhouette(z, fit["labels"]),
        }
        if reference_labels is not None:
            row["ari_vs_main_layer"] = float(adjusted_rand_score(reference_labels, fit["labels"]))
        rows.append(row)
    return rows


def clustering_rows(rows: Sequence[dict]) -> list[list]:
    """CSV rows for :func:`clustering_per_layer` output."""
    has_ref = any("ari_vs_main_layer" in r for r in rows)
    header = ["layer", "k", "inertia", "silhouette_fresh"]
    if has_ref:
        header.append("ari_vs_main_layer")
    out = [header]
    for r in rows:
        row = [r["layer"], r["k"], fmt(r["inertia"], 4), fmt(r["silhouette_fresh"], 6)]
        if has_ref:
            row.append(fmt(r.get("ari_vs_main_layer", float("nan")), 6))
        out.append(row)
    return out


def scan_rows(scan: Sequence[dict]) -> list[list]:
    return [["k", "inertia", "silhouette"]] + [
        [r["k"], fmt(r["inertia"], 4), fmt(r["silhouette"], 6)] for r in scan
    ]

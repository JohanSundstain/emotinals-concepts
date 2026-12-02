"""PCA of the emotion-vector cloud, per layer.

For every layer we treat the ``E`` emotion directions as points in the
``D``-dimensional residual stream and compute a full (thin) SVD.  With
``E=171`` this is cheap on CPU and gives exact explained-variance ratios.

The module also provides scalar summaries used to decide which layers are the
most "emotionally structured" (participation ratio, effective rank, variance
share of the first principal component).

Note on variance normalisation: the explained-variance ratios are computed
relative to the **total** variance of the layer (sum over all ``min(E, D)``
singular values), not only relative to the retained components.  Otherwise a
10-component PCA would trivially report ``top10_cumulative == 1.0``.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from src.analysis.similarity import participation_ratio, effective_rank_entropy, fmt


def pca_fit(x: np.ndarray, n_components: int | None = None) -> dict:
    """Thin-SVD PCA of ``x`` [N, D] (mean-centred internally).

    Returns
    -------
    dict with ``mean`` [D], ``components`` [k, D], ``singular_values`` [k],
    ``singular_values_full`` [min(N, D)], ``explained_variance`` [k],
    ``explained_variance_ratio`` [k] (relative to total variance),
    ``cumulative`` [k], ``scores`` [N, k], ``total_variance`` and
    ``n_components``.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"expected 2-D array [N, D], got {x.shape}")
    n, d = x.shape
    mean = x.mean(axis=0)
    xc = x - mean
    # Full thin SVD; k <= min(N, D).
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    full_var = (s ** 2) / max(1, n - 1)
    total = float(full_var.sum())
    k = min(n_components or len(s), len(s))
    s_k = s[:k]
    var = full_var[:k]
    ratio = var / total if total > 0 else np.full_like(var, np.nan)
    return {
        "mean": mean,
        "components": vt[:k],
        "singular_values": s_k,
        "singular_values_full": s,
        "explained_variance": var,
        "explained_variance_ratio": ratio,
        "cumulative": np.cumsum(ratio),
        "scores": (xc @ vt[:k].T).astype(np.float32),
        "n_components": int(k),
        "total_variance": total,
        "n_samples": int(n),
    }


def project(x: np.ndarray, pca: dict, n_components: int | None = None) -> np.ndarray:
    """Project ``x`` onto the first ``n_components`` principal axes."""
    k = n_components or pca["n_components"]
    xc = np.asarray(x, dtype=np.float64) - pca["mean"]
    return (xc @ pca["components"][:k].T).astype(np.float32)


def pca_per_layer(vectors: np.ndarray, n_components: int = 10) -> dict:
    """PCA for every layer of an [E, L, D] tensor -> ``{layer: pca_dict}``."""
    n_emotions, n_layers, _ = vectors.shape
    out = {}
    for l in range(n_layers):
        out[l] = pca_fit(vectors[:, l, :], n_components=n_components)
    return out


def pca_variance_summary(pca_by_layer: dict, n_report: int = 10) -> list[dict]:
    """Per-layer explained variance summary (PC1..PCn plus aggregates)."""
    rows = []
    for l in sorted(pca_by_layer):
        p = pca_by_layer[l]
        ratio = p["explained_variance_ratio"]
        n = min(n_report, len(ratio))
        sv_full = p.get("singular_values_full", p["singular_values"])
        rows.append({
            "layer": int(l),
            "n_components": int(p["n_components"]),
            "total_variance": float(p["total_variance"]),
            "pc1_ratio": float(ratio[0]) if len(ratio) else float("nan"),
            "pc2_ratio": float(ratio[1]) if len(ratio) > 1 else float("nan"),
            "pc3_ratio": float(ratio[2]) if len(ratio) > 2 else float("nan"),
            "top3_cumulative": float(p["cumulative"][2]) if len(ratio) > 2 else float("nan"),
            "top10_cumulative": float(p["cumulative"][9]) if len(ratio) > 9 else float(p["cumulative"][-1]),
            "participation_ratio": participation_ratio(sv_full),
            "effective_rank_entropy": effective_rank_entropy(sv_full),
            "explained_variance_ratio": [float(v) for v in ratio[:n]],
        })
    return rows


def pca_variance_rows(summary: Sequence[dict], n_report: int = 10) -> list[list]:
    """Long-format CSV rows: one row per (layer, PC)."""
    header = ["layer", "component", "explained_variance_ratio", "cumulative"]
    rows: list[list] = []
    for r in summary:
        cum = 0.0
        for i, ratio in enumerate(r["explained_variance_ratio"][:n_report]):
            cum += ratio
            rows.append([r["layer"], i + 1, fmt(ratio, 8), fmt(cum, 8)])
    return [header] + rows


def pca_summary_rows(summary: Sequence[dict], n_components: int = 10) -> list[list]:
    """Per-layer PCA summary CSV rows."""
    header = ["layer", "total_variance", "pc1_ratio", "pc2_ratio", "pc3_ratio",
              "top3_cumulative", "top10_cumulative", "participation_ratio",
              "effective_rank_entropy"]
    rows: list[list] = []
    for r in summary:
        rows.append([
            r["layer"],
            fmt(r["total_variance"], 4),
            fmt(r["pc1_ratio"], 6),
            fmt(r["pc2_ratio"], 6),
            fmt(r["pc3_ratio"], 6),
            fmt(r["top3_cumulative"], 6),
            fmt(r["top10_cumulative"], 6),
            fmt(r["participation_ratio"], 4),
            fmt(r["effective_rank_entropy"], 4),
        ])
    return [header] + rows


def most_structured_layer(variance_summary: Sequence[dict], metric: str = "top10_cumulative") -> int:
    """Layer maximising ``metric`` (default: variance share of the top 10 PCs)."""
    best_layer, best_val = 0, -np.inf
    for r in variance_summary:
        val = r.get(metric, float("nan"))
        if np.isfinite(val) and val > best_val:
            best_layer, best_val = int(r["layer"]), float(val)
    return best_layer

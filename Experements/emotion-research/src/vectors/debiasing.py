"""PCA-based removal of confound components from Emotion Vectors (Stage 3).

Following the original work: compute PCA of residual-stream activations on an
emotionally neutral corpus, keep the minimal number of components that explain
50% of the variance, and project the emotion vectors onto the orthogonal
complement of that subspace.
"""
from __future__ import annotations

import numpy as np


def pca_fit(X: np.ndarray, variance_threshold: float = 0.5, max_components: int | None = None,
            n_random: int = 256, seed: int = 0):
    """PCA on centred data X [N, D] via randomised SVD (fast for N << D).

    The explained-variance ratio is computed against the *exact* total variance,
    so a truncated randomised SVD is enough as long as the top ``n_random``
    components already explain the requested fraction.  Otherwise the number of
    requested components is doubled (up to the numerical rank) and finally a full
    SVD is used.

    Returns components [k, D] (orthonormal rows), explained_variance_ratio [k],
    cumulative [k], and the number of components k explaining >= threshold.
    """
    Xc = np.asarray(X - X.mean(axis=0, keepdims=True), dtype=np.float32)
    total_var = float(np.square(Xc, dtype=np.float64).sum())
    from sklearn.utils.extmath import randomized_svd

    rank = min(Xc.shape[0] - 1, Xc.shape[1])
    for k_try in (n_random, 2 * n_random, 4 * n_random):
        k_try = int(min(k_try, rank))
        _, S, Vt = randomized_svd(Xc, n_components=k_try, n_iter=4, random_state=seed)
        ev = (S.astype(np.float64) ** 2) / max(X.shape[0] - 1, 1)
        ratio = ev / max(total_var / max(X.shape[0] - 1, 1), 1e-12)
        cum = np.cumsum(ratio)
        if cum[-1] >= variance_threshold or k_try >= rank:
            k = int(np.searchsorted(cum, variance_threshold) + 1)
            if max_components is not None:
                k = min(k, max_components)
            k = max(1, min(k, len(cum)))
            return Vt[:k], ratio, cum, k
    # numerical fallback (should not normally happen)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    ev = (S.astype(np.float64) ** 2) / max(X.shape[0] - 1, 1)
    ratio = ev / max(total_var / max(X.shape[0] - 1, 1), 1e-12)
    cum = np.cumsum(ratio)
    k = int(np.searchsorted(cum, variance_threshold) + 1)
    k = max(1, min(k, len(cum)))
    return Vt[:k], ratio, cum, k


def project_out(vectors: np.ndarray, components: np.ndarray) -> np.ndarray:
    """Project vectors [..., D] onto the orthogonal complement of span(components)."""
    V = vectors
    proj = V @ components.T  # [..., k]
    return V - proj @ components


def debias_layer(V: np.ndarray, neutral_activations: np.ndarray,
                 variance_threshold: float = 0.5) -> dict:
    """Debias emotion vectors of one layer.

    V : [E, D] emotion vectors of that layer
    neutral_activations : [N, D] pooled activations of neutral texts
    """
    comps, ratio, cum, k = pca_fit(neutral_activations, variance_threshold)
    Vc = project_out(V, comps)
    before = np.linalg.norm(V, axis=1)
    after = np.linalg.norm(Vc, axis=1)
    cos = np.sum(V * Vc, axis=1) / np.maximum(before * after, 1e-12)
    return {
        "vectors": Vc.astype(np.float32),
        "vectors_raw": V.astype(np.float32),
        "components": comps.astype(np.float32),
        "n_components": int(k),
        "explained_variance_ratio": ratio.astype(np.float64),
        "cumulative_variance": cum.astype(np.float64),
        "total_explained": float(cum[k - 1]),
        "norm_before_mean": float(before.mean()),
        "norm_after_mean": float(after.mean()),
        "norm_retained_mean": float((after / np.maximum(before, 1e-12)).mean()),
        "cosine_raw_debiased_mean": float(cos.mean()),
    }


def similarity_matrix(V: np.ndarray) -> np.ndarray:
    Vn = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    return Vn @ Vn.T

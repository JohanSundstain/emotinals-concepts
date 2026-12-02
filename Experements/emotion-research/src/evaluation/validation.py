"""Stage 4: validation of emotion vectors on independent texts.

Two families of evidence:

A. Labeled corpus: for each text with a known target emotion e, compute the
   projection (cosine) of its pooled activation on every emotion vector.
   Metrics: top-1 accuracy among the candidate emotion set, top-k accuracy,
   rank percentile of the target emotion, AUC (one-vs-rest) per emotion,
   specificity (own-emotion projection minus mean of others).

B. Unlabeled corpus: for each vector, rank all texts by projection and export
   the top-50 for qualitative inspection.

Projections are cosine similarities between the pooled activation and the
emotion vector, optionally z-scored against the neutral corpus distribution.
"""
from __future__ import annotations

import numpy as np

# GoEmotions labels -> this project's 171 emotion names (only confident matches)
GOEMOTIONS_MAP = {
    "admiration": "awestruck",
    "amusement": "amused",
    "anger": "angry",
    "annoyance": "annoyed",
    "approval": "pleased",
    "caring": "compassionate",
    "disapproval": "disdainful",
    "disappointment": "dispirited",
    "disgust": "disgusted",
    "embarrassment": "embarrassed",
    "excitement": "excited",
    "fear": "afraid",
    "gratitude": "grateful",
    "grief": "grief-stricken",
    "joy": "happy",
    "love": "loving",
    "nervousness": "nervous",
    "optimism": "optimistic",
    "pride": "proud",
    "relief": "relieved",
    "remorse": "remorseful",
    "sadness": "sad",
    "surprise": "surprised",
}
# labels without a confident counterpart in the 171-emotion list
GOEMOTIONS_SKIPPED = ["confusion", "curiosity", "desire", "realization"]


def unit(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-12)


def projections(pooled: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Cosine projections of per-text activations onto emotion vectors.

    pooled  : [N, L, D]  per-text pooled activations (one layer-axis)
    vectors : [E, L, D]  emotion vectors (debias or raw)
    returns : [N, E, L]  cosine similarities
    """
    H = unit(pooled.astype(np.float64))       # [N, L, D]
    V = unit(vectors.astype(np.float64))      # [E, L, D]
    # einsum over D -> [N, E, L]
    return np.einsum("nld,eld->nel", H, V)


def neutral_stats(pooled_neutral: np.ndarray, vectors: np.ndarray) -> dict:
    """Mean/std of each (emotion, layer) projection over neutral texts."""
    P = projections(pooled_neutral, vectors)   # [N, E, L]
    return {"mean": P.mean(axis=0), "std": P.std(axis=0)}


def zscore_projections(P: np.ndarray, stats: dict) -> np.ndarray:
    return (P - stats["mean"][None, :, :]) / np.maximum(stats["std"][None, :, :], 1e-9)


def labelled_metrics(P: np.ndarray, labels, emotion_names, layer: int) -> dict:
    """Metrics for one layer from projections P [N, E, L] and per-text labels."""
    E = len(emotion_names)
    name_to_idx = {n: i for i, n in enumerate(emotion_names)}
    rows = []
    for i, lab in enumerate(labels):
        if not lab:
            continue
        tgt = [name_to_idx[t] for t in lab if t in name_to_idx]
        if not tgt:
            continue
        proj = P[i, :, layer]
        for t in tgt:
            others = np.delete(proj, t)
            rank = 1 + int((proj > proj[t]).sum())
            rows.append({
                "text_idx": i,
                "target": t,
                "target_name": emotion_names[t],
                "projection": float(proj[t]),
                "others_mean": float(others.mean()),
                "others_std": float(others.std()),
                "z_vs_others": float((proj[t] - others.mean()) / max(others.std(), 1e-12)),
                "rank": rank,
                "n": E,
            })
    if not rows:
        return {}
    ranks = np.asarray([r["rank"] for r in rows])
    zs = np.asarray([r["z_vs_others"] for r in rows])
    return {
        "layer": layer,
        "n_examples": len(rows),
        "top1_accuracy": float((ranks == 1).mean()),
        "top5_accuracy": float((ranks <= 5).mean()),
        "top10_accuracy": float((ranks <= 10).mean()),
        "mean_rank": float(ranks.mean()),
        "median_rank": float(np.median(ranks)),
        "chance_top1": 1.0 / E,
        "mean_z_vs_others": float(zs.mean()),
        "per_example": rows,
    }


def auc_per_emotion(P: np.ndarray, labels, emotion_names, layer: int,
                    candidates: list[str] | None = None) -> dict:
    """One-vs-rest AUC for each emotion that has labelled positives."""
    from sklearn.metrics import roc_auc_score

    name_to_idx = {n: i for i, n in enumerate(emotion_names)}
    names = candidates or list(emotion_names)
    out = {}
    for name in names:
        if name not in name_to_idx:
            continue
        e = name_to_idx[name]
        y = np.asarray([1 if name in (lab or []) else 0 for lab in labels])
        if y.sum() == 0 or y.sum() == len(y):
            continue
        s = P[:, e, layer]
        out[name] = float(roc_auc_score(y, s))
    return out


def top_texts(P: np.ndarray, texts, ids, emotion_names, layer: int, top_k: int = 50) -> dict:
    """For each emotion, the top_k texts by projection at one layer."""
    res = {}
    for e, name in enumerate(emotion_names):
        order = np.argsort(-P[:, e, layer])[:top_k]
        res[name] = [{"id": str(ids[i]), "score": float(P[i, e, layer]), "text": texts[i]}
                     for i in order]
    return res


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))

"""Emotion-vector construction from streamed activation sums (Stage 2).

Inputs : ``results/01_activations/partial/...`` (per-emotion sums and counts)
Outputs: ``results/02_vectors/emotion_vectors.npz``, ``meta.json``,
         ``layer_stats.json``, ``sensitivity_start_position.json``

The sums are produced by Stage 1 (either the streaming extractor or the older
group files).  Only the per-emotion sums — not the 205 200 individual stories —
are needed, so the whole construction fits in a few hundred MB and is
deterministic.
"""
from __future__ import annotations

import glob
import os

import numpy as np


class IncompleteActivations(RuntimeError):
    """Raised when the extraction artifacts do not cover the expected emotions."""


def _counts_from_file(z) -> tuple[np.ndarray, np.ndarray]:
    """Return (counts_start50, counts_start0) from a group file.

    Older files stored a single ``counts`` array for the primary start position
    and no ``counts_0``; for those we fall back to ``counts`` for both starts
    (stories shorter than 50 tokens are extremely rare in the audited dataset).
    """
    if "counts_50" in z.files:
        counts_50 = z["counts_50"]
    elif "counts" in z.files:
        counts_50 = z["counts"]
    else:
        raise IncompleteActivations("group file has no counts array")
    counts_0 = z["counts_0"] if "counts_0" in z.files else counts_50
    return np.asarray(counts_50, dtype=np.int64), np.asarray(counts_0, dtype=np.int64)


def load_partial_sums(partial_dirs, *, expected_emotions=None,
                      require_all: bool = True):
    """Merge per-group checkpoint files.

    Returns a dict with:
        ``emotion_names`` (sorted), ``sums_50``/``sums_0`` float64 [E, L, D],
        ``counts_50``/``counts_0`` int64 [E], ``layer_indices`` int32 [L],
        ``files`` (list of inputs) and ``n_groups``.

    Raises :class:`IncompleteActivations` when the group files are inconsistent
    or do not cover ``expected_emotions``.
    """
    dirs = list(partial_dirs)
    files: list[str] = []
    for d in dirs:
        if os.path.isdir(d):
            files.extend(sorted(glob.glob(os.path.join(d, "group_*.npz"))))
        elif os.path.isfile(d):
            files.append(d)
    # Ignore partial group checkpoints and archive copies.
    files = [f for f in files
             if ".partial." not in os.path.basename(f)
             and os.sep + "archive" + os.sep not in f]
    if not files:
        raise IncompleteActivations(
            f"no activation group checkpoints found in {dirs}; run Stage 1 first")

    names: list[str] = []
    sums_by_start: dict[int, list[np.ndarray]] = {}
    counts_by_start: dict[int, list[np.ndarray]] = {}
    layer_indices: np.ndarray | None = None
    used: list[str] = []
    for path in files:
        try:
            z = np.load(path, allow_pickle=True)
        except Exception as exc:  # noqa: BLE001
            raise IncompleteActivations(f"cannot read {path}: {exc}") from exc
        if "emotion_names" not in z.files:
            raise IncompleteActivations(f"{path}: missing emotion_names")
        group_names = [str(x) for x in z["emotion_names"]]
        if len(set(group_names)) != len(group_names):
            raise IncompleteActivations(f"{path}: duplicate emotions in group")
        if "layer_indices" in z.files:
            li = np.asarray(z["layer_indices"], dtype=np.int32)
            if layer_indices is None:
                layer_indices = li
            elif not np.array_equal(li, layer_indices):
                raise IncompleteActivations(
                    f"{path}: layer selection {li.tolist()} differs from "
                    f"{layer_indices.tolist()}")
        for key in z.files:
            if not key.startswith("sum_"):
                continue
            start = int(key.split("_")[1])
            arr = np.asarray(z[key], dtype=np.float64)
            if arr.shape[0] != len(group_names):
                raise IncompleteActivations(
                    f"{path}: {key} has {arr.shape[0]} rows for "
                    f"{len(group_names)} emotions")
            sums_by_start.setdefault(start, []).append(arr)
        counts_50, counts_0 = _counts_from_file(z)
        counts_by_start.setdefault(50, []).append(counts_50)
        counts_by_start.setdefault(0, []).append(counts_0)
        names.extend(group_names)
        used.append(path)

    if len(set(names)) != len(names):
        dupes = sorted({n for n in names if names.count(n) > 1})
        raise IncompleteActivations(
            f"emotion groups overlap (duplicate results): {dupes[:10]}")

    order = sorted(range(len(names)), key=lambda i: names[i])
    names_sorted = [names[i] for i in order]
    out = {"emotion_names": names_sorted, "files": used, "n_groups": len(files)}

    for start, arrays in sorted(sums_by_start.items(), reverse=True):
        merged = np.concatenate(arrays, axis=0)[order]
        out[f"sums_{start}"] = merged
    for start, arrays in sorted(counts_by_start.items(), reverse=True):
        out[f"counts_{start}"] = np.asarray(
            np.concatenate([np.asarray(a) for a in arrays], axis=0)[order],
            dtype=np.int64)
    out["layer_indices"] = (layer_indices if layer_indices is not None
                            else np.arange(next(iter(sums_by_start.values()))[0].shape[1],
                                           dtype=np.int32))

    if expected_emotions is not None and require_all:
        expected = set(expected_emotions)
        missing = sorted(expected - set(names_sorted))
        if missing:
            raise IncompleteActivations(
                f"activation extraction is incomplete: {len(missing)} emotions "
                f"missing (e.g. {missing[:10]}). Finish Stage 1 (or pass "
                f"--allow-partial for a deliberately partial analysis).")
    if "sums_50" in out:
        nonzero = out["counts_50"] > 0
        if not nonzero.any():
            raise IncompleteActivations("all emotion counts are zero")
    return out


def build_vectors(sums: np.ndarray, counts: np.ndarray, emotion_names):
    """mu_e,l = sum/count;  mu_l = mean_e mu_e,l;  v_e,l = mu_e,l - mu_l."""
    if sums.shape[0] != len(emotion_names):
        raise ValueError("sums and emotion_names length mismatch")
    counts_safe = np.maximum(np.asarray(counts, dtype=np.float64), 1.0)[:, None, None]
    means = np.asarray(sums, dtype=np.float64) / counts_safe
    global_mean = means.mean(axis=0)  # [L, D]
    vectors = means - global_mean[None, :, :]
    return means, global_mean, vectors


def layer_statistics(vectors, means, emotion_names):
    """Per-layer diagnostics: norms, mean pairwise cosine, participation ratio."""
    E, L, D = vectors.shape
    out = []
    for l in range(L):
        V = vectors[:, l, :]
        norms = np.linalg.norm(V, axis=1)
        Vn = V / np.maximum(norms[:, None], 1e-12)
        S = Vn @ Vn.T
        iu = np.triu_indices(E, k=1)
        pair = S[iu]
        # participation ratio of the covariance spectrum
        cov = V - V.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(cov, compute_uv=False)
        ev = sv ** 2
        pr = float((ev.sum() ** 2) / (np.sum(ev ** 2) + 1e-12))
        out.append({
            "layer": l,
            "mean_vector_norm": float(norms.mean()),
            "std_vector_norm": float(norms.std()),
            "mean_pairwise_cosine": float(pair.mean()),
            "std_pairwise_cosine": float(pair.std()),
            "participation_ratio": pr,
            "mean_activation_norm": float(np.linalg.norm(means[:, l, :], axis=1).mean()),
        })
    return out


def compare_start_positions(vectors_50, vectors_0, emotion_names):
    """Sensitivity of emotion vectors to the pooling start position."""
    if vectors_50.shape != vectors_0.shape:
        raise ValueError("vector shapes differ between pooling starts")
    E, L, D = vectors_50.shape
    per_layer = []
    for l in range(L):
        a = vectors_50[:, l, :]
        b = vectors_0[:, l, :]
        an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
        cos = (an * bn).sum(axis=1)  # cosine per emotion
        # cosine-similarity-matrix agreement (upper triangle)
        Sa, Sb = an @ an.T, bn @ bn.T
        iu = np.triu_indices(E, k=1)
        r = float(np.corrcoef(Sa[iu], Sb[iu])[0, 1])
        per_layer.append({
            "layer": l,
            "mean_cosine_between_vectors": float(cos.mean()),
            "min_cosine_between_vectors": float(cos.min()),
            "mean_cosine_similarity_matrix_corr": r,
        })
    return per_layer


__all__ = ["IncompleteActivations", "build_vectors", "compare_start_positions",
           "layer_statistics", "load_partial_sums"]

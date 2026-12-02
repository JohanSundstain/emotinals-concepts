"""Loading of emotion-vector artifacts and cosine-similarity geometry.

Artifact contract (see ``docs/INTERFACES.md``)
-----------------------------------------------
``results/02_vectors/emotion_vectors.npz``
    ``vectors``       float32 [E=171, L=64, D=5120]   v[e,l] = mu[e,l] - mu[l]
    ``emotion_means`` float32 [E, L, D]
    ``global_mean``   float32 [L, D]
    ``counts``        int32 [E]
    ``emotion_names`` str[E]
``results/03_debias/vectors_debiased.npz``
    same keys plus ``vectors_raw`` (the unprojected, mean-centred vectors).

``vectors[e, l]`` is a direction in the residual stream *after* transformer
block ``l`` (i.e. ``hidden_states[l+1]`` of HF, before the final RMSNorm).

This module is intentionally dependency-light (numpy + scipy) so the geometry
stage can run on CPU without loading the model.  It also contains the
synthetic-data generator used by the unit tests and by ``--synthetic`` demo
runs when the real extraction artifacts are not available yet.
"""
from __future__ import annotations

import csv
import json
import os
import re
from typing import Iterable, Sequence

import numpy as np

from src.utils.common import PROJECT_ROOT, load_configs, load_json, save_json

# --------------------------------------------------------------------------- #
# Paths / artifact discovery
# --------------------------------------------------------------------------- #

DEFAULT_VECTORS = os.path.join("results", "02_vectors", "emotion_vectors.npz")
DEFAULT_DEBIASED = os.path.join("results", "03_debias", "vectors_debiased.npz")
DEFAULT_EMOTION_NAMES = os.path.join("results", "01_activations", "emotion_names.json")


def project_path(rel: str) -> str:
    """Resolve a path relative to the project root (absolute paths pass through)."""
    if os.path.isabs(rel):
        return rel
    return os.path.normpath(os.path.join(PROJECT_ROOT, rel))


def _emotion_meta_candidates() -> list[str]:
    """Candidate locations of the source ``emotions.json`` (en + ru stems)."""
    cands: list[str] = []
    try:
        cfg = load_configs()
        p = cfg.get("data", {}).get("paths", {}).get("emotions_meta")
        if p:
            cands.append(p)
    except Exception:
        pass
    cands += [
        os.path.join(PROJECT_ROOT, "data", "emotions.json"),
        "/work/Dataset/emotion_dataset_generator/emotions.json",
        os.path.join("Dataset", "emotion_dataset_generator", "emotions.json"),
    ]
    return cands


def load_emotion_meta() -> list[dict]:
    """Load the 171-emotion metadata list (``{en, ru}``) if it can be found.

    Returns an empty list when unavailable (analysis must still work with the
    names stored in the vector artifact itself).
    """
    for path in _emotion_meta_candidates():
        path = project_path(path) if not os.path.isabs(path) else path
        if os.path.exists(path):
            try:
                data = load_json(path)
            except Exception:
                continue
            if isinstance(data, list) and data and isinstance(data[0], dict) and "en" in data[0]:
                return data
    return []


def emotion_meta_by_name() -> dict:
    """Map ``en`` name -> metadata dict (empty dict if metadata unavailable)."""
    return {row["en"]: row for row in load_emotion_meta()}


def _as_name_list(raw) -> list[str]:
    """Normalise a stored ``emotion_names`` array to a list of ``str``."""
    arr = np.asarray(raw)
    if arr.ndim != 1:
        raise ValueError(f"emotion_names must be 1-D, got shape {arr.shape}")
    out = []
    for x in arr.tolist():
        if isinstance(x, bytes):
            out.append(x.decode("utf-8"))
        else:
            out.append(str(x))
    return out


def _fallback_names(n_emotions: int) -> list[str]:
    """Recover emotion names when the npz does not carry them."""
    cands = [project_path(DEFAULT_EMOTION_NAMES)]
    meta = load_emotion_meta()
    if meta:
        cands.append([row["en"] for row in meta])  # type: ignore[arg-type]
    for cand in cands:
        if isinstance(cand, list):
            if len(cand) == n_emotions:
                return [str(x) for x in cand]
            continue
        if os.path.exists(cand):
            try:
                names = load_json(cand)
            except Exception:
                continue
            if isinstance(names, list) and len(names) == n_emotions:
                return [str(x) for x in names]
    return [f"emotion_{i:03d}" for i in range(n_emotions)]


def _npz_keys(path: str) -> list[str]:
    with np.load(path, allow_pickle=False) as z:
        return list(z.keys())


def _read_npz_arrays(path: str, wanted: Sequence[str]) -> dict:
    """Read only ``wanted`` keys from an ``.npz`` file (memory friendly).

    Falls back to ``allow_pickle=True`` when some array was stored as an object
    array (older artifacts may store ``emotion_names`` that way).
    """
    out = {}
    try:
        with np.load(path, allow_pickle=False) as z:
            keys = set(z.keys())
            for key in wanted:
                if key in keys:
                    arr = z[key]
                    # Copy out of the memmap-backed NpzFile before it is closed.
                    out[key] = np.array(arr)
        return out
    except ValueError:
        out = {}
        with np.load(path, allow_pickle=True) as z:
            keys = set(z.keys())
            for key in wanted:
                if key in keys:
                    out[key] = np.array(z[key], dtype=object)
        return out


def load_vector_artifacts(
    vectors_path: str | None = None,
    debiased_path: str | None = None,
    require: bool = True,
) -> dict:
    """Load emotion-vector artifacts into a single in-memory dict.

    Parameters
    ----------
    vectors_path
        ``results/02_vectors/emotion_vectors.npz`` (default).
    debiased_path
        ``results/03_debias/vectors_debiased.npz`` (default).  When present it
        takes precedence and provides two sources: ``"raw"`` (``vectors_raw``)
        and ``"debiased"`` (``vectors``).
    require
        Raise ``FileNotFoundError`` when no artifact exists; otherwise return
        an empty dict.

    Returns
    -------
    dict with keys ``names``, ``n_emotions``, ``n_layers``, ``dim``,
    ``sources`` (name -> float32 [E, L, D]), ``source_descriptions``,
    ``paths``, ``meta``.
    """
    vpath = project_path(vectors_path or DEFAULT_VECTORS)
    dpath = project_path(debiased_path or DEFAULT_DEBIASED)

    sources: dict[str, np.ndarray] = {}
    descriptions: dict[str, dict] = {}
    used_paths: list[str] = []
    meta: dict = {}

    if os.path.exists(dpath):
        keys = _npz_keys(dpath)
        wanted = [k for k in ("vectors", "vectors_raw", "emotion_names", "counts") if k in keys]
        arrays = _read_npz_arrays(dpath, wanted)
        if "vectors" not in arrays:
            raise KeyError(f"{dpath} has no 'vectors' array (keys: {keys})")
        if "vectors_raw" in arrays:
            sources["raw"] = arrays["vectors_raw"].astype(np.float32, copy=False)
            descriptions["raw"] = {"path": dpath, "key": "vectors_raw",
                                   "meaning": "mean-centred vectors before PCA debiasing"}
            sources["debiased"] = arrays["vectors"].astype(np.float32, copy=False)
            descriptions["debiased"] = {"path": dpath, "key": "vectors",
                                        "meaning": "emotion directions with top bias PCs removed"}
        else:
            sources["raw"] = arrays["vectors"].astype(np.float32, copy=False)
            descriptions["raw"] = {"path": dpath, "key": "vectors",
                                   "meaning": "mean-centred vectors (no raw/debiased split in file)"}
        names_raw = arrays.get("emotion_names")
        counts = arrays.get("counts")
        used_paths.append(dpath)
        meta["debiased_meta"] = _maybe_json(os.path.join(os.path.dirname(dpath), "meta.json"))
        meta["pca_info"] = _maybe_json(os.path.join(os.path.dirname(dpath), "pca_info.json"))
    elif os.path.exists(vpath):
        keys = _npz_keys(vpath)
        wanted = [k for k in ("vectors", "emotion_names", "counts") if k in keys]
        arrays = _read_npz_arrays(vpath, wanted)
        if "vectors" not in arrays:
            raise KeyError(f"{vpath} has no 'vectors' array (keys: {keys})")
        sources["raw"] = arrays["vectors"].astype(np.float32, copy=False)
        descriptions["raw"] = {"path": vpath, "key": "vectors",
                               "meaning": "mean-centred emotion vectors (stage 2)"}
        names_raw = arrays.get("emotion_names")
        counts = arrays.get("counts")
        used_paths.append(vpath)
        meta["vectors_meta"] = _maybe_json(os.path.join(os.path.dirname(vpath), "meta.json"))
    else:
        if require:
            raise FileNotFoundError(
                "no emotion-vector artifact found; looked for:\n  "
                f"{dpath}\n  {vpath}\n"
                "Run stages 2-3 first, or use --synthetic for a CPU demo."
            )
        return {}

    # Shapes must agree across sources.
    shapes = {k: tuple(v.shape) for k, v in sources.items()}
    if len(set(shapes.values())) != 1:
        raise ValueError(f"source arrays have different shapes: {shapes}")
    n_emotions, n_layers, dim = shapes["raw"]

    if names_raw is not None and len(names_raw) == n_emotions:
        names = _as_name_list(names_raw)
    else:
        names = _fallback_names(n_emotions)

    if counts is not None and len(counts) != n_emotions:
        counts = None

    forced = {"no_debias_artifact": not os.path.exists(dpath)}
    meta.update(forced)
    return {
        "names": names,
        "n_emotions": int(n_emotions),
        "n_layers": int(n_layers),
        "dim": int(dim),
        "sources": sources,
        "source_descriptions": descriptions,
        "source_names": list(sources.keys()),
        "paths": used_paths,
        "counts": counts,
        "meta": meta,
    }


def _maybe_json(path: str):
    try:
        if os.path.exists(path):
            return load_json(path)
    except Exception:
        pass
    return None


# --------------------------------------------------------------------------- #
# Synthetic artifacts (CPU demo + unit tests)
# --------------------------------------------------------------------------- #

SYNTHETIC_FAMILIES = [
    "fear", "anger", "joy", "sadness", "calm", "love",
    "pride", "shame", "surprise", "desire", "tired", "disgust",
]


def make_synthetic_vectors(
    n_emotions: int = 171,
    n_layers: int = 64,
    dim: int = 5120,
    n_families: int = 12,
    seed: int = 0,
) -> dict:
    """Generate a synthetic emotion-vector tensor with layer-dependent structure.

    Within-family similarity grows with depth and vector norms grow with depth,
    mimicking the qualitative trends reported for real residual streams.  Names
    have the form ``<family>_<idx>`` so that family structure can be recovered
    automatically by :func:`infer_families`.
    """
    rng = np.random.default_rng(seed)
    n_families = max(2, min(n_families, len(SYNTHETIC_FAMILIES)))
    families = SYNTHETIC_FAMILIES[:n_families]
    fam_index = np.arange(n_emotions) % n_families
    # Per-family consecutive names: fear_000, fear_001, ...
    counters = {f: 0 for f in families}
    names = []
    for i in range(n_emotions):
        fam = families[fam_index[i]]
        names.append(f"{fam}_{counters[fam]:03d}")
        counters[fam] += 1

    # Random unit-ish family centroids and per-emotion offsets.
    centroids = rng.normal(size=(n_families, dim)).astype(np.float64)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    offsets = rng.normal(size=(n_emotions, dim)).astype(np.float64)
    offsets /= np.linalg.norm(offsets, axis=1, keepdims=True)

    vectors = np.empty((n_emotions, n_layers, dim), dtype=np.float32)
    for l in range(n_layers):
        # 0 early -> 1 late family-signal strength, with smooth transition.
        alpha = 1.0 / (1.0 + np.exp(-(l - 0.55 * n_layers) / max(1.0, 0.12 * n_layers)))
        noise = rng.normal(size=(n_emotions, dim)) * (0.45 * (1.0 - alpha))
        v = (
            alpha * centroids[fam_index]
            + (0.75 - 0.45 * alpha) * offsets
            + noise
        )
        # Layer-dependent norm (~10 early, ~35 late).
        target_norm = 10.0 + 25.0 * alpha
        v *= (target_norm / np.linalg.norm(v, axis=1, keepdims=True))
        vectors[:, l, :] = v.astype(np.float32)

    # Shared (global) mean per layer, added back to obtain emotion means.
    global_mean = rng.normal(size=(n_layers, dim)).astype(np.float32) * 5.0
    emotion_means = vectors + global_mean[None, :, :]

    # A low-rank "bias" component that the debiasing stage is expected to
    # remove; raw vectors keep it, debiased vectors do not.
    rank = 3
    bias_dirs = rng.normal(size=(n_layers, rank, dim)).astype(np.float64)
    bias_dirs /= np.linalg.norm(bias_dirs, axis=2, keepdims=True)
    coef = rng.normal(size=(n_emotions, n_layers, rank)) * 8.0
    bias = np.einsum("elr,lrd->eld", coef, bias_dirs)
    raw = vectors.astype(np.float64) + bias
    # Project the bias subspace out (orthonormal directions per layer).
    proj = np.einsum("eld,lrd->elr", raw, bias_dirs)
    debiased = raw - np.einsum("elr,lrd->eld", proj, bias_dirs)

    counts = rng.integers(90, 121, size=n_emotions).astype(np.int32)
    return {
        "names": names,
        "vectors": vectors.astype(np.float32),
        "vectors_raw": raw.astype(np.float32),
        "vectors_debiased": debiased.astype(np.float32),
        "emotion_means": emotion_means.astype(np.float32),
        "global_mean": global_mean,
        "counts": counts,
    }


def save_synthetic_artifacts(
    out_dir: str,
    n_emotions: int = 171,
    n_layers: int = 64,
    dim: int = 5120,
    n_families: int = 12,
    seed: int = 0,
) -> dict:
    """Write synthetic stage-2/stage-3 npz files and return their paths.

    The files mimic ``results/02_vectors/emotion_vectors.npz`` and
    ``results/03_debias/vectors_debiased.npz`` exactly enough for the analysis
    code to consume them unchanged.
    """
    os.makedirs(out_dir, exist_ok=True)
    synth = make_synthetic_vectors(n_emotions, n_layers, dim, n_families, seed)
    names = np.array(synth["names"], dtype="U64")
    counts = synth["counts"]
    vectors_path = os.path.join(out_dir, "emotion_vectors.npz")
    debiased_path = os.path.join(out_dir, "vectors_debiased.npz")
    np.savez(
        vectors_path,
        vectors=synth["vectors"],
        emotion_means=synth["emotion_means"],
        global_mean=synth["global_mean"],
        counts=counts,
        emotion_names=names,
    )
    np.savez(
        debiased_path,
        vectors=synth["vectors_debiased"],
        vectors_raw=synth["vectors_raw"],
        emotion_means=synth["emotion_means"],
        global_mean=synth["global_mean"],
        counts=counts,
        emotion_names=names,
    )
    meta = {
        "synthetic": True,
        "generator": "src.analysis.similarity.save_synthetic_artifacts",
        "n_emotions": n_emotions,
        "n_layers": n_layers,
        "dim": dim,
        "n_families": n_families,
        "seed": seed,
        "paths": {"vectors": vectors_path, "debiased": debiased_path},
    }
    save_json(meta, os.path.join(out_dir, "synthetic_meta.json"))
    return {"vectors": vectors_path, "debiased": debiased_path, "meta": meta}


# --------------------------------------------------------------------------- #
# Numeric helpers
# --------------------------------------------------------------------------- #

def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalisation; zero vectors stay zero."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norms, eps)


def cosine_similarity_matrix(vectors_l: np.ndarray) -> np.ndarray:
    """Cosine similarity matrix ``S[i, j]`` for ``vectors_l`` [E, D]."""
    unit = l2_normalize(vectors_l)
    sim = unit @ unit.T
    np.fill_diagonal(sim, 1.0)
    return sim.astype(np.float32)


def cosine_similarity_stack(vectors: np.ndarray) -> np.ndarray:
    """Cosine matrices for every layer: [E, L, D] -> [L, E, E] float32."""
    if vectors.ndim != 3:
        raise ValueError(f"expected [E, L, D] vectors, got {vectors.shape}")
    n_emotions, n_layers, _ = vectors.shape
    out = np.empty((n_layers, n_emotions, n_emotions), dtype=np.float32)
    for l in range(n_layers):
        out[l] = cosine_similarity_matrix(vectors[:, l, :])
    return out


def mean_pairwise_cosine(sim: np.ndarray, include_abs: bool = False) -> dict:
    """Mean cosine over strict upper-triangle pairs of a symmetric ``sim``."""
    n = sim.shape[0]
    iu = np.triu_indices(n, k=1)
    vals = sim[iu].astype(np.float64)
    out = {"mean": float(vals.mean()) if vals.size else float("nan"),
           "std": float(vals.std()) if vals.size else float("nan"),
           "n_pairs": int(vals.size)}
    if include_abs:
        out["mean_abs"] = float(np.abs(vals).mean()) if vals.size else float("nan")
    return out


def participation_ratio(singular_values: np.ndarray) -> float:
    """Participation ratio (a.k.a. effective rank) of a spectrum.

    ``PR = (sum s_i^2)^2 / sum s_i^4``; equals 1 for a rank-1 spectrum and the
    number of equal components for a flat spectrum.
    """
    s = np.asarray(singular_values, dtype=np.float64)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return float("nan")
    sq = s ** 2
    denom = float(np.sum(sq ** 2))
    if denom <= 0:
        return float("nan")
    return float((np.sum(sq) ** 2) / denom)


def layer_statistics(vectors: np.ndarray, names: Sequence[str] | None = None) -> list[dict]:
    """Per-layer geometry summary of an [E, L, D] emotion-vector tensor.

    Reported quantities
    -------------------
    * ``mean_pairwise_cosine`` / ``std_pairwise_cosine`` -- how similar the
      emotion directions are to each other on average.
    * ``mean_norm`` / ``std_norm`` -- norms of the vectors (scale of the
      emotion-specific component of the residual stream).
    * ``participation_ratio`` / ``effective_rank`` -- effective dimensionality
      of the emotion cloud from the singular-value spectrum.
    * ``total_variance`` -- trace of the covariance (sum of squared singular
      values / (E-1)).
    * ``max_abs_cosine`` -- strongest (anti-)alignment between two emotions,
      excluding self pairs.
    """
    n_emotions, n_layers, _ = vectors.shape
    rows: list[dict] = []
    for l in range(n_layers):
        x = vectors[:, l, :].astype(np.float64)
        x = x - x.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(x, axis=1)
        sim = cosine_similarity_matrix(x.astype(np.float32))
        stats = mean_pairwise_cosine(sim, include_abs=True)
        sv = np.linalg.svd(x, compute_uv=False)
        total_var = float(np.sum(sv ** 2) / max(1, n_emotions - 1))
        iu = np.triu_indices(n_emotions, k=1)
        abs_vals = np.abs(sim[iu])
        row = {
            "layer": int(l),
            "n_emotions": int(n_emotions),
            "mean_pairwise_cosine": stats["mean"],
            "std_pairwise_cosine": stats["std"],
            "mean_abs_cosine": stats["mean_abs"],
            "mean_norm": float(norms.mean()),
            "std_norm": float(norms.std()),
            "median_norm": float(np.median(norms)),
            "participation_ratio": participation_ratio(sv),
            "effective_rank_entropy": effective_rank_entropy(sv),
            "total_variance": total_var,
            "top_singular": float(sv[0]) if sv.size else float("nan"),
            "top1_variance_share": float((sv[0] ** 2) / max(1e-12, np.sum(sv ** 2))) if sv.size else float("nan"),
            "max_abs_cosine": float(abs_vals.max()) if abs_vals.size else float("nan"),
        }
        rows.append(row)
    return rows


def effective_rank_entropy(singular_values: np.ndarray) -> float:
    """Effective rank from the entropy of the normalised singular-value spectrum."""
    s = np.asarray(singular_values, dtype=np.float64)
    s = s[np.isfinite(s) & (s > 0)]
    if s.size == 0:
        return float("nan")
    p = (s ** 2) / np.sum(s ** 2)
    p = p[p > 0]
    ent = -np.sum(p * np.log(p))
    return float(np.exp(ent))


# --------------------------------------------------------------------------- #
# Nearest neighbours
# --------------------------------------------------------------------------- #

def top_k_neighbors(
    sim_l: np.ndarray,
    names: Sequence[str],
    k: int = 10,
    exclude_self: bool = True,
) -> list[dict]:
    """Top-k most cosine-similar emotions for every emotion at one layer."""
    n = sim_l.shape[0]
    k = min(k, n - 1 if exclude_self else n)
    out: list[dict] = []
    for i, name in enumerate(names):
        row = sim_l[i].astype(np.float64).copy()
        if exclude_self:
            row[i] = -np.inf
        order = np.argsort(-row)[:k]
        out.append({
            "emotion": str(name),
            "neighbors": [
                {"rank": int(r + 1), "neighbor": str(names[j]), "cosine": float(row[j]) if np.isfinite(row[j]) else None}
                for r, j in enumerate(order)
            ],
        })
    return out


def neighbor_rows(
    sim_l: np.ndarray,
    names: Sequence[str],
    layer_label: str,
    k: int = 10,
) -> list[list]:
    """Long-format rows for ``nearest_neighbors.csv``."""
    rows: list[list] = []
    for item in top_k_neighbors(sim_l, names, k=k):
        for nb in item["neighbors"]:
            rows.append([
                layer_label,
                item["emotion"],
                nb["rank"],
                nb["neighbor"],
                "" if nb["cosine"] is None else f"{nb['cosine']:.6f}",
            ])
    return rows


def mean_similarity_over_layers(sim_stack: np.ndarray, layers: Sequence[int] | None = None) -> np.ndarray:
    """Average cosine matrix over ``layers`` (all layers when omitted)."""
    if layers is None:
        return sim_stack.mean(axis=0)
    return sim_stack[list(layers)].mean(axis=0)


# --------------------------------------------------------------------------- #
# Emotion families / synonym groups
# --------------------------------------------------------------------------- #
# Curated near-synonym and family groups over the 171-emotion list.  Groups are
# used to check whether semantically close emotions are also geometrically
# close in the residual stream (the paper's qualitative claim).  Membership may
# overlap: pairs are counted as "within" if they share at least one family.

EMOTION_FAMILIES: dict[str, list[str]] = {
    "fear": [
        "afraid", "scared", "frightened", "terrified", "panicked", "alarmed",
        "horrified", "unnerved", "rattled", "shaken", "anxious", "nervous",
        "worried", "uneasy", "tense", "on edge", "paranoid", "stressed",
        "troubled", "unsettled", "disturbed", "overwhelmed", "trapped",
        "alert", "vigilant", "hysterical",
    ],
    "anger": [
        "angry", "mad", "furious", "irate", "enraged", "outraged", "indignant",
        "exasperated", "frustrated", "annoyed", "irritated", "grumpy", "bitter",
        "sullen", "resentful", "hostile", "spiteful", "scornful",
        "contemptuous", "disdainful", "hateful", "vengeful", "vindictive",
        "offended", "insulted", "bitter",
    ],
    "joy": [
        "happy", "joyful", "cheerful", "delighted", "pleased", "blissful",
        "elated", "ecstatic", "euphoric", "jubilant", "thrilled", "exuberant",
        "enthusiastic", "excited", "amused", "playful", "vibrant", "content",
        "satisfied", "fulfilled", "triumphant", "inspired", "energized",
    ],
    "sadness": [
        "sad", "unhappy", "miserable", "melancholy", "gloomy", "depressed",
        "dispirited", "heartbroken", "grief-stricken", "hurt", "lonely",
        "tormented", "worthless", "regretful", "remorseful", "sorry", "droopy",
        "resigned", "nostalgic",
    ],
    "calm": [
        "calm", "peaceful", "serene", "relaxed", "at ease", "safe", "content",
        "patient", "reflective", "resigned", "fulfilled", "grateful", "thankful",
    ],
    "love": [
        "loving", "compassionate", "empathetic", "sympathetic", "kind",
        "grateful", "thankful", "sentimental", "infatuated", "dependent",
        "aroused", "hopeful",
    ],
    "pride": [
        "proud", "triumphant", "self-confident", "smug", "valiant", "obstinate",
        "stubborn", "defiant", "invigorated", "stimulated", "eager",
    ],
    "shame": [
        "ashamed", "embarrassed", "guilty", "humiliated", "mortified",
        "self-conscious", "self-critical", "offended", "insulted", "worthless",
        "remorseful", "regretful",
    ],
    "surprise": [
        "surprised", "astonished", "amazed", "shocked", "awestruck",
        "dumbstruck", "bewildered", "mystified", "perplexed", "puzzled",
        "disoriented",
    ],
    "desire": [
        "eager", "energized", "invigorated", "stimulated", "aroused", "greedy",
        "envious", "jealous", "hopeful", "hope", "optimistic", "excited",
    ],
    "tired": [
        "tired", "sleepy", "weary", "worn out", "sluggish", "lazy", "listless",
        "bored", "indifferent", "droopy", "stuck",
    ],
    "disgust": [
        "disgusted", "contemptuous", "disdainful", "scornful", "hateful",
        "skeptical", "suspicious", "disturbed", "distressed",
    ],
}

# Common antonym pairs (both names present in the 171-emotion list) used as a
# sanity check that the geometry separates opposite emotions.
ANTONYM_PAIRS: list[tuple[str, str]] = [
    ("afraid", "safe"),
    ("happy", "sad"),
    ("calm", "angry"),
    ("loving", "hateful"),
    ("proud", "ashamed"),
    ("hopeful", "desperate"),
    ("relaxed", "tense"),
    ("joyful", "miserable"),
    ("pleased", "annoyed"),
    ("content", "disgusted"),
    ("self-confident", "self-conscious"),
    ("peaceful", "stressed"),
    ("delighted", "upset"),
    ("grateful", "resentful"),
    ("calm", "furious"),
    ("comfortable", "uneasy"),
]


# Tight near-synonym pairs (the "afraid / scared / frightened" sanity check from
# the task).  Mean cosine of these pairs is compared with random-pair cosine at
# every layer to see whether synonyms really cluster in the residual stream.
SYNONYM_PAIRS: list[tuple[str, str]] = [
    ("afraid", "scared"), ("afraid", "frightened"), ("afraid", "terrified"),
    ("scared", "frightened"), ("scared", "terrified"), ("frightened", "terrified"),
    ("happy", "joyful"), ("happy", "cheerful"), ("joyful", "cheerful"),
    ("sad", "unhappy"), ("sad", "miserable"), ("unhappy", "miserable"),
    ("angry", "mad"), ("angry", "furious"), ("mad", "furious"),
    ("calm", "peaceful"), ("calm", "serene"), ("peaceful", "serene"),
    ("ashamed", "embarrassed"), ("ashamed", "mortified"), ("embarrassed", "humiliated"),
    ("anxious", "nervous"), ("anxious", "worried"), ("nervous", "worried"),
    ("tired", "weary"), ("tired", "sleepy"), ("weary", "worn out"),
    ("proud", "triumphant"), ("loving", "compassionate"), ("grateful", "thankful"),
]


def infer_families(names: Sequence[str]) -> dict[str, list[str]]:
    """Infer emotion families for ``names``.

    * synthetic names ``<family>_<idx>`` -> family = prefix;
    * otherwise the curated :data:`EMOTION_FAMILIES`, restricted to names that
      are actually present and dropping singleton groups.
    """
    names = [str(n) for n in names]
    if names and all(re.fullmatch(r"[a-z]+_\d+", n) for n in names):
        families: dict[str, list[str]] = {}
        for n in names:
            families.setdefault(n.rsplit("_", 1)[0], []).append(n)
        return {k: v for k, v in families.items() if len(v) >= 2}
    present = set(names)
    out = {}
    for fam, members in EMOTION_FAMILIES.items():
        kept = [m for m in members if m in present]
        # de-duplicate while keeping order
        seen: set[str] = set()
        kept = [m for m in kept if not (m in seen or seen.add(m))]
        if len(kept) >= 2:
            out[fam] = kept
    return out


def family_pair_analysis(
    sim_l: np.ndarray,
    names: Sequence[str],
    families: dict[str, list[str]] | None = None,
    antonyms: Sequence[tuple[str, str]] | None = None,
    k_neighbors: int = 10,
) -> dict:
    """Quantify within- vs between-family similarity at one layer.

    Returns ``within_mean``, ``between_mean``, their difference, the
    within-pair share of every emotion's k nearest neighbours (``purity``), and
    the mean cosine of curated antonym pairs.
    """
    names = [str(n) for n in names]
    families = families if families is not None else infer_families(names)
    index = {n: i for i, n in enumerate(names)}
    n = len(names)

    # Pair membership matrix: family_id or -1
    pair_same = np.zeros((n, n), dtype=bool)
    for family, members in families.items():
        idx = [index[m] for m in members if m in index]
        for a in idx:
            for b in idx:
                if a != b:
                    pair_same[a, b] = True
    iu = np.triu_indices(n, k=1)
    same = pair_same[iu]
    vals = sim_l[iu].astype(np.float64)
    within = vals[same]
    between = vals[~same]

    # Neighbour purity: fraction of each emotion's k nearest neighbours in the
    # same family.
    k = min(k_neighbors, n - 1)
    purity_vals = []
    for i in range(n):
        row = sim_l[i].astype(np.float64).copy()
        row[i] = -np.inf
        nn = np.argsort(-row)[:k]
        purity_vals.append(float(np.mean([pair_same[i, j] for j in nn])))
    purity = float(np.mean(purity_vals)) if purity_vals else float("nan")

    # Antonym pairs vs a random-pair baseline (same size, fixed seed).
    anti_mean = float("nan")
    if antonyms is None:
        antonyms = ANTONYM_PAIRS
    pairs = [(index[a], index[b]) for a, b in antonyms if a in index and b in index and a != b]
    if pairs:
        anti_mean = float(np.mean([sim_l[a, b] for a, b in pairs]))
    rng = np.random.default_rng(0)
    rand_vals = []
    for _ in range(200):
        a = int(rng.integers(n))
        b = int(rng.integers(n - 1))
        if b >= a:
            b += 1
        rand_vals.append(sim_l[a, b])
    random_mean = float(np.mean(rand_vals)) if rand_vals else float("nan")

    return {
        "within_mean": float(within.mean()) if within.size else float("nan"),
        "between_mean": float(between.mean()) if between.size else float("nan"),
        "within_minus_between": float(within.mean() - between.mean()) if within.size else float("nan"),
        "n_within_pairs": int(within.size),
        "n_between_pairs": int(between.size),
        "neighbor_family_purity": purity,
        "k_neighbors": k,
        "antonym_mean": anti_mean,
        "random_pair_mean": random_mean,
        "n_antonym_pairs": len(pairs),
        "n_families": len(families),
        "families": families,
    }


def family_analysis_by_layer(
    sim_stack: np.ndarray,
    names: Sequence[str],
    families: dict[str, list[str]] | None = None,
    antonyms: Sequence[tuple[str, str]] | None = None,
) -> list[dict]:
    """:func:`family_pair_analysis` for every layer of ``sim_stack`` [L,E,E]."""
    families = families if families is not None else infer_families(names)
    rows = []
    for l in range(sim_stack.shape[0]):
        row = family_pair_analysis(sim_stack[l], names, families, antonyms)
        row["layer"] = int(l)
        rows.append(row)
    return rows


def family_stats_rows(analysis: Sequence[dict]) -> list[list]:
    """CSV-ready rows for family analysis (one per layer)."""
    header = ["layer", "within_mean", "between_mean", "within_minus_between",
              "neighbor_family_purity", "antonym_mean", "random_pair_mean"]
    rows: list[list] = []
    for r in analysis:
        rows.append([
            r["layer"],
            f"{r['within_mean']:.6f}",
            f"{r['between_mean']:.6f}",
            f"{r['within_minus_between']:.6f}",
            f"{r['neighbor_family_purity']:.6f}",
            f"{r['antonym_mean']:.6f}",
            f"{r['random_pair_mean']:.6f}",
        ])
    return [header] + rows


# --------------------------------------------------------------------------- #
# Small I/O helpers shared by the stage-5/6 scripts
# --------------------------------------------------------------------------- #

def write_csv(path: str, rows: Iterable[Sequence], header: Sequence | None = None) -> None:
    """Write CSV atomically; ``rows`` must already be stringified."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if header is not None:
            writer.writerow([str(h) for h in header])
        for row in rows:
            writer.writerow(["" if v is None else v for v in row])
    os.replace(tmp, path)


def write_json_atomic(obj, path: str) -> None:
    save_json(obj, path)


def fmt(x, digits: int = 6) -> str:
    """Format a float for CSV output (``nan`` for missing/invalid values)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "nan"
    if not np.isfinite(v):
        return "nan"
    return f"{v:.{digits}f}"

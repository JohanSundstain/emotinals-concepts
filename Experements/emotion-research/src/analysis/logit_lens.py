"""Logit lens for Qwen3-32B-FP8 emotion vectors (CPU only).

What this module does
---------------------
``lm_head`` (the unembedding matrix) maps a residual-stream vector to vocabulary
logits.  Projecting a *mean* emotion direction on ``lm_head`` answers the
question "which tokens would this emotion direction push up / down".  Because
Qwen3 applies a final RMSNorm to the residual stream *before* ``lm_head``, the
straight projection is only an approximation; we therefore support two
variants and analyse both:

* ``apply_final_norm=False`` -- raw dot product ``v @ W.T`` (the classical
  "logit lens" approximation; documented as approximate);
* ``apply_final_norm=True``  -- RMSNorm applied to the mean vector using
  ``model.norm.weight`` first.  Still approximate (the norm is non-linear and
  commutes with averaging only approximately), but closer to what the model
  actually does.

Weight loading
--------------
The checkpoint is FP8 block-wise (e4m3, 128x128) for the transformer blocks.
``lm_head.weight`` in this specific snapshot is **BF16** (it is excluded from
FP8 quantisation), but the loader is generic: whenever a ``*.weight_scale_inv``
tensor is present next to a ``float8_e4m3fn`` weight it is dequantised block-wise
to float32 (``w_f32 = w_fp8 * scale_inv`` broadcast over 128x128 blocks).

Everything here runs on CPU; nothing loads a model onto a GPU and torch is only
imported inside the safetensors-loading function.
"""
from __future__ import annotations

import json
import os
from typing import Callable, Sequence

import numpy as np

DEFAULT_MODEL_DIR = "/app/model"
DEFAULT_LAYERS = (8, 16, 24, 32, 40, 48, 56, 63)

DEFAULT_EMOTIONS = [
    "afraid", "happy", "angry", "calm", "desperate", "sad", "loving", "proud",
    "guilty", "optimistic", "anxious", "grateful", "jealous", "hopeful",
    "lonely", "ashamed", "excited", "relaxed", "furious",
]

FP8_BLOCK = (128, 128)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def parse_int_list(spec, default: Sequence[int] | None = None) -> list[int]:
    """Parse ``"8,16,24"`` / ``[8,16]`` / ``None`` into a list of ints."""
    if spec is None:
        return list(default or [])
    if isinstance(spec, (list, tuple)):
        return [int(x) for x in spec]
    text = str(spec).strip()
    if not text:
        return list(default or [])
    return [int(x) for x in text.split(",") if x.strip()]


def read_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_lm_head_spec(model_dir: str = DEFAULT_MODEL_DIR, tensor_name: str = "lm_head.weight") -> dict:
    """Locate the shard holding ``lm_head.weight`` via the safetensors index."""
    model_dir = model_dir or DEFAULT_MODEL_DIR
    cfg_path = os.path.join(model_dir, "config.json")
    config = read_json(cfg_path) if os.path.exists(cfg_path) else {}
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    shard = None
    weight_map = {}
    if os.path.exists(index_path):
        idx = read_json(index_path)
        weight_map = idx.get("weight_map", {})
        shard = weight_map.get(tensor_name)
    if shard is None:  # single-file checkpoint fallback
        for name in os.listdir(model_dir) if os.path.isdir(model_dir) else []:
            if name.endswith(".safetensors"):
                shard = name
                break
    if shard is None:
        raise FileNotFoundError(f"cannot locate {tensor_name} under {model_dir}")
    spec = {
        "model_dir": model_dir,
        "safetensors": os.path.join(model_dir, shard),
        "tensor_name": tensor_name,
        "scale_inv_name": tensor_name + "_scale_inv",
        "has_scale_inv": (tensor_name + "_scale_inv") in weight_map,
        "norm_name": "model.norm.weight",
        "config": config,
        "vocab_size": int(config.get("vocab_size", 0) or 0),
        "hidden_size": int(config.get("hidden_size", 0) or 0),
        "rms_norm_eps": float(config.get("rms_norm_eps", 1e-6) or 1e-6),
        "tie_word_embeddings": bool(config.get("tie_word_embeddings", False)),
        "quantization_config": config.get("quantization_config"),
    }
    return spec


def dequantize_fp8_blockwise(
    weight: np.ndarray,
    scale_inv: np.ndarray,
    block_size: tuple[int, int] = FP8_BLOCK,
) -> np.ndarray:
    """Dequantise an FP8 block-wise weight: ``w_f32 = w * scale_inv``.

    Parameters
    ----------
    weight
        Array of the *decoded* float8 values as float32/float16 (e.g. produced by
        ``torch_tensor.to(torch.float32)``); the values themselves are the
        quantised grid values.
    scale_inv
        ``weight_scale_inv`` of shape ``[ceil(V/bh), ceil(D/bw)]`` -- the
        dequantisation scale broadcast over ``bh x bw`` blocks.
    block_size
        ``(bh, bw)`` block size, 128x128 for this checkpoint.
    """
    weight = np.asarray(weight, dtype=np.float32)
    scale_inv = np.asarray(scale_inv, dtype=np.float32)
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2-D, got {weight.shape}")
    if scale_inv.ndim != 2:
        raise ValueError(f"scale_inv must be 2-D, got {scale_inv.shape}")
    bh, bw = int(block_size[0]), int(block_size[1])
    n_rows, n_cols = weight.shape
    expanded = np.repeat(np.repeat(scale_inv, bh, axis=0), bw, axis=1)
    expanded = expanded[:n_rows, :n_cols]
    return weight * expanded


def rmsnorm(x: np.ndarray, gamma: np.ndarray | None = None, eps: float = 1e-6) -> np.ndarray:
    """RMSNorm over the last axis (Qwen3 convention: mean of squares, no mean-centring)."""
    x = np.asarray(x, dtype=np.float32)
    ms = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    out = x / np.sqrt(ms + eps)
    if gamma is not None:
        out = out * np.asarray(gamma, dtype=np.float32)
    return out.astype(np.float32)


# --------------------------------------------------------------------------- #
# Loading the unembedding (CPU)
# --------------------------------------------------------------------------- #

def _torch():
    import torch

    return torch


def _to_float32_chunk(tensor, chunk_rows: int) -> np.ndarray:
    """Convert a torch tensor [V, D] to a float32 numpy array, chunk by chunk."""
    torch = _torch()
    n_rows, n_cols = tensor.shape
    out = np.empty((n_rows, n_cols), dtype=np.float32)
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, n_rows)
        out[r0:r1] = tensor[r0:r1].to(torch.float32).numpy()
    return out


def _is_fp8(dtype_str: str) -> bool:
    return "float8" in str(dtype_str).lower() or "f8" in str(dtype_str).lower()


def load_lm_head(
    spec: dict | None = None,
    model_dir: str = DEFAULT_MODEL_DIR,
    load_norm: bool = True,
    chunk_rows: int = 8192,
) -> dict:
    """Load ``lm_head.weight`` (+ optional final-norm gamma) as float32 on CPU.

    Handles both plain BF16/FP16 weights and FP8 block-wise e4m3 weights with a
    ``weight_scale_inv`` companion tensor.  Returns a dict:

    ``weight`` [V, D] float32, ``norm_weight`` [D] float32 or None,
    ``dtype`` (original), ``quantized`` (bool), ``spec``, ``meta``.
    """
    torch = _torch()
    from safetensors import safe_open

    spec = spec or find_lm_head_spec(model_dir)
    path = spec["safetensors"]
    tensor_name = spec["tensor_name"]
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        if tensor_name not in keys:
            raise KeyError(f"{tensor_name} not in {path} (have {len(keys)} tensors)")
        tensor = f.get_tensor(tensor_name)
        orig_dtype = str(tensor.dtype)
        quantized = _is_fp8(orig_dtype)
        scale = None
        if quantized:
            scale_name = spec.get("scale_inv_name") or (tensor_name + "_scale_inv")
            if scale_name not in keys:
                raise KeyError(
                    f"{tensor_name} is {orig_dtype} but no {scale_name} tensor found; "
                    "cannot dequantise block-wise"
                )
            scale = f.get_tensor(scale_name).to(torch.float32).numpy()
        norm_weight = None
        norm_name = spec.get("norm_name", "model.norm.weight")
        if load_norm and norm_name in keys:
            norm_weight = f.get_tensor(norm_name).to(torch.float32).numpy()

    if quantized:
        # Convert FP8 values to float32 (the quantised grid, not yet scaled) and
        # apply the block-wise scale.  Done chunk-wise to keep peak RAM low.
        n_rows, n_cols = tensor.shape
        weight = np.empty((n_rows, n_cols), dtype=np.float32)
        for r0 in range(0, n_rows, chunk_rows):
            r1 = min(r0 + chunk_rows, n_rows)
            chunk = tensor[r0:r1].to(torch.float32).numpy()
            block_idx = np.arange(r0, r1) // int(FP8_BLOCK[0])
            scale_chunk = np.repeat(scale[block_idx], int(FP8_BLOCK[1]), axis=1)
            scale_chunk = scale_chunk[:, :n_cols]
            weight[r0:r1] = chunk * scale_chunk
        del tensor
        weight = weight.astype(np.float32, copy=False)
    else:
        weight = _to_float32_chunk(tensor, chunk_rows)
        del tensor

    meta = {
        "path": path,
        "tensor_name": tensor_name,
        "orig_dtype": orig_dtype,
        "quantized": bool(quantized),
        "block_size": list(FP8_BLOCK) if quantized else None,
        "scale_inv_shape": list(scale.shape) if quantized else None,
        "vocab_size": int(weight.shape[0]),
        "hidden_size": int(weight.shape[1]),
        "norm_weight_loaded": norm_weight is not None,
        "rms_norm_eps": spec.get("rms_norm_eps", 1e-6),
        "tie_word_embeddings": spec.get("tie_word_embeddings"),
    }
    return {
        "weight": weight,
        "norm_weight": None if norm_weight is None else np.asarray(norm_weight, dtype=np.float32),
        "dtype": orig_dtype,
        "quantized": bool(quantized),
        "spec": spec,
        "meta": meta,
    }


def load_lm_head_npz(path: str) -> dict:
    """Load a synthetic / exported unembedding from ``.npz``.

    Accepted keys: ``weight`` [V, D] float32, or ``fp8_bits`` uint8 [V, D]
    (raw e4m3 bit patterns) plus ``scale_inv``; optional ``norm_weight`` [D],
    ``token_labels`` (str[V]).
    """
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.keys())
        if "weight" in keys:
            weight = np.array(z["weight"], dtype=np.float32)
            quantized = False
        elif "fp8_bits" in keys:
            if "scale_inv" not in keys:
                raise KeyError(f"{path}: fp8_bits without scale_inv")
            torch = _torch()
            bits = torch.from_numpy(np.array(z["fp8_bits"], dtype=np.uint8))
            vals = bits.view(torch.float8_e4m3fn).to(torch.float32).numpy()
            weight = dequantize_fp8_blockwise(vals, np.array(z["scale_inv"], dtype=np.float32))
            quantized = True
        else:
            raise KeyError(f"{path}: expected 'weight' or 'fp8_bits', got {sorted(keys)}")
        norm_weight = np.array(z["norm_weight"], dtype=np.float32) if "norm_weight" in keys else None
        token_labels = [str(x) for x in z["token_labels"].tolist()] if "token_labels" in keys else None
    meta = {
        "path": path,
        "orig_dtype": "fp8_e4m3" if quantized else "float32",
        "quantized": bool(quantized),
        "block_size": list(FP8_BLOCK) if quantized else None,
        "vocab_size": int(weight.shape[0]),
        "hidden_size": int(weight.shape[1]),
        "norm_weight_loaded": norm_weight is not None,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
    }
    return {
        "weight": weight,
        "norm_weight": norm_weight,
        "dtype": meta["orig_dtype"],
        "quantized": bool(quantized),
        "spec": {"npz": path},
        "meta": meta,
        "token_labels": token_labels,
    }


# --------------------------------------------------------------------------- #
# Synthetic unembedding + token utilities (CPU demo / tests)
# --------------------------------------------------------------------------- #

def make_synthetic_lm_head(
    vocab_size: int = 4096,
    dim: int = 5120,
    seed: int = 0,
    emotion_names: Sequence[str] | None = None,
    vectors: np.ndarray | None = None,
    layer: int = 0,
    embed_strength: float = 0.6,
    quantize: bool = False,
) -> dict:
    """Build a synthetic unembedding whose emotion-word tokens align with vectors.

    The first ``len(emotion_names)`` tokens are labelled ``" <emotion>"`` and
    their rows are a mixture of the corresponding emotion vector (so that the
    logit lens has something meaningful to find) and random noise.
    """
    rng = np.random.default_rng(seed)
    vocab_size = max(int(vocab_size), 64)
    weight = rng.normal(0.0, 0.02, size=(vocab_size, dim)).astype(np.float32)
    labels = [f"tok_{i}" for i in range(vocab_size)]
    if emotion_names:
        n = min(len(emotion_names), vocab_size)
        for i, name in enumerate(emotion_names[:n]):
            labels[i] = f" {name}"
        if vectors is not None:
            vecs = np.asarray(vectors)[:n, layer, :]
            vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
            weight[:n] = (embed_strength * vecs + rng.normal(0.0, 0.02, size=(n, dim))).astype(np.float32)
    out = {
        "weight": weight,
        "norm_weight": np.ones(dim, dtype=np.float32),
        "token_labels": labels,
        "quantized": False,
        "meta": {"synthetic": True, "vocab_size": vocab_size, "hidden_size": dim},
    }
    if quantize:
        torch = _torch()
        bh, bw = FP8_BLOCK
        n_rows, n_cols = weight.shape
        w_t = torch.from_numpy(weight)
        scale_inv = np.ones((int(np.ceil(n_rows / bh)), int(np.ceil(n_cols / bw))), dtype=np.float32)
        q = np.empty_like(weight)
        fp8_max = 448.0
        for i0 in range(0, n_rows, bh):
            for j0 in range(0, n_cols, bw):
                block = weight[i0:i0 + bh, j0:j0 + bw]
                amax = float(np.abs(block).max())
                scale = (amax / fp8_max) if amax > 0 else 1.0
                scale_inv[i0 // bh, j0 // bw] = 1.0 / scale
                q[i0:i0 + bh, j0:j0 + bw] = (torch.from_numpy(block / scale)
                                             .to(torch.float8_e4m3fn).to(torch.float32).numpy())
        bits = torch.from_numpy(q).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
        out["fp8_bits"] = bits
        out["scale_inv"] = scale_inv
        out["quantized"] = True
        out["weight"] = None
    return out


def save_synthetic_lm_head(path: str, **kwargs) -> dict:
    """Create and save a synthetic unembedding npz; returns the in-memory dict."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    data = make_synthetic_lm_head(**kwargs)
    arrays = {}
    if data["quantized"]:
        arrays["fp8_bits"] = data["fp8_bits"]
        arrays["scale_inv"] = data["scale_inv"]
    else:
        arrays["weight"] = data["weight"]
    arrays["norm_weight"] = data["norm_weight"]
    arrays["token_labels"] = np.array(data["token_labels"], dtype="U64")
    np.savez(path, **arrays)
    return data


def synthetic_token_utils(labels: Sequence[str]) -> dict:
    """Minimal token utilities for a synthetic vocabulary (no tokenizer needed)."""
    labels = [str(x) for x in labels]
    index = {}
    for i, label in enumerate(labels):
        index.setdefault(label.strip(), i)

    def decode(ids):
        return [labels[int(i)] if 0 <= int(i) < len(labels) else f"tok_{int(i)}" for i in ids]

    def word_ids(word: str) -> list[int]:
        out = []
        for form in (word, " " + word, word.capitalize(), " " + word.capitalize()):
            if form in index:
                out.append(index[form])
            if form.strip() in index:
                out.append(index[form.strip()])
        # de-duplicate, keep order
        seen = set()
        return [i for i in out if not (i in seen or seen.add(i))]

    return {
        "synthetic": True,
        "vocab_size": len(labels),
        "decode": decode,
        "word_ids": word_ids,
        "special_ids": set(),
    }


def load_tokenizer_utils(model_dir: str = DEFAULT_MODEL_DIR, local_files_only: bool = True) -> dict:
    """Load the Qwen3 tokenizer (CPU, no model weights) and expose helpers.

    Tokenisation runs on CPU in a few seconds; the model itself is never loaded.
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=local_files_only)
    cache: dict[int, str] = {}
    n_tok = len(tok)

    def decode(ids):
        out = []
        for i in ids:
            i = int(i)
            if i not in cache:
                if i < 0 or i >= n_tok:
                    # padding / reserved embedding rows have no token string
                    cache[i] = f"<unused_{i}>"
                else:
                    try:
                        s = tok.decode([i], skip_special_tokens=False,
                                       clean_up_tokenization_spaces=False)
                    except Exception:
                        s = ""
                    if not s:
                        s = str(tok.convert_ids_to_tokens(i))
                    cache[i] = s.replace("\n", "\\n")
            out.append(cache[i])
        return out

    def word_ids(word: str) -> list[int]:
        ids: list[int] = []
        for form in (word, " " + word, word.capitalize(), " " + word.capitalize()):
            try:
                enc = tok.encode(form, add_special_tokens=False)
            except Exception:
                enc = []
            ids.extend(int(x) for x in enc)
        seen = set()
        return [i for i in ids if not (i in seen or seen.add(i))]

    return {
        "synthetic": False,
        "vocab_size": len(tok),
        "decode": decode,
        "word_ids": word_ids,
        "special_ids": set(int(x) for x in (tok.all_special_ids or [])),
        "tokenizer": tok,
    }


# --------------------------------------------------------------------------- #
# Projector
# --------------------------------------------------------------------------- #

class LmHeadProjector:
    """CPU logit-lens projector around a float32 unembedding matrix.

    Parameters
    ----------
    weight
        [V, D] float32 unembedding (already dequantised).
    token_utils
        dict from :func:`load_tokenizer_utils` / :func:`synthetic_token_utils`
        (optional; needed only for decoding ids to strings).
    norm_weight
        [D] final RMSNorm gamma (``model.norm.weight``) or None.
    eps
        RMSNorm epsilon (1e-6 for Qwen3).
    """

    def __init__(
        self,
        weight: np.ndarray,
        token_utils: dict | None = None,
        norm_weight: np.ndarray | None = None,
        eps: float = 1e-6,
        name: str = "lm_head",
        source_info: dict | None = None,
    ):
        self.weight = np.ascontiguousarray(weight, dtype=np.float32)
        self.vocab_size, self.dim = self.weight.shape
        self.token_utils = token_utils or {}
        self.norm_weight = None if norm_weight is None else np.asarray(norm_weight, dtype=np.float32)
        self.eps = float(eps)
        self.name = name
        self.source_info = source_info or {}
        self._token_norms: np.ndarray | None = None
        # Rows >= n_valid are padding/reserved embedding rows that the tokenizer
        # cannot produce (Qwen3: lm_head has 151936 rows, tokenizer 151669 ids).
        # They are excluded from the "top tokens" tables and from own-token ranks.
        tok_vocab = int(self.token_utils.get("vocab_size", self.vocab_size))
        self.n_valid = int(max(1, min(tok_vocab, self.vocab_size)))

    # -- normalisation ----------------------------------------------------- #
    def normalize(self, x: np.ndarray, apply_final_norm: bool) -> np.ndarray:
        """Optionally apply the final RMSNorm to mean vectors [N, D]."""
        x = np.asarray(x, dtype=np.float32)
        if apply_final_norm:
            return rmsnorm(x, self.norm_weight, self.eps)
        return x

    # -- projection -------------------------------------------------------- #
    def project(
        self,
        x: np.ndarray,
        apply_final_norm: bool = False,
        chunk_vocab: int = 32768,
    ) -> np.ndarray:
        """Vocabulary logits [N, V] = ``x_norm @ W.T`` (chunked over vocabulary)."""
        x = self.normalize(x, apply_final_norm)
        if x.ndim == 1:
            x = x[None, :]
        n = x.shape[0]
        if x.shape[1] != self.dim:
            raise ValueError(f"vector dim {x.shape[1]} != lm_head dim {self.dim}")
        out = np.empty((n, self.vocab_size), dtype=np.float32)
        for r0 in range(0, self.vocab_size, chunk_vocab):
            r1 = min(r0 + chunk_vocab, self.vocab_size)
            out[:, r0:r1] = x @ self.weight[r0:r1].T
        return out

    @staticmethod
    def zscore_rows(logits: np.ndarray) -> np.ndarray:
        """Per-row z-scores across the vocabulary (in place on a copy)."""
        logits = np.asarray(logits, dtype=np.float32)
        mean = logits.mean(axis=1, keepdims=True)
        std = logits.std(axis=1, keepdims=True)
        return (logits - mean) / np.maximum(std, 1e-12)

    def token_norms(self) -> np.ndarray:
        """L2 norm of every unembedding row [V] (cached)."""
        if self._token_norms is None:
            norms = np.empty(self.vocab_size, dtype=np.float32)
            for r0 in range(0, self.vocab_size, 32768):
                r1 = min(r0 + 32768, self.vocab_size)
                norms[r0:r1] = np.linalg.norm(self.weight[r0:r1], axis=1)
            self._token_norms = norms
        return self._token_norms

    # -- token directions / cosines --------------------------------------- #
    def token_directions(self, token_ids: Sequence[int]) -> np.ndarray:
        """Unit unembedding rows for ``token_ids`` [n, D].  Unknown ids -> zeros."""
        ids = [int(i) for i in token_ids if 0 <= int(i) < self.vocab_size]
        rows = self.weight[ids] if ids else np.zeros((0, self.dim), dtype=np.float32)
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        return (rows / np.maximum(norms, 1e-12)).astype(np.float32)

    def mean_token_directions(self, ids_by_name: dict[str, list[int]]) -> tuple[list[str], np.ndarray]:
        """Aggregate multi-token words into one unit direction per word."""
        names = [k for k in ids_by_name if ids_by_name[k]]
        dirs = np.zeros((len(names), self.dim), dtype=np.float32)
        for i, name in enumerate(names):
            ids = ids_by_name[name]
            rows = self.weight[[int(x) for x in ids]]
            v = rows.mean(axis=0)
            dirs[i] = v / max(1e-12, float(np.linalg.norm(v)))
        return names, dirs

    def cosine_to_directions(
        self,
        x: np.ndarray,
        dirs: np.ndarray,
        apply_final_norm: bool = False,
    ) -> np.ndarray:
        """Cosine between mean vectors [N, D] and unit directions [M, D]."""
        xn = self.normalize(x, apply_final_norm)
        xn = xn / np.maximum(np.linalg.norm(xn, axis=1, keepdims=True), 1e-12)
        return (xn @ dirs.T).astype(np.float32)

    # -- top tokens -------------------------------------------------------- #
    def top_tokens(
        self,
        logits_row: np.ndarray,
        k: int = 20,
        z: np.ndarray | None = None,
        exclude_ids: set[int] | None = None,
    ) -> dict:
        """Indices/values of the top-k up- and down-weighted tokens for one row.

        Padding/reserved embedding rows (``id >= n_valid``) and ``exclude_ids``
        (e.g. special tokens) are never reported.
        """
        row = np.asarray(logits_row, dtype=np.float32)
        n = row.shape[0]
        k = int(min(k, n))
        excluded = set(int(i) for i in (exclude_ids or set()))
        excluded.update(range(self.n_valid, n))
        up_row = row.copy()
        down_row = row.copy()
        for i in excluded:
            if 0 <= i < n:
                up_row[i] = -np.inf
                down_row[i] = np.inf
        order_up = np.argsort(-up_row)[:k]
        order_down = np.argsort(down_row)[:k]
        out = {
            "top_up": [(int(i), float(row[i])) for i in order_up],
            "top_down": [(int(i), float(row[i])) for i in order_down],
        }
        if z is not None:
            z = np.asarray(z)
            out["top_up_z"] = [float(z[i]) for i in order_up]
            out["top_down_z"] = [float(z[i]) for i in order_down]
        return out

    def decode(self, ids: Sequence[int]) -> list[str]:
        """Decode token ids via the token utilities (fallback: ``tok_<id>``)."""
        fn: Callable | None = self.token_utils.get("decode")
        if fn is None:
            return [f"tok_{int(i)}" for i in ids]
        return list(fn([int(i) for i in ids]))


# --------------------------------------------------------------------------- #
# Analysis helpers
# --------------------------------------------------------------------------- #

def rank_of_token(logits_row: np.ndarray, token_ids: Sequence[int],
                  n_valid: int | None = None) -> dict:
    """Rank (1-based, descending logit) of the best id in ``token_ids``.

    The rank is the number of tokens with a strictly higher logit plus one,
    counted over the first ``n_valid`` vocabulary rows (padding/reserved
    embedding rows are ignored).  Several sub-tokens of one word are scored by
    their best (highest-logit) sub-token.
    """
    row = np.asarray(logits_row, dtype=np.float32)
    n_valid = int(row.shape[0] if n_valid is None else min(n_valid, row.shape[0]))
    ids = [int(i) for i in token_ids if 0 <= int(i) < n_valid]
    if not ids:
        return {"rank": None, "best_id": None, "best_logit": None, "vocab_size": n_valid}
    best_id = max(ids, key=lambda i: float(row[i]))
    best_val = float(row[best_id])
    rank = int(np.sum(row[:n_valid] > best_val)) + 1
    return {"rank": rank, "best_id": int(best_id), "best_logit": best_val,
            "vocab_size": n_valid}


def alignment_score(vec_sim: np.ndarray, token_sim: np.ndarray) -> dict:
    """Spearman correlation between two emotion x emotion similarity matrices.

    Measures how much the geometry of emotion directions in the residual stream
    agrees with the geometry of the corresponding emotion-word token directions
    in the unembedding space.
    """
    from scipy.stats import spearmanr

    vec_sim = np.asarray(vec_sim, dtype=np.float64)
    token_sim = np.asarray(token_sim, dtype=np.float64)
    n = min(vec_sim.shape[0], token_sim.shape[0])
    iu = np.triu_indices(n, k=1)
    a = vec_sim[:n, :n][iu]
    b = token_sim[:n, :n][iu]
    if a.size < 3:
        return {"spearman": float("nan"), "p_value": float("nan"), "n_pairs": int(a.size)}
    res = spearmanr(a, b)
    return {
        "spearman": float(res.statistic),
        "p_value": float(res.pvalue),
        "n_pairs": int(a.size),
    }


def markdown_table(header: Sequence[str], rows: Sequence[Sequence]) -> str:
    """Render a GitHub-flavoured markdown table from stringified cells."""
    lines = ["| " + " | ".join(str(h) for h in header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)

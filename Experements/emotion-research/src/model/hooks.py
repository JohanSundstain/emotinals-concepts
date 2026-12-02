"""Forward hooks for residual-stream capture and activation steering.

Conventions
-----------
* Layer index ``l`` in [0, num_hidden_layers) refers to the transformer block
  ``model.model.layers[l]``.  A hook on that module sees the residual stream
  *after* block ``l`` (pre-final-norm), i.e. ``hidden_states[l+1]`` of HF.
* Token index ``t`` is zero-based over the tokenized story (no chat template,
  no special prefix tokens).  Token 0 is the first subword of the story.
"""
from __future__ import annotations

import contextlib

import torch


class ResidualPooler:
    """Captures, per batch, the masked mean of each block's output.

    For every layer ``l`` and every sequence ``i`` it computes

        mean_{t in [start_i, T_i)} h[l, t]        (start_i = pooling_start)

    and (optionally) the same quantity for a second starting position
    (``start_i = pooling_start2``).  The mean is computed inside the hook so
    that full [B, T, H] activations never accumulate in memory.

    The pooled results are stored in ``self.pooled`` with shape
    ``[n_layers, B, H]`` (float32) for each configured start position.
    """

    def __init__(self, layers, n_layers: int, starts=(50, 0), keep_positions=None,
                 layer_indices=None):
        self.layers = layers
        self.n_layers = n_layers
        #: Original layer indices that are actually hooked.  ``None`` means all
        #: layers [0, n_layers).  Keeping the mapping explicit lets a caller
        #: hook only a subset (cheaper test runs) and still label the rows.
        self.layer_indices = (list(range(n_layers)) if layer_indices is None
                              else [int(i) for i in layer_indices])
        if len(self.layer_indices) != len(self.layers):
            raise ValueError("layer_indices must have one entry per hooked layer")
        self.starts = list(starts)
        self.keep_positions = keep_positions  # optional list of token indices to record
        self.pooled = {s: {} for s in self.starts}   # start -> {layer_idx: cpu tensor [B,H]}
        self.position_vectors = {}
        self._masks = None
        self._handles = []

    def _make_hook(self, layer_idx: int, out_idx: int):
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            # h: [B, T, H] bf16 (may live on either GPU when device_map is sharded)
            hf = h.float()
            for s in self.starts:
                mask = self._masks[s].to(h.device)  # [B, T]
                num = torch.einsum("bth,bt->bh", hf, mask)
                den = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                self.pooled[s][out_idx] = (num / den).detach().to("cpu", torch.float32)
            if self.keep_positions is not None:
                idx = torch.tensor(self.keep_positions, device=h.device)
                idx_c = idx.clamp(max=h.shape[1] - 1)
                self.position_vectors[out_idx] = (
                    h[:, idx_c, :].detach().to("cpu", torch.float16)
                )
            return None

        return hook

    def __enter__(self):
        for out_idx, layer in enumerate(self.layers):
            self._handles.append(
                layer.register_forward_hook(self._make_hook(out_idx, out_idx)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []
        return False

    def set_masks(self, attention_mask: torch.Tensor):
        """attention_mask: [B, T] 0/1 (already on device)."""
        B, T = attention_mask.shape
        ar = torch.arange(T, device=attention_mask.device).unsqueeze(0)
        self._masks = {}
        for s in self.starts:
            m = attention_mask.float() * (ar >= s).float()
            self._masks[s] = m
        self._T = T

    def reset(self):
        for s in self.starts:
            self.pooled[s] = {}
        self.position_vectors = {}

    def stacked(self, start: int):
        """Return [n_hooked_layers, B, H] float32 CPU tensor for one start."""
        d = self.pooled[start]
        return torch.stack([d[i] for i in range(len(self.layer_indices))])


class SteeringHook:
    """Adds ``alpha * ||h_t|| * v`` to the residual stream after block ``layer``.

    The intervention is applied to every token position in ``positions``
    (default: all positions of the current forward pass).  Norm-relative
    scaling keeps ``alpha`` comparable across layers and sequences:

        h'_{l,t} = h_{l,t} + alpha * ||h_{l,t}||_2 * v_l / ||v_l||_2

    ``v`` is passed pre-normalised (unit L2 norm) by :class:`SteeringController`.
    """

    def __init__(self, layer_module, direction: torch.Tensor, alpha: float, positions=None,
                 position_mode: str = "all"):
        self.layer_module = layer_module
        self.direction = direction
        self.alpha = float(alpha)
        self.positions = positions
        self.position_mode = position_mode
        if position_mode not in ("all", "prefill", "decode"):
            raise ValueError("position_mode must be 'all', 'prefill' or 'decode'")
        self._handle = None

    def _hook(self, module, args, output):
        if self.alpha == 0.0:
            return None
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        # With a KV cache, generation calls the model once with the full prompt
        # (T > 1) and then once per generated token (T == 1).  This lets us
        # restrict steering to prompt-only or generated-only positions while
        # remaining correct for cached decoding.
        if self.position_mode == "prefill" and h.shape[1] == 1:
            return None
        if self.position_mode == "decode" and h.shape[1] > 1:
            return None
        d = self.direction.to(h.dtype).to(h.device)
        norm = h.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        add = self.alpha * norm * d
        if self.positions is not None:
            mask = torch.zeros(h.shape[:2], device=h.device, dtype=h.dtype)
            for p in self.positions:
                if 0 <= p < h.shape[1]:
                    mask[:, p] = 1.0
            add = add * mask.unsqueeze(-1)
        h = h + add
        if is_tuple:
            return (h,) + tuple(output[1:])
        return h

    def __enter__(self):
        self._handle = self.layer_module.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        return False


class SteeringController:
    """Applies one or more steering hooks for the duration of a context."""

    def __init__(self, model, layer_directions: dict[int, torch.Tensor], alpha: float,
                 positions=None, position_mode: str = "all"):
        """layer_directions: {layer_idx: unit-norm vector (H,)}"""
        self.model = model
        self.layer_directions = layer_directions
        self.alpha = alpha
        self.positions = positions
        self.position_mode = position_mode
        self._hooks = []

    def __enter__(self):
        for layer_idx, d in self.layer_directions.items():
            hook = SteeringHook(self.model.model.layers[layer_idx], d, self.alpha,
                                self.positions, self.position_mode)
            self._hooks.append(hook)
            hook.__enter__()
        return self

    def __exit__(self, *exc):
        for h in self._hooks:
            h.__exit__(*exc)
        self._hooks = []
        return False


class ProjectionRecorder:
    """Computes per-token cosine projections of the residual stream on a set of
    emotion vectors, for a set of layers (memory-light: [B, T, E] per layer)."""

    def __init__(self, layers, layer_vectors: dict, starts=None):
        """layer_vectors: {layer_idx: np.ndarray [E_v, D] (unit rows)}
        starts: optional dict layer_idx -> list of emotion names (for labelling)."""
        self.layers = layers
        self.layer_vectors = layer_vectors
        self.starts = starts or {}
        self.proj = {}          # layer_idx -> np.ndarray [B, T, E_v] float32
        self._handles = []

    def _make_hook(self, layer_idx: int):
        raise NotImplementedError  # hooks are built in __enter__ (need numpy conversion)

    def __enter__(self):
        import numpy as np

        for idx, layer in enumerate(self.layers):
            li = layer
            V = torch.tensor(np.asarray(self.layer_vectors[li]), dtype=torch.float32)

            def hook(module, args, output, li=li, V=V):
                h = output[0] if isinstance(output, tuple) else output
                hn = h.float() / h.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
                Vd = V.to(h.device)
                self.proj[li] = torch.einsum("bth,eh->bte", hn, Vd).detach().cpu().numpy()
                return None

            self._handles.append(layer.register_forward_hook(hook))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []
        return False


@contextlib.contextmanager
def capture_norms(model, layer_idx: int, store: dict):
    """Utility: record per-token residual norms at one layer (for calibration)."""

    def hook(module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        store["norms"] = h.detach().norm(dim=-1).float().cpu()

    handle = model.model.layers[layer_idx].register_forward_hook(hook)
    try:
        yield store
    finally:
        handle.remove()

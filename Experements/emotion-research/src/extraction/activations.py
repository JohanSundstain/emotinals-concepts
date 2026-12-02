"""Activation extraction: residual-stream means per story.

The extraction is streaming: only pooled per-story vectors ever exist in
memory (a few hundred MB), full [B, T, H] activations are never kept.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from src.model.hooks import ResidualPooler


def tokenize_all(tokenizer, stories, max_length: int = 1024):
    """Tokenize list of texts, returning (input_ids list, token counts)."""
    ids = []
    counts = []
    for s in stories:
        enc = tokenizer(s, add_special_tokens=True, truncation=True, max_length=max_length)
        ids.append(enc["input_ids"])
        counts.append(len(enc["input_ids"]))
    return ids, np.asarray(counts, dtype=np.int32)


def _collate(tokenizer, seqs):
    enc = tokenizer.pad({"input_ids": seqs}, padding=True, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


def extract_pooled_batch(model, tokenizer, seqs, n_layers: int, starts=(50, 0),
                         keep_positions=None, layer_indices=None):
    """Run one forward pass over a list of token-id sequences.

    ``layer_indices`` restricts capture to a subset of blocks (``None`` = all).
    Returns dict with:
        pooled[start] : np.ndarray [n_hooked_layers, B, H] float32
        layer_indices : np.ndarray of the hooked block indices
        position_vectors : optional np.ndarray [n_hooked_layers, B, n_pos, H] float16
    """
    layer_indices = (list(range(n_layers)) if layer_indices is None
                     else [int(i) for i in layer_indices])
    input_ids, attn = _collate(tokenizer, seqs)
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    attn = attn.to(device)
    pooler = ResidualPooler(
        [model.model.layers[i] for i in layer_indices],
        len(layer_indices),
        starts=starts,
        keep_positions=keep_positions,
        layer_indices=layer_indices,
    )
    pooler.set_masks(attn)
    with torch.inference_mode(), pooler:
        # Call the backbone only: the LM head would materialise [B, T, vocab]
        # logits (~3 GiB for B=32, T=305) that are useless for activation capture.
        model.model(input_ids=input_ids, attention_mask=attn, use_cache=False)
    out = {f"pooled_{s}": pooler.stacked(s).numpy().astype(np.float32) for s in starts}
    if pooler.position_vectors:
        pv = np.stack([pooler.position_vectors[i].numpy().astype(np.float16)
                       for i in range(len(layer_indices))])
        out["position_vectors"] = pv
        out["position_mask"] = pooler._masks[starts[0]].detach().cpu().numpy()
    out["n_tokens"] = attn.sum(dim=1).detach().cpu().numpy().astype(np.int32)
    out["layer_indices"] = np.asarray(layer_indices, dtype=np.int32)
    return out


class GroupedExtractor:
    """Processes stories grouped by emotion, sorted by token length inside a group."""

    def __init__(self, model, tokenizer, stories, emotions, n_layers, batch_size=64,
                 starts=(50, 0), log=print):
        self.model = model
        self.tokenizer = tokenizer
        self.stories = stories
        self.emotions = emotions  # list[str] aligned with stories
        self.n_layers = n_layers
        self.batch_size = batch_size
        self.starts = tuple(starts)
        self.log = log
        self.emotion_names = sorted(set(emotions))
        self.emotion_index = {e: i for i, e in enumerate(self.emotion_names)}
        self.by_emotion = {e: [] for e in self.emotion_names}
        for i, e in enumerate(emotions):
            self.by_emotion[e].append(i)

    def groups(self, size=10):
        names = self.emotion_names
        for s in range(0, len(names), size):
            yield s // size, names[s:s + size]

    def run_group(self, emotion_subset, seqs_by_idx, progress_cb=None):
        """Extract all stories of a set of emotions.

        Returns dict emotion -> dict(start -> sum array [L,H] float64, count)
        plus statistics.
        """
        idxs = []
        for e in emotion_subset:
            idxs.extend(self.by_emotion[e])
        # sort by token length for minimal padding
        idxs.sort(key=lambda i: len(seqs_by_idx[i]))
        n_em = len(emotion_subset)
        sums = {s: {e: np.zeros((self.n_layers, self.model.config.hidden_size), dtype=np.float64)
                    for e in emotion_subset} for s in self.starts}
        counts = {e: 0 for e in emotion_subset}
        excluded = {e: [] for e in emotion_subset}
        t0 = time.time()
        total_tokens = 0
        batch = []

        def flush(batch):
            nonlocal total_tokens
            seqs = [seqs_by_idx[i] for i in batch]
            res = extract_pooled_batch(self.model, self.tokenizer, seqs, self.n_layers,
                                       starts=self.starts)
            total_tokens += int(res["n_tokens"].sum())
            for s in self.starts:
                pooled = res[f"pooled_{s}"]  # [L, B, H]
                for j, i in enumerate(batch):
                    e = self.emotions[i]
                    if res["n_tokens"][j] <= s:
                        if s == self.starts[0]:
                            excluded[e].append(i)
                        continue
                    sums[s][e] += pooled[:, j, :].astype(np.float64)
                    if s == self.starts[0]:
                        counts[e] += 1

        for i in idxs:
            batch.append(i)
            if len(batch) >= self.batch_size:
                flush(batch)
                batch = []
                if progress_cb is not None:
                    progress_cb(total_tokens, time.time() - t0)
        if batch:
            flush(batch)
        dt = time.time() - t0
        return {
            "sums": sums,
            "counts": counts,
            "excluded": excluded,
            "seconds": dt,
            "total_tokens": total_tokens,
            "tokens_per_second": total_tokens / max(dt, 1e-9),
        }

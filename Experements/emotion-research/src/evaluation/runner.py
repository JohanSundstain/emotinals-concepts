"""Generation and scoring runner with optional residual-stream steering.

This is the only module that drives the HF model for generation/scoring; all
evaluation scripts use it.  Steering follows the paper's convention:

    h'_{l,t} = h_{l,t} + alpha * ||h_{l,t}||_2 * v_l / ||v_l||_2

so ``alpha`` is a fraction of the residual-stream norm at the steered layer and
is therefore comparable across layers and sequences.

Prompt conventions
------------------
* ``generate``/``score_choice`` accept already-formatted prompt strings (raw
  continuation style); apply the chat template yourself when needed
  (``format_chat``).
* steering is a dict ``{"layer": int, "vector": np.ndarray, "alpha": float}``;
  the vector is normalised internally.
"""
from __future__ import annotations

import contextlib
import json
import os
from dataclasses import dataclass

import numpy as np
import torch


def format_chat(tokenizer, messages, add_generation_prompt=True):
    """Apply the Qwen3 chat template to a list of message dicts."""
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt)


class GenerationRunner:
    def __init__(self, model, tokenizer, max_length: int = 4096, log=print,
                 padding_side: str = "left"):
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.log = log
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = padding_side

    # ------------------------------------------------------------------ utils
    def _prepare_steering(self, steering):
        if steering is None:
            return None
        spec = dict(steering)
        vec = np.asarray(spec["vector"], dtype=np.float64).reshape(-1)
        vec = vec / max(np.linalg.norm(vec), 1e-12)
        mode = str(spec.get("position_mode", "all"))
        if mode in ("prompt_only", "prompt"):
            mode = "prefill"
        elif mode in ("generated_only", "generated", "completion"):
            mode = "decode"
        return (int(spec["layer"]), vec, float(spec["alpha"]),
                spec.get("positions"), mode)

    @contextlib.contextmanager
    def steering_context(self, steering):
        from src.model.hooks import SteeringHook

        prepared = self._prepare_steering(steering)
        if prepared is None or prepared[2] == 0.0:
            yield
            return
        layer, vec, alpha, positions, position_mode = prepared
        hook = SteeringHook(self.model.model.layers[layer],
                            torch.tensor(vec, dtype=torch.float32), alpha,
                            positions=positions, position_mode=position_mode)
        with hook:
            yield

    def _pad_batch(self, seqs, pad_id):
        """Left-pad a list of 1-D int lists into (input_ids, attention_mask)."""
        T = max(len(s) for s in seqs)
        device = next(self.model.parameters()).device
        ids = torch.full((len(seqs), T), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(seqs), T), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            ids[i, T - len(s):] = torch.tensor(s, dtype=torch.long, device=device)
            attn[i, T - len(s):] = 1
        return ids, attn

    # -------------------------------------------------------------- generation
    @torch.no_grad()
    def generate(self, prompts, max_new_tokens: int = 200, temperature: float = 0.8,
                 top_p: float = 0.95, seed: int = 42, steering=None,
                 batch_size: int = 8, do_sample: bool = True, repetition_penalty: float = 1.0):
        """Generate continuations for a list of prompt strings."""
        out = []
        torch.manual_seed(int(seed))
        np.random.seed(int(seed) % (2 ** 32 - 1))
        for s in range(0, len(prompts), batch_size):
            chunk = prompts[s:s + batch_size]
            enc = self.tokenizer(chunk, return_tensors="pt", padding=True,
                                 truncation=True, max_length=self.max_length)
            device = next(self.model.parameters()).device
            ids = enc["input_ids"].to(device)
            attn = enc["attention_mask"].to(device)
            with self.steering_context(steering):
                gen = self.model.generate(
                    input_ids=ids,
                    attention_mask=attn,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    temperature=temperature if do_sample else 1.0,
                    top_p=top_p,
                    top_k=0,
                    repetition_penalty=repetition_penalty,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            prompt_len = ids.shape[1]
            for i, row in enumerate(gen):
                new_ids = row[prompt_len:].tolist()
                text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
                out.append({
                    "prompt": chunk[i],
                    "text": text,
                    "n_new_tokens": len(new_ids),
                })
            del gen, ids, attn
            torch.cuda.empty_cache()
        return out

    # ----------------------------------------------------------------- scoring
    @torch.no_grad()
    def next_token_logits(self, prompts, batch_size: int = 8, steering=None):
        """Logits of the first generated token for each prompt."""
        res = []
        for s in range(0, len(prompts), batch_size):
            chunk = prompts[s:s + batch_size]
            enc = self.tokenizer(chunk, return_tensors="pt", padding=True,
                                 truncation=True, max_length=self.max_length)
            device = next(self.model.parameters()).device
            ids = enc["input_ids"].to(device)
            attn = enc["attention_mask"].to(device)
            with self.steering_context(steering):
                out = self.model(input_ids=ids, attention_mask=attn, use_cache=False)
            res.append(out.logits[:, -1, :].float().cpu().numpy())
            del out
            torch.cuda.empty_cache()
        return np.concatenate(res, axis=0)

    @torch.no_grad()
    def continuation_logprobs(self, prompts, continuations, batch_size: int = 8,
                              steering=None):
        """Summed log-probability of each continuation given its prompt.

        Computed efficiently: the backbone runs once, the LM head is applied only
        at the positions that predict continuation tokens.

        prompts       : list[str]
        continuations : list[list[str]] -> [N, K]
        returns       : np.ndarray [N, K] of summed log-probs
        """
        N = len(prompts)
        K = len(continuations[0])
        prompt_ids = [self.tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts]
        cont_ids = [[self.tokenizer(c, add_special_tokens=False)["input_ids"]
                     for c in continuations[i]] for i in range(N)]
        results = np.full((N, K), np.nan, dtype=np.float64)
        flat = [(i, k) for i in range(N) for k in range(K)]
        pad_id = self.tokenizer.pad_token_id

        for s in range(0, len(flat), batch_size):
            chunk = flat[s:s + batch_size]
            seqs, metas = [], []
            for (i, k) in chunk:
                seq = list(prompt_ids[i]) + list(cont_ids[i][k])
                if len(seq) > self.max_length:
                    seq = seq[-self.max_length:]
                seqs.append(seq)
                metas.append((i, k, len(seq) - len(cont_ids[i][k])))
            ids, attn = self._pad_batch(seqs, pad_id)
            T = ids.shape[1]
            with self.steering_context(steering):
                hidden = self.model.model(input_ids=ids, attention_mask=attn,
                                          use_cache=False).last_hidden_state
            # positions needed: for each sequence, [prompt_len-1 .. T-2]
            max_c = max(len(cont_ids[i][k]) for (i, k) in chunk)
            pos_logits = []
            for j, (i, k, plen) in enumerate(metas):
                c = len(cont_ids[i][k])
                positions = list(range(plen - 1, plen - 1 + c))
                pos_logits.append((j, positions, cont_ids[i][k]))
            # gather hidden states per sequence and apply the LM head in one go
            hs, idx_map = [], []
            for j, positions, _ in pos_logits:
                for p in positions:
                    hs.append(hidden[j, p, :])
                    idx_map.append(j)
            if not hs:
                continue
            H = torch.stack(hs)                          # [M, H]
            # The backbone returns the residual stream *before* the final
            # RMSNorm; apply it before the unembedding exactly as the model does.
            norm = getattr(self.model.model, "norm", None)
            if norm is not None:
                H = norm(H)
            logits = self.model.lm_head(H).float()       # [M, V]
            logp = torch.log_softmax(logits, dim=-1)
            ptr = 0
            for j, positions, tokids in pos_logits:
                lp = 0.0
                for tok in tokids:
                    lp += float(logp[ptr, tok])
                    ptr += 1
                i, k, _ = metas[j]
                results[i, k] = lp
            del hidden, H, logits, logp, ids, attn
            torch.cuda.empty_cache()
        return results

    @torch.no_grad()
    def score_choice(self, prompts, choices, batch_size: int = 8, steering=None):
        """Choice probabilities from summed log-probs of each option.

        prompts : list[str]
        choices : list[list[str]] (same number of options per prompt)
        returns : np.ndarray [N, K] log-probabilities (choice_probabilities()
                  in rating.py applies a softmax).
        """
        return self.continuation_logprobs(prompts, choices, batch_size=batch_size,
                                          steering=steering)

    @torch.no_grad()
    def token_probabilities(self, prompts, token_strings, batch_size: int = 8,
                            steering=None):
        """Probability of the first token of each candidate string at the next position.

        returns: np.ndarray [N, len(token_strings)] of probabilities (softmax over
        the full vocabulary, so values are tiny and comparable).
        """
        first_ids = []
        for t in token_strings:
            ids = self.tokenizer(" " + t, add_special_tokens=False)["input_ids"]
            first_ids.append(ids[0] if ids else self.tokenizer.eos_token_id)
        res = []
        logits = self.next_token_logits(prompts, batch_size=batch_size, steering=steering)
        for i in range(len(prompts)):
            row = logits[i].astype(np.float64)
            m = row.max()
            logsumexp = m + np.log(np.exp(row - m).sum())
            res.append([float(np.exp(row[tid] - logsumexp)) for tid in first_ids])
        return np.asarray(res)

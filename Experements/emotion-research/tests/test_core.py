"""CPU tests for the core pipeline: hooks, vector construction, debiasing.

A tiny randomly-initialised Qwen3 model is used so that hook behaviour can be
checked against a manual reference computation without a GPU.
"""
import os
import sys

import numpy as np
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, "/work/emotion-research")

from src.model.hooks import ResidualPooler, SteeringHook
from src.vectors.construction import build_vectors, compare_start_positions, layer_statistics
from src.vectors.debiasing import debias_layer, pca_fit, project_out


@pytest.fixture(scope="module")
def tiny_model():
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=128,
    )
    model = Qwen3ForCausalLM(cfg)
    model.eval()
    return model


def test_pooler_matches_manual(tiny_model):
    torch.manual_seed(0)
    input_ids = torch.randint(0, 100, (2, 30))
    attn = torch.ones_like(input_ids)
    attn[1, 25:] = 0  # padding
    n_layers = len(tiny_model.model.layers)
    with torch.no_grad():
        out = tiny_model(input_ids=input_ids, attention_mask=attn,
                         output_hidden_states=True, use_cache=False)
    hs = out.hidden_states  # tuple of n_layers+1
    pooler = ResidualPooler(tiny_model.model.layers, n_layers, starts=(10, 0))
    pooler.set_masks(attn)
    with torch.no_grad(), pooler:
        tiny_model.model(input_ids=input_ids, attention_mask=attn, use_cache=False)
    mask = attn[0].bool()
    # transformers >=5 exposes pre-norm block outputs only for blocks 0..n-2
    for layer in range(n_layers - 1):
        h = hs[layer + 1][0].float()  # [T, H] story 0
        for start in (10, 0):
            manual = h[start:][mask[start:]].mean(dim=0)
            got = pooler.pooled[start][layer][0]
            assert torch.allclose(manual, got, atol=1e-4), (layer, start)

    # last block: verify against the raw tensor captured by another hook
    rec = {}

    def record(module, args, output):
        rec["h"] = output[0] if isinstance(output, tuple) else output

    handle = tiny_model.model.layers[n_layers - 1].register_forward_hook(record)
    with torch.no_grad():
        tiny_model.model(input_ids=input_ids, attention_mask=attn, use_cache=False)
    handle.remove()
    h = rec["h"][0].float()
    for start in (10, 0):
        manual = h[start:][mask[start:]].mean(dim=0)
        got = pooler.pooled[start][n_layers - 1][0]
        assert torch.allclose(manual, got, atol=1e-4), (n_layers - 1, start)


def test_steering_hook_math(tiny_model):
    torch.manual_seed(1)
    input_ids = torch.randint(0, 100, (1, 12))
    with torch.no_grad():
        base = tiny_model.model(input_ids=input_ids, use_cache=False).last_hidden_state
    layer = 2
    d = torch.randn(64)
    d = d / d.norm()

    class Recorder:
        def __init__(self):
            self.h = None

        def __call__(self, module, args, output):
            self.h = output[0] if isinstance(output, tuple) else output

    rec = Recorder()
    alpha = 0.1
    handle = tiny_model.model.layers[layer].register_forward_hook(rec)
    with torch.no_grad():
        tiny_model.model(input_ids=input_ids, use_cache=False)
    handle.remove()
    h = rec.h
    expected = h + alpha * h.norm(dim=-1, keepdim=True) * d
    hook = SteeringHook(tiny_model.model.layers[layer], d, alpha)
    rec2 = {}

    def record2(module, args, output):
        rec2["h"] = output[0] if isinstance(output, tuple) else output

    with torch.no_grad(), hook:
        # register *after* the steering hook so we see the modified output
        h2 = tiny_model.model.layers[layer].register_forward_hook(record2)
        _ = tiny_model.model(input_ids=input_ids, use_cache=False)
        h2.remove()
    got = rec2["h"]
    assert torch.allclose(expected, got, atol=1e-4), (expected - got).abs().max()


def test_steering_position_modes_with_kv_cache(tiny_model):
    """prompt-only / generated-only steering must respect cached decoding."""
    torch.manual_seed(2)
    ids = torch.randint(1, 100, (1, 8))
    next_ids = torch.randint(1, 100, (1, 1))
    layer = 2
    d = torch.randn(64)
    d = d / d.norm()
    with torch.no_grad():
        base = tiny_model.model(input_ids=ids, use_cache=True)
        base_dec = tiny_model.model(input_ids=next_ids,
                                    past_key_values=base.past_key_values,
                                    use_cache=True)
        # A fresh, unsteered cache for the decode-only checks.
        cache_a = tiny_model.model(input_ids=ids, use_cache=True).past_key_values
        cache_b = tiny_model.model(input_ids=ids, use_cache=True).past_key_values

    # Prompt-only steering changes the prefill but not the cached decode step.
    with torch.no_grad(), SteeringHook(tiny_model.model.layers[layer], d, 0.5,
                                       position_mode="prefill"):
        pre = tiny_model.model(input_ids=ids, use_cache=True)
        dec = tiny_model.model(input_ids=next_ids,
                               past_key_values=cache_a, use_cache=True)
    assert not torch.allclose(pre.last_hidden_state, base.last_hidden_state, atol=1e-5)
    assert torch.allclose(dec.last_hidden_state, base_dec.last_hidden_state, atol=1e-5)

    # Generated-only steering leaves the prefill intact and changes the decode step.
    with torch.no_grad(), SteeringHook(tiny_model.model.layers[layer], d, 0.5,
                                       position_mode="decode"):
        pre2 = tiny_model.model(input_ids=ids, use_cache=True)
        dec2 = tiny_model.model(input_ids=next_ids,
                                past_key_values=cache_b, use_cache=True)
    assert torch.allclose(pre2.last_hidden_state, base.last_hidden_state, atol=1e-5)
    assert not torch.allclose(dec2.last_hidden_state, base_dec.last_hidden_state, atol=1e-5)


def test_continuation_logprobs_applies_final_norm(tiny_model):
    """The LM head must receive the final RMSNorm-ed hidden state."""
    from src.evaluation.runner import GenerationRunner
    import torch.nn.functional as F

    class Tok:
        pad_token = "<pad>"
        pad_token_id = 0
        eos_token = "<eos>"
        eos_token_id = 0
        padding_side = "left"

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1 + (ord(c) % 100) for c in str(text)]}

    tok = Tok()
    prompt, continuation = "hello", "world"
    p_ids = tok(prompt)["input_ids"]
    c_ids = tok(continuation)["input_ids"]
    with torch.no_grad():
        out = tiny_model(input_ids=torch.tensor([p_ids + c_ids]), use_cache=False)
    logp = F.log_softmax(out.logits[0].float(), dim=-1)
    expected = sum(float(logp[len(p_ids) - 1 + i, token])
                   for i, token in enumerate(c_ids))
    runner = GenerationRunner(tiny_model, tok)
    got = runner.continuation_logprobs([prompt], [[continuation]], batch_size=1)
    assert np.allclose(got[0, 0], expected, atol=1e-3), (got[0, 0], expected)


def test_build_vectors_math():
    rng = np.random.default_rng(0)
    E, L, D = 5, 3, 8
    sums = rng.normal(size=(E, L, D))
    counts = np.array([10, 10, 10, 10, 10])
    means, gm, vec = build_vectors(sums, counts, [f"e{i}" for i in range(E)])
    assert np.allclose(means, sums / 10)
    assert np.allclose(gm, means.mean(axis=0))
    assert np.allclose(vec, means - gm[None])
    assert np.allclose(vec.sum(axis=0), 0, atol=1e-10)  # vectors sum to zero per layer
    stats = layer_statistics(vec, means, [f"e{i}" for i in range(E)])
    assert len(stats) == L
    sens = compare_start_positions(vec, vec * 0.9, [f"e{i}" for i in range(E)])
    assert all(s["mean_cosine_between_vectors"] > 0.99 for s in sens)


def test_debias_removes_component():
    rng = np.random.default_rng(0)
    D = 32
    comp = rng.normal(size=D)
    comp /= np.linalg.norm(comp)
    # neutral activations concentrated along comp + noise
    N = 200
    X = np.outer(rng.normal(size=N), comp) * 5 + rng.normal(size=(N, D)) * 0.1
    V = rng.normal(size=(7, D))
    V[:, :] += comp[None] * 3
    before = np.abs(V @ comp).max()
    res = debias_layer(V, X, variance_threshold=0.5)
    after = np.abs(res["vectors"] @ comp).max()
    assert after < 0.05 * before, (before, after)
    assert res["n_components"] >= 1
    comps, ratio, cum, k = pca_fit(X)
    assert k >= 1
    assert project_out(V, comps).shape == V.shape

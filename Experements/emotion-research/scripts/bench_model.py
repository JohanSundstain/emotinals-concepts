"""Pilot benchmark: load Qwen3-32B-FP8 in transformers, measure VRAM/speed.

Run inside the GPU container:
    docker exec emotion-work python3 /work/emotion-research/scripts/bench_model.py
"""
import json
import os
import random
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("MODEL_PATH", "/app/model")
DATA = "/work/Dataset/emotion_dataset_generator/data_full/stories.jsonl"
OUT = "/work/emotion-research/results/00_environment"


def main():
    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    print("tokenizer vocab:", len(tok), flush=True)

    lines = open(DATA, encoding="utf-8", errors="replace").read().splitlines()
    rng = random.Random(0)
    recs = [json.loads(lines[i]) for i in rng.sample(range(len(lines)), 512)]

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        dtype="auto",
        device_map="auto",
        max_memory={0: "29GiB", 1: "29GiB", "cpu": "40GiB"},
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model.eval()
    load_s = time.time() - t0
    print("loaded in %.1fs" % load_s, flush=True)
    print("hf_device_map:", getattr(model, "hf_device_map", None), flush=True)
    print("dtype:", model.dtype, flush=True)

    lin = model.model.layers[0].self_attn.q_proj
    print("q_proj type:", type(lin).__name__, flush=True)

    n_layers = len(model.model.layers)
    hidden = model.config.hidden_size
    print("n_layers:", n_layers, "hidden:", hidden, "heads:", model.config.num_attention_heads, flush=True)

    captured = {}

    def mk_hook(idx):
        def hook(module, args, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[idx] = h.detach()
        return hook

    for i in range(n_layers):
        model.model.layers[i].register_forward_hook(mk_hook(i))

    def run_one_batch(texts, label):
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024)
        ids = enc["input_ids"].cuda()
        pad_mask = enc["attention_mask"].cuda()
        captured.clear()
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            model(input_ids=ids, attention_mask=pad_mask, use_cache=False)
        torch.cuda.synchronize()
        dt = time.time() - t0
        ntok = int(pad_mask.sum())
        print(
            "%s: batch=%d tokens=%d time=%.3fs -> %.0f tok/s; captured=%d shape=%s"
            % (label, len(texts), ntok, dt, ntok / dt, len(captured), tuple(captured[0].shape)),
            flush=True,
        )
        return ntok / dt

    texts = [r["story"] for r in recs]
    for B in (1, 8, 16, 32, 64):
        run_one_batch(texts[:B], "bs%d" % B)

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    total = 0
    B = 64
    for s in range(0, 512, B):
        chunk = sorted_texts[s:s + B]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024)
        ids = enc["input_ids"].cuda()
        pad_mask = enc["attention_mask"].cuda()
        captured.clear()
        with torch.no_grad():
            model(input_ids=ids, attention_mask=pad_mask, use_cache=False)
        total += int(pad_mask.sum())
    torch.cuda.synchronize()
    dt = time.time() - t0
    print("BULK 512 stories: %d tokens in %.2fs -> %.0f tok/s" % (total, dt, total / dt), flush=True)
    print("peak VRAM GiB:", {i: round(torch.cuda.max_memory_allocated(i) / 2**30, 1)
                             for i in range(torch.cuda.device_count())}, flush=True)

    meta = {
        "model_path": MODEL,
        "load_seconds": load_s,
        "n_layers": n_layers,
        "hidden_size": hidden,
        "num_attention_heads": model.config.num_attention_heads,
        "num_kv_heads": model.config.num_key_value_heads,
        "dtype": str(model.dtype),
        "hf_device_map": {str(k): str(v) for k, v in (getattr(model, "hf_device_map", {}) or {}).items()},
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "bulk_tokens_per_s": total / dt,
        "q_proj_type": type(lin).__name__,
    }
    json.dump(meta, open(os.path.join(OUT, "bench_model.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "bench_model.json"))


if __name__ == "__main__":
    main()

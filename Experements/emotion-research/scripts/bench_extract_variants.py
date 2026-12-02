"""Compare extraction throughput: device_map across 2 GPUs vs single GPU + CPU offload."""
import json
import os
import random
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/work/emotion-research")
from src.extraction.activations import extract_pooled_batch

MODEL = "/app/model"
DATA = "/work/Dataset/emotion_dataset_generator/data_full/stories.jsonl"


def bench(label, max_memory, batch_sizes=(64, 96, 128)):
    tok = AutoTokenizer.from_pretrained(MODEL)
    torch.cuda.empty_cache()
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype="auto", device_map="auto", max_memory=max_memory,
        low_cpu_mem_usage=True, attn_implementation="sdpa")
    model.eval()
    print(f"[{label}] load {time.time()-t0:.1f}s devmap=", flush=True)
    print(f"[{label}] devmap summary:", {k: v for k, v in list(model.hf_device_map.items())[:3]}, "...", flush=True)
    lines = open(DATA, encoding="utf-8", errors="replace").read().splitlines()
    rng = random.Random(0)
    recs = [json.loads(lines[i]) for i in rng.sample(range(len(lines)), 512)]
    seqs = [tok(r["story"], add_special_tokens=True)["input_ids"] for r in recs]
    # warmup
    extract_pooled_batch(model, tok, seqs[:8], 64)
    for B in batch_sizes:
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        s = 0
        total = 0
        t0 = time.time()
        while s < len(order):
            chunk = [seqs[i] for i in order[s:s + B]]
            extract_pooled_batch(model, tok, chunk, 64)
            total += sum(len(x) for x in chunk)
            s += B
        dt = time.time() - t0
        print(f"[{label}] bs={B}: {total} tokens {dt:.2f}s -> {total/dt:.0f} tok/s", flush=True)
    print(f"[{label}] peak VRAM:", {i: round(torch.cuda.max_memory_allocated(i)/2**30, 1)
                                     for i in range(torch.cuda.device_count())}, flush=True)
    del model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    if mode in ("both", "multi"):
        bench("2gpu", {0: "29GiB", 1: "29GiB", "cpu": "40GiB"})
    if mode in ("both", "single"):
        bench("1gpu+offload", {1: "30GiB", "cpu": "40GiB"})

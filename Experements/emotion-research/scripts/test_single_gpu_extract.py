"""Test extraction throughput with a single GPU + CPU offload (sharded-parallel plan)."""
import json
import random
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/work/emotion-research")
from src.extraction.activations import extract_pooled_batch

MODEL = "/app/model"
DATA = "/work/Dataset/emotion_dataset_generator/data_full/stories.jsonl"
GPU = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MEM = sys.argv[2] if len(sys.argv) > 2 else "26GiB"
B = int(sys.argv[3]) if len(sys.argv) > 3 else 64

tok = AutoTokenizer.from_pretrained(MODEL)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype="auto", device_map="auto", max_memory={GPU: MEM, "cpu": "60GiB"},
    low_cpu_mem_usage=True, attn_implementation="sdpa")
model.eval()
print(f"load {time.time()-t0:.1f}s", flush=True)
devmap = model.hf_device_map
from collections import Counter
print("devmap counts:", Counter(devmap.values()), flush=True)
print("first/last:", list(devmap.items())[:2], list(devmap.items())[-2:], flush=True)

lines = open(DATA, encoding="utf-8", errors="replace").read().splitlines()
rng = random.Random(0)
recs = [json.loads(lines[i]) for i in rng.sample(range(len(lines)), 256)]
seqs = [tok(r["story"], add_special_tokens=True)["input_ids"] for r in recs]
extract_pooled_batch(model, tok, seqs[:8], 64)  # warmup
order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
total = 0
t0 = time.time()
for s in range(0, len(order), B):
    chunk = [seqs[i] for i in order[s:s + B]]
    extract_pooled_batch(model, tok, chunk, 64)
    total += sum(len(x) for x in chunk)
dt = time.time() - t0
print("THROUGHPUT: %d tokens %.2fs -> %.0f tok/s (bs=%d)" % (total, dt, total / dt, B), flush=True)
print("peak VRAM:", {i: round(torch.cuda.max_memory_allocated(i) / 2**30, 1)
                     for i in range(torch.cuda.device_count())}, flush=True)

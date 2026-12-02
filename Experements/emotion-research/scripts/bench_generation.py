"""Benchmark decode throughput of Qwen3-32B-FP8 on this 2x RTX 5090 setup.

Decode is memory-bound and, with FP8 Triton/grouped_mm kernels, strongly
batch-size dependent.  This script finds the batch size that maximises tokens/s
and reports where the modules live (GPU vs CPU offload), so the generation-heavy
stages can be configured sensibly.

    python3 scripts/bench_generation.py [--batches 1,8,32,64] [--new-tokens 64]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, "/work/emotion-research")

from src.utils.common import load_configs, now_iso, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="1,8,32,64,128")
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--n-prompts", type=int, default=128)
    ap.add_argument("--out", default="/work/emotion-research/results/00_environment/generation_bench.json")
    args = ap.parse_args()
    cfg = load_configs()
    import torch
    from src.evaluation.runner import GenerationRunner, format_chat
    from src.model.loader import load_model

    lm = load_model(cfg["model"])
    tok = lm.tokenizer
    devmap = getattr(lm.model, "hf_device_map", {}) or {}
    print("device map:", Counter(str(v) for v in devmap.values()), flush=True)
    runner = GenerationRunner(lm.model, tok)
    base = ("Ты пишешь короткий нейтральный текст на русском языке. "
            "Опиши в двух-трёх предложениях обычный день человека.")
    prompts = [format_chat(tok, [{"role": "system", "content": base},
                                 {"role": "user", "content": f"Вариант {i}: опиши утро."}])
               for i in range(args.n_prompts)]
    results = []
    for b in [int(x) for x in args.batches.split(",")]:
        chunk = prompts[: b if b < len(prompts) else len(prompts)]
        torch.cuda.synchronize()
        t0 = time.time()
        gens = runner.generate(chunk, max_new_tokens=args.new_tokens, temperature=0.8,
                               top_p=0.95, seed=1, batch_size=b)
        torch.cuda.synchronize()
        dt = time.time() - t0
        ntok = sum(g["n_new_tokens"] for g in gens)
        rec = {"batch_size": b, "n_sequences": len(chunk), "new_tokens": ntok,
               "seconds": round(dt, 2),
               "tokens_per_second": round(ntok / dt, 1),
               "seconds_per_token_per_sequence": round(dt / max(args.new_tokens, 1), 4)}
        print(rec, flush=True)
        results.append(rec)
    best = max(results, key=lambda r: r["tokens_per_second"])
    out = {"created_at": now_iso(), "device_map_counts": dict(Counter(str(v) for v in devmap.values())),
           "results": results, "best": best,
           "note": ("Decode throughput vs batch size; with FP8 Triton kernels the "
                    "per-token cost at small batches is dominated by kernel overhead."),
           "vram_gib": {str(i): round(torch.cuda.max_memory_allocated(i) / 2**30, 2)
                        for i in range(torch.cuda.device_count())}}
    save_json(out, args.out)
    print("best:", best, flush=True)


if __name__ == "__main__":
    main()

"""Stage 1b — pooled activations for evaluation corpora (neutral / validation).

Runs the HF model directly (not the API).  Corpora are streamed from JSONL,
processed in batches, and every batch is written to a small shard that is
merged into the final ``<corpus>.npz`` only after the whole corpus is done.
The stage is therefore resumable at batch granularity and never keeps a large
activation array in memory.

Each corpus JSONL record must have ``text``; optional ``id``, ``emotion``,
``labels``.

Output per corpus (``results/04_corpora_activations/``):
    <name>.npz      pooled_0/pooled_50 float16 [N, L, D], n_tokens, ids,
                    emotions, labels, layer_indices
    <name>_0.npy    float16 [N, L, D] plain array (memory-mappable by Stage 3)
    <name>_50.npy

Usage:
    python3 scripts/01b_extract_corpora.py --inputs neutral=data/neutral/neutral.jsonl
    python3 scripts/01b_extract_corpora.py          # all configured corpora
    python3 scripts/01b_extract_corpora.py --resume
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.extraction.activations import extract_pooled_batch  # noqa: E402
from src.model.loader import load_model  # noqa: E402
from src.utils.checkpoint import (CheckpointConfigMismatch, CheckpointManager,  # noqa: E402
                                  StopFlag, StopRequested, atomic_save_npz,
                                  atomic_write_json, atomic_write_bytes,
                                  stage_checkpoint_dir)
from src.utils.common import (environment_info, iter_jsonl, load_configs,  # noqa: E402
                              model_path, now_iso, results_root, resolve_path,
                              sha256_file)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", default=None,
                    help="name=path[,name=path...] JSONL corpora with a 'text' field")
    ap.add_argument("--out", default=None)
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-per-corpus", type=int, default=0)
    ap.add_argument("--save-every-batches", type=int, default=5)
    ap.add_argument("--layers", default="all")
    ap.add_argument("--single-gpu", action="store_true")
    ap.add_argument("--gpu-memory", default="27GiB")
    ap.add_argument("--resume", dest="resume", action="store_true", default=True)
    ap.add_argument("--fresh", dest="resume", action="store_false")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def _default_inputs(cfg) -> list[tuple[str, str]]:
    root = os.path.dirname(ROOT)
    candidates = {
        "neutral": os.path.join(ROOT, "data", "neutral", "neutral.jsonl"),
        "validation_generated": os.path.join(ROOT, "data", "validation",
                                             "validation_generated.jsonl"),
        "goemotions_ru": os.path.join(ROOT, "data", "validation", "goemotions_ru.jsonl"),
        "goemotions_en": os.path.join(ROOT, "data", "validation", "goemotions_en.jsonl"),
    }
    return [(name, path) for name, path in candidates.items() if os.path.exists(path)]


def _parse_layers(spec: str, n_layers: int) -> list[int]:
    if str(spec).strip().lower() in ("all", "*", ""):
        return list(range(n_layers))
    layers = sorted({int(x) for x in str(spec).split(",") if x.strip()})
    if min(layers) < 0 or max(layers) >= n_layers:
        raise ValueError(f"layers out of range: {layers}")
    return layers


def _save_npy_atomic(path: str, array: np.ndarray) -> None:
    import io

    buf = io.BytesIO()
    np.save(buf, array, allow_pickle=False)
    atomic_write_bytes(path, buf.getvalue())


def _load_shards(shard_dir: str) -> list[dict]:
    parts = []
    if not os.path.isdir(shard_dir):
        return parts
    for name in sorted(os.listdir(shard_dir)):
        if not name.endswith(".npz") or ".partial." in name:
            continue
        path = os.path.join(shard_dir, name)
        try:
            z = np.load(path, allow_pickle=True)
            parts.append({
                "path": path,
                "ids": [str(x) for x in z["ids"]],
                "emotions": [str(x) for x in z["emotions"]],
                "labels": [str(x) for x in z["labels"]] if "labels" in z.files
                          else [""] * len(z["ids"]),
                "n_tokens": np.asarray(z["n_tokens"], dtype=np.int32),
                **{k: z[k] for k in z.files if k.startswith("pooled_")},
            })
        except Exception as exc:  # noqa: BLE001
            print(f"[corpora] ignoring unreadable shard {path}: {exc}", flush=True)
    return parts


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_configs(args.config_dir)
    res_root = resolve_path(args.results_root) if args.results_root else results_root(cfg)
    out_dir = resolve_path(args.out) if args.out else os.path.join(
        res_root, "04_corpora_activations")
    os.makedirs(out_dir, exist_ok=True)

    specs = []
    if args.inputs:
        for item in args.inputs.split(","):
            name, path = item.split("=", 1)
            specs.append((name.strip(), resolve_path(path.strip())))
    else:
        specs = _default_inputs(cfg)
    if not specs:
        print("[error] no corpora to process (pass --inputs name=path)", file=sys.stderr)
        return 2
    if args.dry_run:
        print(json.dumps({"inputs": specs, "out": out_dir}, ensure_ascii=False, indent=2))
        return 0

    model_cfg = dict(cfg["model"])
    if args.model_path:
        model_cfg["local_path"] = args.model_path
    if args.single_gpu:
        model_cfg["load"] = dict(model_cfg.get("load", {}))
        model_cfg["load"]["max_memory"] = {0: args.gpu_memory, "cpu": "60GiB"}
    try:
        lm = load_model(model_cfg)
    except Exception as exc:  # noqa: BLE001
        print(f"[error] could not load model: {exc}", file=sys.stderr)
        return 2
    arch = lm.architecture
    n_layers = int(arch["num_hidden_layers"])
    layers = _parse_layers(args.layers, n_layers)
    tok = lm.tokenizer
    max_length = int(cfg["data"]["extraction"].get("max_length", 1024))
    print(f"[corpora] model loaded in {lm.load_seconds:.1f}s; layers {layers[:3]}"
          f"{'...' if len(layers) > 3 else ''}", flush=True)

    meta = {"experiment_id": "01b_extract_corpora", "created_at": now_iso(),
            "model": {**arch, **lm.meta}, "layers": layers,
            "corpora": [], "environment": environment_info()}
    status = "completed"
    overall_start = time.time()

    with StopFlag() as stop:
        for name, path in specs:
            if not os.path.exists(path):
                print(f"[skip] {name}: {path} not found", flush=True)
                continue
            out_npz = os.path.join(out_dir, f"{name}.npz")
            shard_dir = os.path.join(out_dir, "partial", name)
            os.makedirs(shard_dir, exist_ok=True)
            model_dir = (resolve_path(args.model_path) if args.model_path
                         else model_path(cfg))
            compat = {
                "corpus": os.path.abspath(path),
                "layers": layers,
                "max_length": max_length,
                "model_config_sha256": (sha256_file(os.path.join(
                    model_dir, "config.json"))
                    if os.path.exists(os.path.join(model_dir, "config.json")) else None),
            }
            manager = CheckpointManager(
                "corpora_" + name, "corpora/" + name,
                stage_checkpoint_dir(res_root, "corpora") + "/" + name,
                config=cfg, compat_config=compat,
                compute={"batch_size": args.batch_size, "layers": layers},
                save_every_batches=args.save_every_batches,
            )
            if args.force or not args.resume:
                manager.reset(archive=True)
                if os.path.isdir(shard_dir) and os.listdir(shard_dir):
                    archive = os.path.join(os.path.dirname(shard_dir), "archive",
                                           f"{name}_{time.strftime('%Y%m%dT%H%M%S')}")
                    os.makedirs(os.path.dirname(archive), exist_ok=True)
                    os.replace(shard_dir, archive)
                    os.makedirs(shard_dir, exist_ok=True)
            try:
                state = manager.load(require_config_match=not args.force)
            except CheckpointConfigMismatch as exc:
                print(f"[error] {exc}", file=sys.stderr)
                return 3
            if state and state.get("status") == "completed" and os.path.exists(out_npz) \
                    and args.resume:
                print(f"[skip] {name}: already completed", flush=True)
                meta["corpora"].append({"name": name, "status": "skipped",
                                        "output": out_npz})
                continue

            # Resume: rebuild the processed id set from existing shards.
            done_ids = set(manager.processed_ids())
            for part in _load_shards(shard_dir):
                done_ids.update(part["ids"])
                manager.mark_processed(part["ids"])

            n_records = 0
            n_short = 0
            t0 = time.time()
            batch: list[dict] = []
            shard_index = len(_load_shards(shard_dir))
            total_written = sum(len(p["ids"]) for p in _load_shards(shard_dir))
            for rec in iter_jsonl(path):
                if args.max_per_corpus and n_records >= args.max_per_corpus:
                    break
                rid = str(rec.get("id", f"{name}_{n_records}"))
                n_records += 1
                if rid in done_ids:
                    continue
                batch.append({"record": rec, "id": rid})
                if len(batch) < args.batch_size:
                    continue
                _process_batch(batch, name, shard_index, shard_dir, lm, tok, layers,
                               max_length, manager)
                total_written += len(batch)
                shard_index += 1
                batch = []
                manager.save(batch_index=shard_index)
                if stop.check(f"corpora {name}"):
                    status = "interrupted"
                    break
            if batch and status == "completed":
                _process_batch(batch, name, shard_index, shard_dir, lm, tok, layers,
                               max_length, manager)
                total_written += len(batch)
                shard_index += 1
                batch = []
                manager.save(batch_index=shard_index)
            if status == "interrupted":
                manager.interrupt()
                break

            parts = _load_shards(shard_dir)
            if not parts:
                print(f"[warn] {name}: no batches produced", flush=True)
                continue
            ids = [x for p in parts for x in p["ids"]]
            emotions = [x for p in parts for x in p["emotions"]]
            labels = [x for p in parts for x in p["labels"]]
            n_tokens = np.concatenate([p["n_tokens"] for p in parts])
            arrays = {
                "n_tokens": n_tokens,
                "ids": np.asarray(ids, dtype=object),
                "emotions": np.asarray(emotions, dtype=object),
                "labels": np.asarray(labels, dtype=object),
                "layer_indices": np.asarray(layers, dtype=np.int32),
            }
            for start in (0, 50):
                key = f"pooled_{start}"
                if key not in parts[0]:
                    continue
                arr = np.concatenate([p[key] for p in parts], axis=0).astype(np.float16)
                arrays[key] = arr
                _save_npy_atomic(os.path.join(out_dir, f"{name}_{start}.npy"), arr)
            atomic_save_npz(out_npz, arrays, compressed=False, backup=True)
            n_short = int((n_tokens <= 50).sum())
            manager.complete(extra={"n_texts": len(ids), "n_shards": len(parts)})
            meta["corpora"].append({"name": name, "path": path, "n_texts": len(ids),
                                    "n_le_50_tokens": n_short,
                                    "seconds": round(time.time() - t0, 2),
                                    "output": out_npz})
            print(f"[{name}] done: {len(ids)} texts, <=50 tokens: {n_short}, "
                  f"{time.time() - t0:.1f}s", flush=True)

    meta["status"] = status
    meta["total_seconds"] = round(time.time() - overall_start, 1)
    atomic_write_json(meta, os.path.join(out_dir, "meta.json"))
    if status == "completed":
        atomic_write_json({"stage": "corpora", "status": "completed",
                           "completed_at": now_iso(), "output_dir": out_dir,
                           "corpora": [c["name"] for c in meta["corpora"]]},
                          os.path.join(out_dir, "_stage_complete.json"))
        print("wrote", out_dir, flush=True)
        return 0
    print("[corpora] interrupted; rerun with --resume", file=sys.stderr)
    return 130


def _process_batch(batch, name, shard_index, shard_dir, lm, tok, layers, max_length,
                   manager) -> None:
    texts = [item["record"]["text"] for item in batch]
    seqs = [tok(t, add_special_tokens=True, truncation=True,
                max_length=max_length)["input_ids"] for t in texts]
    res = extract_pooled_batch(lm.model, tok, seqs, lm.architecture["num_hidden_layers"],
                               starts=(50, 0), layer_indices=layers)
    arrays = {
        "pooled_50": res["pooled_50"].transpose(1, 0, 2).astype(np.float16),
        "pooled_0": res["pooled_0"].transpose(1, 0, 2).astype(np.float16),
        "n_tokens": np.asarray(res["n_tokens"], dtype=np.int32),
        "ids": np.asarray([item["id"] for item in batch], dtype=object),
        "emotions": np.asarray([
            str(item["record"].get("emotion", "")) for item in batch], dtype=object),
        "labels": np.asarray([
            "|".join(item["record"].get("labels") or []) for item in batch],
            dtype=object),
        "layer_indices": np.asarray(layers, dtype=np.int32),
    }
    path = os.path.join(shard_dir, f"batch_{shard_index:05d}.npz")
    atomic_save_npz(path, arrays, compressed=False, backup=True)
    manager.mark_processed([item["id"] for item in batch])


if __name__ == "__main__":
    raise SystemExit(main())

"""Stage 1 — extract residual-stream activations for every story.

The implementation is streaming and resumable: the dataset is indexed by byte
offset (texts stay on disk), stories are processed in small emotion groups, a
partial group checkpoint is written every ``--save-every-batches`` batches and
the manifest records the ids of every processed story.  See
``docs/CHECKPOINTING.md``.

Two output modes (``--mode``):

* ``sums`` (default) — per-emotion sums and counts per layer.  This is enough
  to build emotion vectors exactly (Stage 2) and keeps memory/disk small.
* ``per_story`` — every story's pooled vector ``h_{i,l}`` for the selected
  layers, written to ``per_story/part_XXXXXX.npz`` (float16).  This is the
  literal Stage I artifact and is large on disk.

Examples::

    python3 scripts/01_extract_activations.py --dry-run
    python3 scripts/01_extract_activations.py --batch-size 32
    python3 scripts/01_extract_activations.py --resume
    python3 scripts/01_extract_activations.py --layers 24,32,40 --emotions afraid,calm
    CUDA_VISIBLE_DEVICES=0 python3 scripts/01_extract_activations.py \
        --shard 0 --nshards 2 --single-gpu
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

from src.data.stories import StoryIndex, load_or_build_index  # noqa: E402
from src.extraction.streaming import StreamingExtractor  # noqa: E402
from src.model.loader import load_model  # noqa: E402
from src.utils.checkpoint import (CheckpointConfigMismatch, CheckpointManager,  # noqa: E402
                                  StopFlag, StopRequested, atomic_write_json,
                                  stage_checkpoint_dir)
from src.utils.common import (dataset_path, environment_info, load_configs,  # noqa: E402
                              model_path, now_iso, results_root, set_seed,
                              sha256_file, resolve_path)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=None, help="stage output directory")
    ap.add_argument("--results-root", default=None,
                    help="root for results/checkpoints (default from config)")
    ap.add_argument("--checkpoint-dir", default=None)
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--dataset", default=None, help="override the JSONL dataset path")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--status-filter", default="accepted",
                    help="keep only this record status ('all' keeps everything)")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--save-every-batches", type=int, default=None)
    ap.add_argument("--mode", choices=["sums", "per_story"], default=None)
    ap.add_argument("--layers", default="all",
                    help="'all' or comma-separated block indices")
    ap.add_argument("--emotions", default=None, help="comma-separated emotion filter")
    ap.add_argument("--start-story", type=int, default=0,
                    help="skip this many selected stories")
    ap.add_argument("--limit-stories", type=int, default=0,
                    help="process at most this many selected stories (0 = all)")
    ap.add_argument("--start-token", type=int, default=None,
                    help="pooling start token (default: config, 50)")
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--group-size", type=int, default=None)
    ap.add_argument("--per-story-part-size", type=int, default=256)
    ap.add_argument("--per-story-dtype", default="float16")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--single-gpu", action="store_true")
    ap.add_argument("--gpu-memory", default="27GiB")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--resume", dest="resume", action="store_true", default=True,
                    help="resume from the last checkpoint (default)")
    ap.add_argument("--fresh", dest="resume", action="store_false",
                    help="archive old checkpoints/results and start over")
    ap.add_argument("--force", action="store_true", help="alias for --fresh")
    ap.add_argument("--strict", action="store_true",
                    help="fail on the first invalid dataset record")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, do not load the model")
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)


def _log(quiet: bool):
    def _p(*args, **kwargs):
        if not quiet:
            print(*args, **kwargs)
    return _p


def _parse_layers(spec: str, n_layers: int) -> list[int]:
    spec = (spec or "all").strip().lower()
    if spec in ("all", "*", ""):
        return list(range(n_layers))
    layers = sorted({int(x) for x in spec.split(",") if x.strip()})
    bad = [l for l in layers if l < 0 or l >= n_layers]
    if bad:
        raise ValueError(f"layers out of range 0..{n_layers - 1}: {bad}")
    return layers


def _archive_dir(path: str, label: str) -> str | None:
    """Move an existing directory aside instead of deleting it."""
    if not os.path.isdir(path):
        return None
    stamp = time.strftime("%Y%m%dT%H%M%S")
    archive = os.path.join(os.path.dirname(path), "archive", f"{label}_{stamp}")
    os.makedirs(os.path.dirname(archive), exist_ok=True)
    os.replace(path, archive)
    return archive


def main(argv=None) -> int:
    args = parse_args(argv)
    log = _log(args.quiet)
    cfg = load_configs(args.config_dir)
    set_seed(args.seed)
    data_cfg = cfg["data"]
    ext_cfg = data_cfg.get("extraction", {})
    output_cfg = data_cfg.get("output", {}) or {}

    res_root = resolve_path(args.results_root) if args.results_root else results_root(cfg)
    if args.pilot:
        out_dir = args.out_dir or os.path.join(res_root, "01_pilot")
    else:
        out_dir = args.out_dir or os.path.join(res_root, "01_activations")
    out_dir = resolve_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    tag = "" if args.nshards == 1 else f"_shard{args.shard}"

    # ------------------------------------------------------------------ dataset
    ds_path = resolve_path(args.dataset) if args.dataset else dataset_path(cfg)
    if not os.path.exists(ds_path):
        print(f"[error] dataset not found: {ds_path}\n"
              "Set data.dataset.path in config/data.yaml, export EMOTION_DATASET_PATH, "
              "or pass --dataset.", file=sys.stderr)
        return 2
    status_filter = None if str(args.status_filter).lower() in ("all", "none", "") \
        else args.status_filter
    t0 = time.time()
    index = load_or_build_index(
        ds_path, os.path.join(out_dir, "_index"),
        status_filter=status_filter,
        force=args.force or not args.resume,
        options={"min_story_chars": 1, "require_status": False},
        log=not args.quiet,
    )
    log(f"[stage1] dataset: {ds_path} ({len(index)} stories, "
        f"{len(index.emotion_names)} emotions) indexed in {time.time() - t0:.1f}s")

    # --------------------------------------------------------------- selection
    emotions = index.emotion_names
    if args.emotions:
        wanted = [e.strip() for e in args.emotions.split(",") if e.strip()]
        missing = sorted(set(wanted) - set(emotions))
        if missing:
            print(f"[error] unknown emotions: {missing}", file=sys.stderr)
            return 2
        emotions = [e for e in emotions if e in set(wanted)]
    if args.nshards > 1:
        if not 0 <= args.shard < args.nshards:
            print("[error] --shard must be in [0, nshards)", file=sys.stderr)
            return 2
        emotions = [e for i, e in enumerate(emotions) if i % args.nshards == args.shard]
    if not emotions:
        print("[error] no emotions selected", file=sys.stderr)
        return 2

    selected_rows = index.rows_for_emotions(emotions)
    if args.start_story:
        selected_rows = selected_rows[args.start_story:]
    if args.limit_stories:
        selected_rows = selected_rows[:args.limit_stories]
    sub_index = index.subset(ids=[index.ids[r] for r in selected_rows])
    log(f"[stage1] selected {len(sub_index)} stories, {len(emotions)} emotions"
        f" (shard {args.shard}/{args.nshards})")

    # ------------------------------------------------------------- run settings
    batch_size = int(args.batch_size or ext_cfg.get("batch_size", 64))
    save_every = int(args.save_every_batches
                     or (data_cfg.get("checkpoint", {}) or {}).get("save_every_batches", 10))
    group_size = int(args.group_size or ext_cfg.get("group_size", 2))
    mode = args.mode or ext_cfg.get("mode", "sums")
    max_length = int(args.max_length or ext_cfg.get("max_length", 1024))
    pooling = ext_cfg.get("pooling", {}) or {}
    primary_start = int(args.start_token if args.start_token is not None
                        else pooling.get("start_token", 50))
    secondary_start = int(ext_cfg.get("sensitivity_start_token", 0) or 0)
    starts = sorted({primary_start, secondary_start}, reverse=True)
    layers_arg = args.layers
    # L is known only after the model loads; resolve "all" there.

    n_groups = (len(emotions) + group_size - 1) // group_size
    plan = {
        "experiment": "extraction",
        "dataset": ds_path,
        "n_stories": len(sub_index),
        "n_emotions": len(emotions),
        "emotions": emotions,
        "n_groups": n_groups,
        "group_size": group_size,
        "batch_size": batch_size,
        "save_every_batches": save_every,
        "mode": mode,
        "starts": starts,
        "layers": layers_arg,
        "max_length": max_length,
        "out_dir": out_dir,
        "shard": args.shard,
        "nshards": args.nshards,
    }
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    completed_marker = os.path.join(out_dir, "_stage_complete.json")
    if args.resume and not args.force and os.path.exists(completed_marker):
        log(f"[skip] extraction already completed ({completed_marker}); "
            f"use --fresh to re-extract")
        return 0

    # ------------------------------------------------- legacy artifact adoption
    # Earlier runs wrote completed group checkpoints into partial/shard0,
    # partial/shard1 without a manifest.  If those groups already cover the
    # selected emotions, adopt them instead of silently re-extracting (and
    # without loading the model at all).
    if args.resume and not args.force \
            and not os.path.exists(os.path.join(out_dir, "_stage_complete.json")):
        import glob
        legacy = sorted(glob.glob(os.path.join(out_dir, "partial", "shard*",
                                               "group_*.npz")))
        legacy += sorted(glob.glob(os.path.join(out_dir, "partial", "group_*.npz")))
        legacy = [p for p in legacy if ".partial." not in os.path.basename(p)]
        covered: set[str] = set()
        for path in legacy:
            try:
                with np.load(path, allow_pickle=True) as z:
                    covered.update(str(x) for x in z["emotion_names"])
            except Exception:  # noqa: BLE001
                continue
        if legacy and set(emotions).issubset(covered):
            rows = index.rows_for_emotions(emotions)
            atomic_write_json({
                "stage": "extraction", "status": "completed",
                "completed_at": now_iso(), "output_dir": out_dir,
                "n_stories": len(rows), "adopted_legacy": True,
                "n_legacy_groups": len(legacy),
            }, os.path.join(out_dir, "_stage_complete.json"))
            log(f"[stage1] adopted {len(legacy)} completed legacy group checkpoints "
                f"covering {len(emotions)} emotions ({len(rows)} stories); "
                f"nothing to do (use --fresh to re-extract)")
            return 0

    # -------------------------------------------------------------------- model
    model_cfg = dict(cfg["model"])
    if args.model_path:
        model_cfg["local_path"] = args.model_path
    if args.single_gpu:
        model_cfg["load"] = dict(model_cfg.get("load", {}))
        model_cfg["load"]["max_memory"] = {0: args.gpu_memory, "cpu": "60GiB"}
    try:
        lm = load_model(model_cfg)
    except Exception as exc:  # noqa: BLE001 - actionable message for the operator
        print(f"[error] could not load the model: {exc}\n"
              f"Check model.local_path in config/model.yaml (currently "
              f"{model_cfg.get('local_path')}) or pass --model-path.", file=sys.stderr)
        return 2
    arch = lm.architecture
    n_layers = int(arch["num_hidden_layers"])
    layers = _parse_layers(layers_arg, n_layers)
    if len(layers) != n_layers:
        log(f"[stage1] NOTE: extracting only layers {layers}; Stage 2 expects all layers")
    plan["layers"] = layers
    log(f"[stage1] model loaded in {lm.load_seconds:.1f}s; layers={n_layers} "
        f"hidden={arch['hidden_size']} dtype={arch['compute_dtype']}")

    # --------------------------------------------------------------- checkpoint
    ckpt_dir = args.checkpoint_dir or stage_checkpoint_dir(
        res_root, "extraction" + tag + ("_pilot" if args.pilot else ""))
    model_dir = (resolve_path(args.model_path) if args.model_path
                 else model_path(cfg))
    compat = {
        "dataset": {
            "path": os.path.abspath(ds_path),
            "size": os.path.getsize(ds_path),
            "mtime_ns": os.stat(ds_path).st_mtime_ns,
            "status_filter": status_filter,
        },
        "emotions": emotions,
        "selection": {
            "n_stories": len(sub_index),
            "start_story": int(args.start_story),
            "limit_stories": int(args.limit_stories),
            "ids_sha256": __import__("hashlib").sha256(
                "\n".join(sub_index.ids).encode("utf-8")).hexdigest(),
        },
        "starts": starts,
        "layers": layers,
        "max_length": max_length,
        "mode": mode,
        "group_size": group_size,
        "model": {
            "id": cfg["model"].get("id"),
            "path": os.path.abspath(model_dir),
            "config_sha256": (sha256_file(os.path.join(model_dir, "config.json"))
                              if os.path.exists(os.path.join(model_dir, "config.json"))
                              else None),
        },
    }
    manager = CheckpointManager(
        "extraction" + tag + ("_pilot" if args.pilot else ""),
        "extraction" + tag + ("_pilot" if args.pilot else ""), ckpt_dir, config=cfg,
        compat_config=compat, model_version={**arch, "meta": lm.meta},
        compute={"batch_size": batch_size, "starts": starts, "layers": layers,
                 "mode": mode, "group_size": group_size,
                 "save_every_batches": save_every},
        save_every_batches=save_every,
        enabled=(data_cfg.get("checkpoint", {}) or {}).get("enabled", True),
        keep_backup=(data_cfg.get("checkpoint", {}) or {}).get("keep_backup", True),
    )
    if args.force or not args.resume:
        archived_ckpt = manager.reset(archive=True)
        archived_partial = _archive_dir(os.path.join(out_dir, "partial"),
                                        "partial" + tag)
        archived_per_story = _archive_dir(os.path.join(out_dir, "per_story"),
                                          "per_story" + tag)
        if archived_ckpt or archived_partial or archived_per_story:
            log(f"[stage1] archived previous state: "
                f"{archived_ckpt or archived_partial or archived_per_story}")
    try:
        state = manager.load(require_config_match=not args.force)
    except CheckpointConfigMismatch as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 3
    if state and state.get("status") in ("completed", "running") and args.resume:
        if state.get("status") == "completed":
            log(f"[skip] extraction already completed in {ckpt_dir} "
                f"({manager.processed_count} stories); use --fresh to redo")
            return 0
        log(f"[stage1] resuming: {manager.processed_count} stories already processed")

    token_counts = np.full(len(sub_index), -1, dtype=np.int32)
    extractor = StreamingExtractor(
        lm.model, lm.tokenizer, sub_index, n_layers=n_layers,
        hidden_size=int(arch["hidden_size"]), out_dir=out_dir, manager=manager,
        batch_size=batch_size, starts=starts, layers=layers, emotions=emotions,
        mode=mode, group_size=group_size, save_every_batches=save_every,
        token_counts=token_counts, per_story_part_size=args.per_story_part_size,
        per_story_dtype=args.per_story_dtype, max_length=max_length, log=log,
    )
    if args.nshards > 1:
        extractor.partial_dir = os.path.join(out_dir, "partial", f"shard{args.shard}")
        extractor.per_story_dir = os.path.join(out_dir, "per_story", f"shard{args.shard}")
        os.makedirs(extractor.partial_dir, exist_ok=True)

    status = "completed"
    result = None
    with StopFlag() as stop:
        extractor.stop = stop
        try:
            result = extractor.run()
        except (StopRequested, KeyboardInterrupt):
            manager.interrupt("interrupted by user")
            status = "interrupted"
        finally:
            pass

    # ------------------------------------------------------------- artifacts
    emotion_names_all = index.emotion_names
    atomic_write_json(emotion_names_all, os.path.join(out_dir, "emotion_names.json"))
    np.save(os.path.join(out_dir, f"story_ids{tag}.npy"),
            np.arange(len(sub_index), dtype=np.int64))
    np.save(os.path.join(out_dir, f"story_id_strings{tag}.npy"),
            np.asarray(sub_index.ids, dtype=object))
    emo_codes = np.asarray([emotion_names_all.index(e) for e in sub_index.emotions],
                           dtype=np.int32)
    np.save(os.path.join(out_dir, f"story_emotions{tag}.npy"), emo_codes)
    np.save(os.path.join(out_dir, f"story_tokens{tag}.npy"), token_counts)
    atomic_write_json({
        "stage": "extraction",
        "shard": args.shard,
        "nshards": args.nshards,
        "emotions": emotions,
        "n_stories": len(sub_index),
        "n_emotions": len(emotions),
        "limit_stories": args.limit_stories,
        "start_story": args.start_story,
        "dataset": ds_path,
        "mode": mode,
        "layers": layers,
        "starts": starts,
        "status": status,
        "created_at": now_iso(),
    }, os.path.join(out_dir, f"shard_meta{tag}.json"))

    meta = {
        "experiment_id": "01_extract_activations" + tag + ("_pilot" if args.pilot else ""),
        "created_at": now_iso(),
        "status": status,
        "plan": plan,
        "model": {**arch, **lm.meta},
        "dataset": {"path": ds_path, "n_indexed": len(index),
                    "n_selected": len(sub_index), "problems": index.problems},
        "checkpoint": manager.describe(),
        "result": result.as_dict() if result else None,
        "environment": environment_info(),
        "vram_peak_gib": _vram_peak(),
    }
    atomic_write_json(meta, os.path.join(out_dir, f"extraction_meta{tag}.json"))
    if status == "completed":
        atomic_write_json({
            "stage": "extraction",
            "experiment_id": meta["experiment_id"],
            "status": "completed",
            "completed_at": now_iso(),
            "n_stories": len(sub_index),
            "n_processed": manager.processed_count,
            "output_dir": out_dir,
            "mode": mode,
            "layers": layers,
            "starts": starts,
            "checkpoint": manager.state_path,
        }, os.path.join(out_dir, "_stage_complete.json"))
        log(f"[stage1] DONE: {manager.processed_count} stories in "
            f"{(time.time() - t0) / 60:.1f} min -> {out_dir}")
        return 0
    log("[stage1] interrupted safely; rerun the same command with --resume")
    return 130


def _vram_peak() -> dict:
    try:
        import torch

        if torch.cuda.is_available():
            return {str(i): round(torch.cuda.max_memory_allocated(i) / 2**30, 2)
                    for i in range(torch.cuda.device_count())}
    except Exception:  # noqa: BLE001
        pass
    return {}


if __name__ == "__main__":
    raise SystemExit(main())

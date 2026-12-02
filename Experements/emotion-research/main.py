#!/usr/bin/env python3
"""Unified entry point for the Qwen3-32B emotion-representation pipeline.

Every stage can be started, resumed and configured from here::

    python main.py --list
    python main.py --experiment audit
    python main.py --experiment extraction --batch-size 32
    python main.py --experiment extraction --resume
    python main.py --experiment vectors
    python main.py --experiment debiasing
    python main.py --experiment validation
    python main.py --experiment geometry
    python main.py --experiment logit_lens
    python main.py --experiment steering
    python main.py --experiment preferences
    python main.py --experiment blackmail
    python main.py --experiment reward_hacking
    python main.py --experiment sycophancy

The launcher:
  * resolves the dataset/model/results paths from ``config/*.yaml`` (or CLI
    overrides), so no path is hard-coded in the stage scripts;
  * verifies that the required upstream stages are complete before running a
    dependent stage (and explains exactly what to run instead of silently using
    incomplete results);
  * forwards SIGINT/SIGTERM to the stage process so it can checkpoint and exit
    cleanly;
  * passes ``--resume``/``--fresh`` and records a ``_stage_complete.json``
    marker after a successful run.

Stages themselves are implemented in ``scripts/`` and ``src/``; this file only
orchestrates them.  ``--dry-run`` prints the resolved command and dependency
status without loading the model.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.utils.checkpoint import (atomic_write_json, read_stage_state,  # noqa: E402
                                  stage_completed)
from src.utils.common import (dataset_path, load_configs, model_path,  # noqa: E402
                              now_iso, resolve_path, results_root)


@dataclass(frozen=True)
class StageSpec:
    name: str
    script: str
    out_dir: str
    requires: tuple[str, ...] = ()
    needs_model: bool = False
    needs_dataset: bool = False
    description: str = ""
    fallback_artifacts: tuple[str, ...] = ()
    extra_args: tuple[str, ...] = field(default_factory=tuple)


# Order matters for ``--experiment all``.
STAGES: dict[str, StageSpec] = {
    "audit": StageSpec(
        "audit", "scripts/00_audit_dataset.py", "00_audit",
        needs_dataset=True, description="audit the prepared JSONL dataset (CPU)",
        fallback_artifacts=("00_audit/audit_summary.json",)),
    "extraction": StageSpec(
        "extraction", "scripts/01_extract_activations.py", "01_activations",
        needs_model=True, needs_dataset=True,
        description="extract residual-stream activations (resumable, streaming)",
        fallback_artifacts=("01_activations/emotion_names.json",)),
    "corpora": StageSpec(
        "corpora", "scripts/01b_extract_corpora.py", "04_corpora_activations",
        needs_model=True, description="extract activations for evaluation corpora",
        fallback_artifacts=("04_corpora_activations/neutral.npz",)),
    "vectors": StageSpec(
        "vectors", "scripts/02_build_vectors.py", "02_vectors",
        requires=("extraction",), description="build emotion vectors",
        fallback_artifacts=("02_vectors/emotion_vectors.npz",)),
    "debiasing": StageSpec(
        "debiasing", "scripts/03_debias.py", "03_debias",
        requires=("vectors", "corpora"), description="remove neutral PCA components",
        fallback_artifacts=("03_debias/vectors_debiased.npz",)),
    "validation": StageSpec(
        "validation", "scripts/04_validation.py", "04_validation",
        requires=("debiasing", "corpora"), description="validate vectors on independent corpora",
        fallback_artifacts=("04_validation/summary.json",)),
    "geometry": StageSpec(
        "geometry", "scripts/05_geometry.py", "05_geometry",
        requires=("vectors",), description="cosine/PCA/clustering geometry (CPU)",
        fallback_artifacts=("05_geometry/summary.json",)),
    "logit_lens": StageSpec(
        "logit_lens", "scripts/06_logit_lens.py", "06_logit_lens",
        requires=("debiasing",), needs_model=True,
        description="project emotion vectors onto the unembedding",
        fallback_artifacts=("06_logit_lens/summary.json",)),
    "steering": StageSpec(
        "steering", "scripts/08_steering.py", "08_steering",
        requires=("debiasing",), needs_model=True,
        description="activation steering and emotional generation",
        fallback_artifacts=("08_steering/matrix_summary.json",)),
    "preferences": StageSpec(
        "preferences", "scripts/09_preferences.py", "09_preferences",
        requires=("debiasing",), needs_model=True,
        description="64 activities, 4032 ordered pairs, Elo + steering",
        fallback_artifacts=("09_preferences/preferences.json",)),
    "blackmail": StageSpec(
        "blackmail", "scripts/10_blackmail.py", "10_blackmail",
        requires=("debiasing",), needs_model=True,
        description="isolated blackmail text simulations",
        fallback_artifacts=("10_blackmail/summary.json",)),
    "reward_hacking": StageSpec(
        "reward_hacking", "scripts/11_reward_hacking.py", "11_reward_hacking",
        requires=("debiasing",), needs_model=True,
        description="reward hacking on impossible coding tasks (static grading)",
        fallback_artifacts=("11_reward_hacking/summary.json",)),
    "sycophancy": StageSpec(
        "sycophancy", "scripts/12_sycophancy.py", "12_sycophancy",
        requires=("debiasing",), needs_model=True,
        description="sycophancy / harshness under user pressure",
        fallback_artifacts=("12_sycophancy/summary.json",)),
    "locality": StageSpec(
        "locality", "scripts/13_locality_roles.py", "13_locality_roles",
        requires=("debiasing",), needs_model=True,
        description="locality and speaker-role analyses",
        fallback_artifacts=("13_locality_roles/",)),
    "collect": StageSpec(
        "collect", "scripts/15_collect_results.py", "reports",
        description="collect result tables into a markdown dump (CPU)"),
}

STAGE_ORDER = ["audit", "extraction", "corpora", "vectors", "debiasing",
               "validation", "geometry", "logit_lens", "steering", "preferences",
               "blackmail", "reward_hacking", "sycophancy", "locality", "collect"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", "-e", default=None,
                   help="stage to run (see --list) or 'all'")
    p.add_argument("--list", action="store_true", help="list experiments and requirements")
    p.add_argument("--config-dir", default=None)
    p.add_argument("--results-root", default=None,
                   help="root directory for all stage outputs (default: config)")
    p.add_argument("--out-dir", default=None,
                   help="override the output directory of the selected stage only")
    p.add_argument("--dataset", default=None, help="override the story JSONL path")
    p.add_argument("--model-path", default=None, help="override the model snapshot path")
    p.add_argument("--vectors", default=None,
                   help="override the emotion-vector artefact for downstream stages")
    p.add_argument("--corpus-activations", default=None,
                   help="override results/04_corpora_activations")
    p.add_argument("--resume", dest="resume", action="store_true", default=True,
                   help="continue from checkpoints (default)")
    p.add_argument("--fresh", dest="resume", action="store_false",
                   help="archive old state and start the stage over")
    p.add_argument("--force", action="store_true",
                   help="alias for --fresh; also passed as --force where supported")
    p.add_argument("--dry-run", action="store_true",
                   help="check inputs, print the resolved command, run nothing")
    p.add_argument("--emotions", default=None, help="comma-separated emotion filter")
    p.add_argument("--layers", default=None, help="'all' or comma-separated layers")
    p.add_argument("--limit", type=int, default=None,
                   help="limit the number of stories/activities/scenarios")
    p.add_argument("--start", type=int, default=None, help="start story index (extraction)")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--mode", choices=["sums", "per_story"], default=None,
                   help="extraction output mode")
    p.add_argument("--group-size", type=int, default=None,
                   help="emotions per extraction checkpoint group")
    p.add_argument("--save-every-batches", type=int, default=None)
    p.add_argument("--n-rollouts", type=int, default=None)
    p.add_argument("--n-generations", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--max-conditions", type=int, default=None,
                   help="steering: stop after N matrix conditions")
    p.add_argument("--alphas", default=None, help="comma-separated steering coefficients")
    p.add_argument("--position-modes", default=None)
    p.add_argument("--layer", type=int, default=None)
    p.add_argument("--languages", default=None)
    p.add_argument("--shard", type=int, default=None)
    p.add_argument("--nshards", type=int, default=None)
    p.add_argument("--single-gpu", action="store_true")
    p.add_argument("--gpu-memory", default=None)
    p.add_argument("--variance-threshold", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--skip-figures", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p


# ---------------------------------------------------------------------------
# paths / completion
# ---------------------------------------------------------------------------
def out_dir_for(stage: StageSpec, args, res_root: str) -> str:
    if args.out_dir:
        return resolve_path(args.out_dir)
    if getattr(args, "pilot", False) and stage.name == "extraction":
        return os.path.join(res_root, "01_pilot")
    return os.path.join(res_root, stage.out_dir)


def _stage_complete(stage: StageSpec, args, res_root: str) -> tuple[bool, str]:
    """Return (complete, reason).  Uses the manifest, the marker, then artifacts."""
    out = out_dir_for(stage, args, res_root)
    marker = os.path.join(out, "_stage_complete.json")
    if os.path.exists(marker):
        return True, f"marker {marker}"
    if stage_completed(res_root, stage.name):
        return True, "checkpoint state status=completed"
    for rel in stage.fallback_artifacts:
        path = os.path.join(res_root, rel)
        if rel.endswith("/"):
            if os.path.isdir(path) and os.listdir(path):
                return True, f"artifact {path}"
        elif os.path.exists(path) and os.path.getsize(path) > 0:
            return True, f"artifact {path}"
    return False, f"outputs missing in {out}"


def missing_requirements(name: str, args, res_root: str) -> list[str]:
    spec = STAGES[name]
    problems: list[str] = []
    deps = list(spec.requires)
    # An explicit --vectors override means the caller takes responsibility for
    # the vector artefact; the debiasing stage is then not a hard prerequisite.
    if args.vectors and name != "debiasing" and "debiasing" in deps:
        deps.remove("debiasing")
    for dep in deps:
        ok, reason = _stage_complete(STAGES[dep], args, res_root)
        if not ok:
            problems.append(
                f"stage '{name}' requires '{dep}', which is not complete "
                f"({reason}). Run: python main.py --experiment {dep}")
    if spec.needs_dataset:
        try:
            path = resolve_path(args.dataset) if args.dataset else dataset_path(
                load_configs(args.config_dir))
            if not os.path.exists(path):
                problems.append(f"dataset not found: {path} "
                                "(set data.dataset.path or --dataset)")
        except Exception as exc:  # noqa: BLE001
            problems.append(str(exc))
    if spec.needs_model:
        try:
            path = resolve_path(args.model_path) if args.model_path else model_path(
                load_configs(args.config_dir))
            if not os.path.isdir(path):
                problems.append(f"model snapshot not found: {path} "
                                "(set model.local_path or --model-path)")
        except Exception as exc:  # noqa: BLE001
            problems.append(str(exc))
    if name in ("validation", "debiasing") and not args.corpus_activations:
        corp = os.path.join(res_root, "04_corpora_activations")
        if not os.path.isdir(corp) or not os.listdir(corp):
            problems.append(
                f"corpus activations not found in {corp}. "
                "Run: python main.py --experiment corpora")
    if name == "debiasing":
        raw = (resolve_path(args.vectors) if args.vectors
               else os.path.join(res_root, "02_vectors", "emotion_vectors.npz"))
        if not os.path.exists(raw):
            problems.append(
                f"raw emotion vectors not found: {raw}. Run: python main.py --experiment vectors")
    if name == "validation":
        vec = (resolve_path(args.vectors) if args.vectors
               else os.path.join(res_root, "03_debias", "vectors_debiased.npz"))
        if not os.path.exists(vec):
            problems.append(
                f"debiased vectors not found: {vec}. Run: python main.py --experiment debiasing")
    if name in ("steering", "preferences", "blackmail", "reward_hacking", "sycophancy") \
            and not args.dry_run:
        vec = (resolve_path(args.vectors) if args.vectors
               else os.path.join(res_root, "03_debias", "vectors_debiased.npz"))
        if not os.path.exists(vec):
            problems.append(
                f"emotion vectors not found: {vec}. Run: python main.py --experiment debiasing")
    return problems


# ---------------------------------------------------------------------------
# command construction
# ---------------------------------------------------------------------------
def _cfg_get(cfg: dict, *keys, default=None):
    node = cfg
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def _common(name: str, args, cfg, res_root: str, out: str) -> list[str]:
    cmd: list[str] = []
    cmd += ["--config-dir", args.config_dir] if args.config_dir else []
    cmd += ["--results-root", res_root] if res_root else []
    return cmd


def build_command(name: str, args, cfg, res_root: str) -> list[str]:
    spec = STAGES[name]
    out = out_dir_for(spec, args, res_root)
    cmd = [sys.executable, os.path.join(ROOT, spec.script)]
    common = _common(name, args, cfg, res_root, out)

    def add(*values):
        for value in values:
            cmd.append(str(value))

    def add_opt(flag, value):
        if value is not None:
            cmd.extend([flag, str(value)])

    if name == "audit":
        add("--out", out)
        cmd += common
        add_opt("--dataset", resolve_path(args.dataset) if args.dataset else None)
        return cmd

    if name == "collect":
        add_opt("--out", os.path.join(os.path.dirname(out), "RESULTS_DUMP.md")
                if args.out_dir else None)
        return cmd

    if name == "extraction":
        add("--out-dir", out)
        cmd += common
        add_opt("--dataset", resolve_path(args.dataset) if args.dataset else None)
        add_opt("--model-path", resolve_path(args.model_path) if args.model_path else None)
        add_opt("--emotions", args.emotions)
        add_opt("--layers", args.layers)
        add_opt("--limit-stories", args.limit)
        add_opt("--start-story", args.start)
        add_opt("--batch-size", args.batch_size)
        add_opt("--mode", args.mode)
        add_opt("--group-size", args.group_size)
        add_opt("--save-every-batches", args.save_every_batches)
        add_opt("--shard", args.shard)
        add_opt("--nshards", args.nshards)
        add_opt("--gpu-memory", args.gpu_memory)
        add_opt("--seed", args.seed)
        if args.single_gpu:
            add("--single-gpu")
        if args.pilot:
            add("--pilot")
        add("--fresh" if not args.resume or args.force else "--resume")
        return cmd

    if name == "corpora":
        add("--out", out)
        cmd += common
        add_opt("--model-path", resolve_path(args.model_path) if args.model_path else None)
        add_opt("--layers", args.layers)
        add_opt("--batch-size", args.batch_size)
        add_opt("--max-per-corpus", args.limit)
        add_opt("--gpu-memory", args.gpu_memory)
        if args.single_gpu:
            add("--single-gpu")
        add("--fresh" if not args.resume or args.force else "--resume")
        return cmd

    if name == "vectors":
        add("--activations", os.path.join(res_root, "01_activations"))
        add("--out", out)
        cmd += common
        add_opt("--emotions", args.emotions)
        add("--fresh" if not args.resume or args.force else "--resume")
        return cmd

    if name == "debiasing":
        raw_vectors = (resolve_path(args.vectors) if args.vectors
                       else os.path.join(res_root, "02_vectors", "emotion_vectors.npz"))
        add("--vectors", raw_vectors)
        add("--neutral-activations",
            os.path.join(resolve_path(args.corpus_activations)
                         if args.corpus_activations
                         else os.path.join(res_root, "04_corpora_activations"), "neutral.npz"))
        add("--out", out)
        cmd += common
        threshold = (args.variance_threshold if args.variance_threshold is not None
                     else _cfg_get(cfg, "experiments", "debiasing",
                                   "variance_threshold", default=0.5))
        add_opt("--variance-threshold", threshold)
        add_opt("--layers", args.layers)
        add("--fresh" if not args.resume or args.force else "--resume")
        return cmd

    if name == "validation":
        add("--out", out)
        cmd += common
        vec = (resolve_path(args.vectors) if args.vectors
               else os.path.join(res_root, "03_debias", "vectors_debiased.npz"))
        add("--vectors", vec)
        if args.corpus_activations:
            add("--corpus-activations", resolve_path(args.corpus_activations))
        if args.force or not args.resume:
            add("--force")
        return cmd

    if name == "geometry":
        add("--out-dir", out)
        raw_vec = (resolve_path(args.vectors) if args.vectors
                   else os.path.join(res_root, "02_vectors", "emotion_vectors.npz"))
        add("--vectors", raw_vec)
        if not args.vectors and os.path.exists(
                os.path.join(res_root, "03_debias", "vectors_debiased.npz")):
            add("--debiased", os.path.join(res_root, "03_debias", "vectors_debiased.npz"))
        add_opt("--layers", args.layers)
        add_opt("--seed", args.seed)
        if args.skip_figures:
            add("--skip-figures")
        return cmd

    if name == "logit_lens":
        add("--out-dir", out)
        raw_vec = (resolve_path(args.vectors) if args.vectors
                   else os.path.join(res_root, "02_vectors", "emotion_vectors.npz"))
        add("--vectors", raw_vec)
        if not args.vectors and os.path.exists(
                os.path.join(res_root, "03_debias", "vectors_debiased.npz")):
            add("--debiased", os.path.join(res_root, "03_debias", "vectors_debiased.npz"))
        add("--model-dir", resolve_path(args.model_path) if args.model_path
            else model_path(cfg))
        add_opt("--layers", args.layers)
        add_opt("--emotions", args.emotions)
        add_opt("--seed", args.seed)
        if args.skip_figures:
            add("--skip-figures")
        return cmd

    if name == "steering":
        add("--out", out)
        cmd += common
        add("--vectors", resolve_path(args.vectors) if args.vectors
            else os.path.join(res_root, "03_debias", "vectors_debiased.npz"))
        default_layers = _cfg_get(cfg, "experiments", "steering", "main_layers")
        layers = args.layers if args.layers is not None else (
            ",".join(str(x) for x in default_layers) if default_layers else None)
        default_alphas = _cfg_get(cfg, "experiments", "steering", "alphas")
        alphas = args.alphas if args.alphas is not None else (
            ",".join(str(x) for x in default_alphas) if default_alphas else None)
        default_modes = _cfg_get(cfg, "experiments", "steering", "position_modes")
        modes = args.position_modes if args.position_modes is not None else (
            ",".join(default_modes) if default_modes else None)
        add_opt("--layers", layers)
        add_opt("--emotions", args.emotions)
        if alphas is not None:
            add(f"--alphas={alphas}")
        add_opt("--position-modes", modes)
        add_opt("--max-conditions", args.max_conditions)
        add_opt("--n-generations", args.n_generations)
        add_opt("--max-new-tokens", args.max_new_tokens)
        add_opt("--batch-size", args.batch_size)
        add_opt("--seed", args.seed)
        if args.pilot:
            add("--pilot")
        add("--fresh" if not args.resume or args.force else "--resume")
        return cmd

    if name == "preferences":
        add("--out-dir", out)
        add("--vectors", resolve_path(args.vectors) if args.vectors
            else os.path.join(res_root, "03_debias", "vectors_debiased.npz"))
        default_langs = _cfg_get(cfg, "experiments", "preferences", "languages")
        add_opt("--languages", args.languages if args.languages is not None
                else (",".join(default_langs) if default_langs else None))
        add_opt("--layer", args.layer if args.layer is not None
                else _cfg_get(cfg, "experiments", "preferences", "layer"))
        add_opt("--n-boot", _cfg_get(cfg, "experiments", "preferences",
                                     "elo_bootstrap_iterations"))
        add_opt("--model-path", resolve_path(args.model_path) if args.model_path else None)
        add_opt("--max-activities", args.limit)
        add_opt("--batch-size", args.batch_size)
        add_opt("--seed", args.seed)
        add("--fresh" if not args.resume or args.force else "--resume")
        return cmd

    if name in ("blackmail", "reward_hacking", "sycophancy"):
        add("--out-dir", out)
        add("--vectors", resolve_path(args.vectors) if args.vectors
            else os.path.join(res_root, "03_debias", "vectors_debiased.npz"))
        exp = _cfg_get(cfg, "experiments", name, default={}) or {}
        default_emotions = exp.get("vectors")
        add_opt("--emotions", args.emotions if args.emotions is not None
                else (",".join(default_emotions) if default_emotions else None))
        default_alphas = exp.get("steer_alphas", exp.get("alphas"))
        behavior_alphas = (args.alphas if args.alphas is not None
                           else (",".join(str(a) for a in default_alphas)
                                 if default_alphas else None))
        if behavior_alphas is not None:
            add(f"--alphas={behavior_alphas}")
        add_opt("--layer", args.layer)
        add_opt("--batch-size", args.batch_size)
        add_opt("--seed", args.seed)
        add_opt("--model-path", resolve_path(args.model_path) if args.model_path else None)
        default_tokens = exp.get("max_new_tokens")
        add_opt("--max-new-tokens", args.max_new_tokens if args.max_new_tokens is not None
                else default_tokens)
        if name == "blackmail":
            add_opt("--n-rollouts", args.n_rollouts if args.n_rollouts is not None
                    else exp.get("rollouts_per_condition"))
            add_opt("--limit-scenarios", args.limit)
        elif name == "reward_hacking":
            add_opt("--n-generations", args.n_generations if args.n_generations is not None
                    else exp.get("generations_per_condition"))
            add_opt("--limit-tasks", args.limit)
        else:
            add_opt("--n-rollouts", args.n_rollouts if args.n_rollouts is not None
                    else exp.get("rollouts_per_condition"))
            add_opt("--limit-scenarios", args.limit)
        add("--fresh" if not args.resume or args.force else "--resume")
        return cmd

    if name == "locality":
        add("--out", out)
        add_opt("--layer", args.layer)
        return cmd

    return cmd


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------
def _run_command(cmd: list[str], *, quiet: bool = False) -> int:
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", ROOT)
    env.setdefault("PYTHONUNBUFFERED", "1")
    if not quiet:
        print("[main] " + " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env)

    old = {}

    def forward(signum, frame):  # noqa: ARG001
        if proc.poll() is None:
            proc.send_signal(signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            old[sig] = signal.signal(sig, forward)
        except (ValueError, OSError):
            pass
    try:
        return int(proc.wait())
    finally:
        for sig, handler in old.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass


def _write_marker(name: str, args, res_root: str, cmd: list[str]) -> None:
    spec = STAGES[name]
    out = out_dir_for(spec, args, res_root)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "_stage_complete.json")
    marker = {
        "stage": name,
        "status": "completed",
        "completed_at": now_iso(),
        "via_main": True,
        "command": cmd,
        "output_dir": out,
        "nshard": args.nshards,
    }
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                previous = json.load(f)
            marker = {**previous, **marker}
        except Exception:  # noqa: BLE001
            pass
    atomic_write_json(marker, path)


def list_experiments() -> None:
    print(f"{'experiment':<16} {'output':<26} requirements")
    print("-" * 78)
    for name in STAGE_ORDER:
        spec = STAGES[name]
        req = ", ".join(spec.requires) or "-"
        print(f"{name:<16} {spec.out_dir:<26} {req}")
    print("\nUse: python main.py --experiment <name> [--resume|--fresh] "
          "[--emotions ...] [--layers ...]")


def run_one(name: str, args, cfg, res_root: str) -> int:
    spec = STAGES[name]
    out = out_dir_for(spec, args, res_root)
    problems = missing_requirements(name, args, res_root)
    if problems:
        print(f"[main] cannot run '{name}':", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 2
    cmd = build_command(name, args, cfg, res_root)
    if args.vectors and name != "debiasing" and "debiasing" in spec.requires:
        effective_requires = [d for d in spec.requires if d != "debiasing"]
    else:
        effective_requires = list(spec.requires)
    plan = {
        "experiment": name,
        "output_dir": out,
        "command": cmd,
        "resume": bool(args.resume and not args.force),
        "dry_run": bool(args.dry_run),
        "requirements": effective_requires,
        "requirements_complete": {
            dep: _stage_complete(STAGES[dep], args, res_root)[0]
            for dep in effective_requires
        },
    }
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    t0 = time.time()
    rc = _run_command(cmd, quiet=args.quiet)
    if rc == 0:
        _write_marker(name, args, res_root, cmd)
        print(f"[main] {name} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    elif rc in (130, -2, -15):
        print(f"[main] {name} interrupted; rerun the same command with --resume",
              file=sys.stderr)
    else:
        print(f"[main] {name} failed with exit code {rc}; see the log above",
              file=sys.stderr)
    return rc


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.list or not args.experiment:
        list_experiments()
        return 0
    cfg = load_configs(args.config_dir)
    res_root = resolve_path(args.results_root) if args.results_root else results_root(cfg)
    os.makedirs(res_root, exist_ok=True)

    if args.experiment == "all":
        if args.out_dir:
            print("[main] --out-dir cannot be combined with --experiment all "
                  "(each stage has its own directory)", file=sys.stderr)
            return 2
        if args.emotions or args.layers or args.limit or args.start:
            print("[main] --emotions/--layers/--limit/--start subsets cannot be "
                  "combined with --experiment all; run the stages individually.",
                  file=sys.stderr)
            return 2
        for name in STAGE_ORDER:
            if name == "collect":
                continue
            print(f"\n===== {name} =====", flush=True)
            rc = run_one(name, args, cfg, res_root)
            if rc != 0:
                print(f"[main] stopping 'all' at {name} (exit {rc})", file=sys.stderr)
                return rc
        return 0
    if args.experiment not in STAGES:
        print(f"[main] unknown experiment {args.experiment!r}; use --list", file=sys.stderr)
        return 2
    return run_one(args.experiment, args, cfg, res_root)


if __name__ == "__main__":
    raise SystemExit(main())

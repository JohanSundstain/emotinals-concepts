"""Small shared utilities: config loading, run metadata, seeding, JSON I/O."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_yaml(path: str) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_configs(config_dir: str | None = None) -> dict:
    """Load model.yaml + data.yaml + experiments.yaml into one dict.

    Layout::

        {
          "model": <model section>,            # config/model.yaml -> model
          "generation_defaults": {...},
          "api": {...},
          "data": <whole data.yaml>,           # paths / dataset / extraction ...
          "experiments": <whole experiments.yaml>,
          "raw": {"model": ..., "data": ..., "experiments": ...},
        }
    """
    config_dir = config_dir or os.path.join(PROJECT_ROOT, "config")
    raw = {}
    for name in ("model", "data", "experiments"):
        path = os.path.join(config_dir, f"{name}.yaml")
        if os.path.exists(path):
            raw[name] = load_yaml(path)
    out = {
        "model": raw.get("model", {}).get("model", {}),
        "generation_defaults": raw.get("model", {}).get("generation_defaults", {}),
        "api": raw.get("model", {}).get("api", {}),
        "data": raw.get("data", {}),
        "experiments": raw.get("experiments", {}),
        "output": raw.get("data", {}).get("output", {}),
        "checkpoint": raw.get("data", {}).get("checkpoint", {}),
        "raw": raw,
    }
    return out


def resolve(path: str) -> str:
    """Resolve a config path (absolute stays, relative -> project root)."""
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(PROJECT_ROOT, path))


def resolve_path(path: str, *, must_exist: bool = False) -> str:
    """Resolve a configured path portably.

    Configurations in this repository historically used container paths such as
    ``/work/emotion-research/results`` and ``/work/Dataset/...``.  The same
    project may be opened outside the container (the host path is different),
    so a missing container path is transparently remapped onto the project
    directory and its parent.  Environment variables (``$VAR``/``${VAR}``) and
    ``~`` are expanded.  Existing paths are returned unchanged.
    """
    if not path:
        return path
    expanded = os.path.expandvars(os.path.expanduser(str(path)))
    if os.path.exists(expanded):
        return os.path.abspath(expanded)
    normalized = os.path.normpath(expanded)
    candidates = []
    for prefix, base in (("/work/emotion-research", PROJECT_ROOT),
                         ("/work", os.path.dirname(PROJECT_ROOT))):
        if normalized == prefix or normalized.startswith(prefix + os.sep):
            candidates.append(os.path.join(base, normalized[len(prefix):].lstrip("/")))
    for candidate in candidates:
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
    if not os.path.isabs(normalized):
        candidate = os.path.join(PROJECT_ROOT, normalized)
        return os.path.abspath(candidate)
    return normalized


def expand_path(path: str) -> str:
    """Expand variables and ``~`` without any project remapping."""
    return os.path.expandvars(os.path.expanduser(str(path)))


def dataset_path(configs: dict) -> str:
    """Resolve the story-dataset path from the merged configuration."""
    data = configs.get("data", {}) if isinstance(configs, dict) else {}
    candidates = [
        os.environ.get("EMOTION_DATASET_PATH"),
        data.get("dataset", {}).get("path") if isinstance(data.get("dataset"), dict) else None,
        data.get("paths", {}).get("stories") if isinstance(data.get("paths"), dict) else None,
    ]
    for candidate in candidates:
        if candidate:
            return resolve_path(candidate)
    raise FileNotFoundError(
        "story dataset path is not configured: set data.dataset.path in config/data.yaml "
        "or export EMOTION_DATASET_PATH")


def model_path(configs: dict) -> str:
    """Resolve the model snapshot path from the merged configuration."""
    model = configs.get("model", {}) if isinstance(configs, dict) else {}
    candidates = [
        os.environ.get("EMOTION_MODEL_PATH"),
        model.get("local_path"),
        model.get("path"),
    ]
    for candidate in candidates:
        if candidate:
            return resolve_path(candidate)
    raise FileNotFoundError(
        "model path is not configured: set model.local_path (or model.path) in "
        "config/model.yaml or export EMOTION_MODEL_PATH")


def results_root(configs: dict) -> str:
    data = configs.get("data", {}) if isinstance(configs, dict) else {}
    candidates = [
        os.environ.get("EMOTION_RESULTS_DIR"),
        data.get("paths", {}).get("results") if isinstance(data.get("paths"), dict) else None,
        (configs.get("output", {}) or {}).get("directory") if isinstance(configs, dict) else None,
    ]
    for candidate in candidates:
        if candidate:
            return resolve_path(candidate)
    return os.path.join(PROJECT_ROOT, "results")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return None


def environment_info() -> dict:
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "executable": sys.executable,
        "hostname": platform.node(),
        "git_revision": git_revision(),
        "timestamp": now_iso(),
        "cwd": os.getcwd(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            info["gpu_total_memory_gib"] = [
                round(torch.cuda.get_device_properties(i).total_memory / 2**30, 2)
                for i in range(torch.cuda.device_count())
            ]
    except Exception:
        pass
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except Exception:
        pass
    try:
        import vllm

        info["vllm"] = vllm.__version__
    except Exception:
        pass
    try:
        import numpy
        import scipy

        info["numpy"] = numpy.__version__
        info["scipy"] = scipy.__version__
    except Exception:
        pass
    try:
        import sklearn

        info["sklearn"] = sklearn.__version__
    except Exception:
        pass
    try:
        import pandas

        info["pandas"] = pandas.__version__
    except Exception:
        pass
    try:
        import matplotlib

        info["matplotlib"] = matplotlib.__version__
    except Exception:
        pass
    return info


def save_json(obj, path: str, indent: int = 2) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False)
    os.replace(tmp, path)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def iter_jsonl(path: str, limit: int | None = None):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        n = 0
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)
            n += 1
            if limit is not None and n >= limit:
                break


def count_lines(path: str) -> int:
    n = 0
    with open(path, "rb") as f:
        for _ in f:
            n += 1
    return n


def run_metadata(experiment_id: str, configs: dict, extra: dict | None = None) -> dict:
    meta = {
        "experiment_id": experiment_id,
        "started_at": now_iso(),
        "environment": environment_info(),
        "configs": configs,
    }
    if extra:
        meta.update(extra)
    return meta

"""Model loading for Qwen3-32B-FP8 (HF transformers, FP8 weights, bf16 compute).

Architectural parameters are always read from the model configuration; the
values in config/model.yaml are only used as sanity checks.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.common import environment_info, now_iso, resolve_path


@dataclass
class LoadedModel:
    model: object
    tokenizer: object
    architecture: dict
    load_seconds: float
    meta: dict = field(default_factory=dict)


def _jsonable(obj):
    """Convert config objects to plain JSON-serialisable values."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "to_dict"):
        try:
            return _jsonable(obj.to_dict())
        except Exception:
            pass
    return str(obj)


def model_architecture(model, tokenizer) -> dict:
    """Read architecture from the model config (never hard-coded)."""
    cfg = model.config
    layers = model.model.layers
    lin = layers[0].self_attn.q_proj
    rope = getattr(cfg, "rope_parameters", None) or {}
    return {
        "model_type": cfg.model_type,
        "architectures": list(getattr(cfg, "architectures", []) or []),
        "num_hidden_layers": cfg.num_hidden_layers,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "vocab_size": cfg.vocab_size,
        "max_position_embeddings": cfg.max_position_embeddings,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_theta": getattr(cfg, "rope_theta", rope.get("rope_theta")),
        "rope_parameters": rope,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "quantization_config": _jsonable(getattr(cfg, "quantization_config", None)),
        "compute_dtype": str(model.dtype),
        "linear_module_class": type(lin).__name__,
        "tokenizer_vocab_size": len(tokenizer),
        "tokenizer_name_or_path": tokenizer.name_or_path,
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "n_parameters_note": "counted on loaded (fp8) weights",
        "hf_device_map": {str(k): str(v) for k, v in (getattr(model, "hf_device_map", {}) or {}).items()},
    }


def load_model(model_cfg: dict, for_generation: bool = False) -> LoadedModel:
    raw_path = model_cfg.get("local_path") or model_cfg.get("path")
    if not raw_path:
        raise KeyError("model configuration needs 'local_path' (or 'path')")
    path = resolve_path(raw_path)
    load = model_cfg.get("load", {})
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(path)
    kwargs = dict(
        dtype="auto",
        device_map=load.get("device_map", "auto"),
        low_cpu_mem_usage=True,
        attn_implementation=load.get("attn_implementation", "sdpa"),
    )
    if load.get("max_memory"):
        mm = {}
        for k, v in load["max_memory"].items():
            mm[int(k) if str(k).isdigit() else k] = v
        kwargs["max_memory"] = mm
    model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    model.eval()
    model.config.use_cache = True
    load_s = time.time() - t0

    arch = model_architecture(model, tokenizer)
    expected = model_cfg.get("expected_architecture", {})
    mismatches = {
        k: (v, arch.get(k)) for k, v in expected.items() if arch.get(k) != v
    }
    meta = {
        "loaded_at": now_iso(),
        "load_seconds": round(load_s, 2),
        "quantization_config": arch["quantization_config"],
        "device_map": arch["hf_device_map"],
        "mismatches_vs_expected": mismatches,
        "environment": environment_info(),
        "vram_gib": _vram(),
    }
    if mismatches:
        raise RuntimeError(f"Architecture mismatch vs config/model.yaml: {mismatches}")
    return LoadedModel(model=model, tokenizer=tokenizer, architecture=arch, load_seconds=load_s, meta=meta)


def _vram() -> dict:
    out = {}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            out[str(i)] = {
                "total_gib": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 2),
                "allocated_gib": round(torch.cuda.memory_allocated(i) / 2**30, 2),
                "reserved_gib": round(torch.cuda.memory_reserved(i) / 2**30, 2),
            }
    return out


def resolve_model_revision(model_cfg: dict) -> dict:
    """Best-effort identification of the exact weights revision.

    For a local snapshot we record (a) the HF model id declared in config,
    (b) the local config.json hash, (c) safetensors index metadata, and
    (d) the upstream hub commit sha if the hub is reachable.
    """
    from src.utils.common import sha256_file

    path = resolve_path(model_cfg.get("local_path") or model_cfg.get("path", ""))
    out = {
        "declared_hub_id": model_cfg.get("id"),
        "local_path": path,
        "revision_note": model_cfg.get("revision_note"),
    }
    cfg_path = os.path.join(path, "config.json")
    idx_path = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(cfg_path):
        out["config_sha256"] = sha256_file(cfg_path)
        out["config"] = json.load(open(cfg_path))
    if os.path.exists(idx_path):
        idx = json.load(open(idx_path))
        out["safetensors_index_metadata"] = idx.get("metadata")
        out["index_sha256"] = sha256_file(idx_path)
        shards = sorted(set(idx["weight_map"].values()))
        out["shards"] = [{"name": s, "bytes": os.path.getsize(os.path.join(path, s))} for s in shards]
        out["total_size_bytes"] = idx.get("metadata", {}).get("total_size")
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        info = api.model_info(model_cfg["id"], files_metadata=False)
        out["hub_revision"] = info.sha
        out["hub_last_modified"] = str(info.lastModified)
    except Exception as e:  # pragma: no cover - offline environments
        out["hub_revision"] = None
        out["hub_error"] = str(e)
    return out

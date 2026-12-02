"""Stage 0d: environment / pilot measurement report.

Collects everything the ТЗ requires to be documented before/after the full
extraction: model architecture and revision, precision, GPU split, measured
VRAM/duration/throughput, on-disk volume of artifacts, and software versions.

    python3 scripts/00d_environment_report.py
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys

sys.path.insert(0, "/work/emotion-research")
from src.utils.common import environment_info, now_iso, save_json

ROOT = "/work/emotion-research"
RES = os.path.join(ROOT, "results")


def jload(p, default=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return default


def du(path):
    total = 0
    n = 0
    for dp, _, fs in os.walk(path):
        for f in fs:
            try:
                total += os.path.getsize(os.path.join(dp, f))
                n += 1
            except OSError:
                pass
    return total, n


def main():
    out_dir = os.path.join(RES, "00_environment")
    os.makedirs(out_dir, exist_ok=True)
    rev = jload(os.path.join(out_dir, "model_revision.json"), {})
    bench = jload(os.path.join(out_dir, "bench_model.json"), {})
    cfg = jload("/work/emotion-research/config/model.yaml", {})

    extraction = []
    for p in sorted(glob.glob(os.path.join(RES, "01_activations", "extraction_meta*.json"))):
        m = jload(p, {})
        extraction.append({
            "file": os.path.basename(p),
            "seconds": m.get("total_seconds"),
            "n_stories": m.get("n_stories"),
            "n_emotions": m.get("n_emotions"),
            "shard": m.get("shard"),
            "single_gpu": m.get("single_gpu"),
            "vram_peak_gib": m.get("vram_peak_gib"),
            "architecture": m.get("architecture"),
        })
    # token statistics from the audit
    audit = jload(os.path.join(RES, "00_audit", "audit_summary.json"), {})
    volumes = {}
    for stage in sorted(os.listdir(RES)):
        p = os.path.join(RES, stage)
        if os.path.isdir(p):
            b, n = du(p)
            volumes[stage] = {"bytes": b, "mib": round(b / 2 ** 20, 1), "files": n}

    report = {
        "generated_at": now_iso(),
        "model": {
            "declared_id": rev.get("declared_hub_id"),
            "hub_revision": rev.get("hub_revision"),
            "config_sha256": rev.get("config_sha256"),
            "index_sha256": rev.get("index_sha256"),
            "total_weights_bytes": rev.get("total_size_bytes"),
            "architecture": extraction[0]["architecture"] if extraction else None,
            "precision": cfg.get("model", {}).get("precision"),
            "device_map": cfg.get("model", {}).get("load"),
        },
        "environment": environment_info(),
        "pilot_measurements": {
            "bench_model": bench,
            "extraction": extraction,
            "note": ("Pilot: 512 stories through the model to measure VRAM and throughput "
                     "(bench_model.py), then a 2-emotion shard run before the full run."),
        },
        "extraction_totals": {
            "stories": audit.get("n_records_parsed"),
            "tokens": audit.get("total_story_tokens"),
            "total_gpu_seconds": sum((e.get("seconds") or 0) for e in extraction),
            "aggregate_tokens_per_second": (
                (audit.get("total_story_tokens") or 0) / max(
                    sum((e.get("seconds") or 0) for e in extraction), 1e-9)),
        },
        "artifact_volumes": volumes,
        "artifact_volume_total_mib": round(sum(v["mib"] for v in volumes.values()), 1),
    }
    save_json(report, os.path.join(out_dir, "environment_report.json"))

    md = ["# Окружение и пилотные измерения\n",
          f"Сгенерировано: {report['generated_at']}\n",
          "\n## Модель\n",
          f"- id: `{report['model']['declared_id']}`",
          f"- hub revision: `{report['model']['hub_revision']}`",
          f"- config.json sha256: `{report['model']['config_sha256']}`",
          f"- размер весов: {report['model']['total_weights_bytes']} байт",
          f"- точность: {json.dumps(report['model']['precision'], ensure_ascii=False)}",
          f"- device_map: {json.dumps(report['model']['device_map'], ensure_ascii=False)}",
          "\n## Извлечение активаций\n"]
    for e in extraction:
        md.append(f"- {e['file']}: {e['n_stories']} историй, {e['seconds']:.0f} с, "
                  f"VRAM пик {e['vram_peak_gib']}")
    tot = report["extraction_totals"]
    md.append(f"\nИтого: {tot['stories']} историй / {tot['tokens']} токенов за "
              f"{tot['total_gpu_seconds']/60:.1f} GPU-минут "
              f"(~{tot['aggregate_tokens_per_second']:.0f} ток/с суммарно).")
    md.append("\n## Объём артефактов\n")
    for k, v in volumes.items():
        md.append(f"- `results/{k}`: {v['mib']} МиБ ({v['files']} файлов)")
    md.append(f"\nВсего: {report['artifact_volume_total_mib']} МиБ.")
    with open(os.path.join(out_dir, "environment_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("wrote", os.path.join(out_dir, "environment_report.json/.md"))


if __name__ == "__main__":
    main()

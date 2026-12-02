"""Collect all result metrics into one compact markdown/text dump.

Used to fill the summary report (REPORT.md) without re-opening dozens of JSONs.

    python3 scripts/15_collect_results.py [--out reports/RESULTS_DUMP.md]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = "/work/emotion-research"
RES = os.path.join(ROOT, "results")


def jload(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        return {"_error": str(e)}


def first(path_glob):
    hits = sorted(glob.glob(path_glob))
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "RESULTS_DUMP.md"))
    args = ap.parse_args()
    out = []

    def h(title):
        out.append(f"\n## {title}\n")

    def kv(d, keys=None):
        if not isinstance(d, dict):
            out.append(f"```\n{d}\n```")
            return
        for k, v in d.items():
            if keys is not None and k not in keys:
                continue
            if isinstance(v, (list, dict)):
                v = json.dumps(v, ensure_ascii=False)
                v = v[:600] + ("..." if len(v) > 600 else "")
            out.append(f"- **{k}**: {v}")

    # ---- stage 0a ----
    h("0a. Dataset audit")
    a = jload(os.path.join(RES, "00_audit", "audit_summary.json"))
    kv(a, ["n_records_parsed", "n_invalid_records", "n_duplicate_ids", "n_duplicate_texts",
           "n_unique_stories", "n_emotions", "n_topics", "n_combinations",
           "combination_count_distribution", "n_stories_le_50_tokens", "mean_story_tokens",
           "total_story_tokens", "emotion_mention", "rejected"])
    out.append(f"- token_length: {json.dumps(a.get('token_length'))}")
    out.append(f"- char_length: {json.dumps(a.get('char_length'))}")

    # ---- stage 0b ----
    h("0b. Quality review (300 stories)")
    q = jload(os.path.join(RES, "00_quality", "quality_review_summary.json"))
    kv(q, ["n_stories", "verdict_counts", "verdict_shares", "matches_wilson_ci95",
           "mean_confidence", "flag_counts", "automatic_screening_comparison"])

    # ---- stage 1 ----
    h("1. Extraction")
    for p in sorted(glob.glob(os.path.join(RES, "01_activations", "extraction_meta*.json"))):
        m = jload(p)
        out.append(f"\n### {os.path.basename(p)}")
        kv(m, ["total_seconds", "n_stories", "n_emotions", "n_layers", "batch_size",
               "single_gpu", "shard", "vram_peak_gib"])
        arch = m.get("architecture", {})
        kv(arch, ["compute_dtype", "linear_module_class", "n_parameters"])

    # ---- stage 2 ----
    h("2. Emotion vectors + sensitivity")
    ls = jload(os.path.join(RES, "02_vectors", "layer_stats.json")).get("layers", [])
    if isinstance(ls, list) and ls:
        for l in (0, 16, 32, 48, 63):
            if l < len(ls):
                out.append(f"- layer {l}: " + json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                                          for k, v in ls[l].items()}))
    sens = jload(os.path.join(RES, "02_vectors", "sensitivity_start_position.json")).get("by_layer", [])
    if isinstance(sens, list) and sens:
        for l in (0, 16, 32, 48, 63):
            if l < len(sens):
                out.append(f"- start50-vs-start0 layer {l}: " + json.dumps(
                    {k: round(v, 4) if isinstance(v, float) else v for k, v in sens[l].items()}))

    # ---- stage 3 ----
    h("3. PCA debiasing")
    pi = jload(os.path.join(RES, "03_debias", "pca_info.json"))
    kv(pi, ["n_components_min", "n_components_max", "variance_threshold", "pool_key",
            "n_neutral_texts", "n_components_per_layer"])
    cmp_ = jload(os.path.join(RES, "03_debias", "comparison.json"))
    kv(cmp_, ["mean_similarity_matrix_corr"])

    # ---- stage 4 ----
    h("4. Validation")
    v = jload(os.path.join(RES, "04_validation", "summary.json"))
    for corpus, info in (v.get("corpora") or {}).items():
        out.append(f"\n### {corpus}")
        arr = info.get("top1_by_layer") or []
        kv(info, ["n", "n_labeled", "best_layer", "best_top1", "best_top1_all171",
                  "best_top1_candidates", "n_candidates", "mean_auc_best",
                  "mean_auc_raw_best", "chance_top1"])
        if arr:
            top = sorted(range(len(arr)), key=lambda i: -arr[i])[:5]
            out.append("- best layers: " + ", ".join(f"L{i}={arr[i]:.3f}" for i in top))
    for name in ("metrics_validation_generated", "metrics_goemotions_ru", "metrics_goemotions_en"):
        p = os.path.join(RES, "04_validation", f"{name}.json")
        if os.path.exists(p):
            m = jload(p)
            out.append(f"\n### {name} (best layer {m.get('best_layer')})")
            auc = m.get("auc_at_best_layer") or {}
            if auc:
                s = sorted(auc.items(), key=lambda kv_: -kv_[1])
                out.append("- AUC top: " + ", ".join(f"{k}={vv:.2f}" for k, vv in s[:8]))
                out.append("- AUC bottom: " + ", ".join(f"{k}={vv:.2f}" for k, vv in s[-5:]))
            spec = m.get("specificity_at_best_layer") or {}
            if spec:
                s = sorted(spec.items(), key=lambda kv_: -kv_[1].get("cohens_d", 0))
                out.append("- best specificity: " + ", ".join(f"{k}={vv.get('cohens_d', 0):.2f}"
                                                              for k, vv in s[:8]))
                out.append("- worst specificity: " + ", ".join(f"{k}={vv.get('cohens_d', 0):.2f}"
                                                               for k, vv in s[-5:]))

    # ---- stage 5 ----
    h("5. Geometry")
    for p in sorted(glob.glob(os.path.join(RES, "05_geometry", "*.json"))):
        if "synthetic" in p:
            continue
        m = jload(p)
        out.append(f"\n### {os.path.basename(p)}")
        txt = json.dumps(m, ensure_ascii=False)
        out.append("```\n" + txt[:2500] + ("..." if len(txt) > 2500 else "") + "\n```")

    # ---- stage 6 ----
    h("6. Logit lens")
    for p in sorted(glob.glob(os.path.join(RES, "06_logit_lens", "*.json"))):
        if "synthetic" in p or "preflight" in p:
            continue
        m = jload(p)
        out.append(f"\n### {os.path.basename(p)}")
        txt = json.dumps(m, ensure_ascii=False)
        out.append("```\n" + txt[:2500] + ("..." if len(txt) > 2500 else "") + "\n```")

    # ---- stage 7/8 steering ----
    h("7. Steering")
    cal = jload(os.path.join(RES, "08_steering", "calibration.json"))
    out.append("- calibration: " + json.dumps(cal, ensure_ascii=False)[:1500])
    ms = jload(os.path.join(RES, "08_steering", "matrix_summary.json"))
    rows = ms.get("by_layer") or []
    if rows:
        for r in rows:
            tgt = r.get("mean_target_score")
            out.append(f"- layer={r.get('layer')} alpha={r.get('alpha'):+.2f} applied={r.get('applied')}: "
                       f"target_score={tgt:.3f}" if isinstance(tgt, (int, float)) else f"- {r}")
    ab = jload(os.path.join(RES, "08_steering", "layer_ablation.json"))
    out.append("- layer ablation: " + json.dumps(ab, ensure_ascii=False)[:1200])
    lp = jload(os.path.join(RES, "08_steering", "logit_emotion_words.json"))
    probs = lp.get("probabilities") or {}
    if probs:
        keys = sorted(probs, key=lambda k: -max(probs[k].values()))[:6]
        for k in keys:
            out.append(f"- logit {k}: " + json.dumps({e: round(p, 6) for e, p in probs[k].items()}))

    # ---- behavioural ----
    for stage, sub in (("8.1 Preferences", "09_preferences"),
                       ("8.2 Blackmail", "10_blackmail"),
                       ("8.3 Reward hacking", "11_reward_hacking"),
                       ("8.4 Sycophancy", "12_sycophancy")):
        h(stage)
        base = os.path.join(RES, sub)
        for p in sorted(glob.glob(os.path.join(base, "*.json"))):
            m = jload(p)
            if isinstance(m, dict) and ("dry_run" in m and m["dry_run"]):
                out.append(f"- (skip dry-run {os.path.basename(p)})")
                continue
            out.append(f"\n### {os.path.basename(p)}")
            txt = json.dumps(m, ensure_ascii=False)
            out.append("```\n" + txt[:3000] + ("..." if len(txt) > 3000 else "") + "\n```")
        md = os.path.join(base, "summary.md")
        if os.path.exists(md):
            out.append("\n" + open(md, encoding="utf-8").read()[:4000])

    # ---- stage 9 ----
    h("9. Locality / roles")
    for p in sorted(glob.glob(os.path.join(RES, "13_locality_roles", "*.json"))):
        m = jload(p)
        out.append(f"\n### {os.path.basename(p)}")
        txt = json.dumps(m, ensure_ascii=False)
        out.append("```\n" + txt[:2000] + ("..." if len(txt) > 2000 else "") + "\n```")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print(f"wrote {args.out} ({len('\n'.join(out))} chars)")


if __name__ == "__main__":
    main()

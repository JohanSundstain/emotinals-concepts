"""Stage 9: locality of emotion representations and speaker separation.

Part A (locality, paper appendix "locality of emotion representations"):
  Handcrafted Russian texts dissociate the operative emotion from the topic or
  the quoted content.  Per-token projections of the residual stream onto the
  tracked emotion vectors show *where* in the sequence each emotion is active.

Part B (speaker separation):
  Dialogues where the two speakers have different target emotions.  We build
  "present speaker" and "other speaker" probes by pooling activations over the
  tokens of the corresponding turn type and compare their geometry with the
  story-based emotion vectors.

Usage (needs the GPU; run when free):
  python3 scripts/13_locality_roles.py --parts A,B
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/work/emotion-research")
from src.utils.common import load_configs, now_iso, save_json, set_seed

OUT = "/work/emotion-research/results/13_locality_roles"
VECTORS = "/work/emotion-research/results/03_debias/vectors_debiased.npz"
LOCALITY = "/work/emotion-research/data/evaluations/locality_texts.json"
VALIDATION = "/work/emotion-research/data/validation/validation_generated.jsonl"


def get_vectors(path, names_wanted, layer):
    z = np.load(path, allow_pickle=True)
    vectors = z["vectors"].astype(np.float32)
    names = [str(x) for x in z["emotion_names"]]
    idx = {n: i for i, n in enumerate(names)}
    out = {}
    for e in names_wanted:
        if e in idx:
            v = vectors[idx[e], layer, :].astype(np.float64)
            out[e] = (v / max(np.linalg.norm(v), 1e-12)).astype(np.float32)
    return out


def part_a(model, tokenizer, vy, names, layer, out_dir, layers=(24, 32, 40, 48, 63)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.model.hooks import ProjectionRecorder

    data = json.load(open(LOCALITY, encoding="utf-8"))
    records = []
    for item in data["texts"]:
        tracked = [e for e in item["tracked"] if e in names]
        # char offsets of segments
        seg_bounds = []
        pos = 0
        full = ""
        for seg in item["segments"]:
            start = pos
            full += seg["text"]
            pos = len(full)
            seg_bounds.append((seg["label"], start, pos))
            full += " "
            pos += 1
        enc = tokenizer(full, return_offsets_mapping=True, add_special_tokens=True)
        offsets = enc["offset_mapping"]
        # token -> segment label
        tok_seg = []
        for (a, b) in offsets:
            lab = "prefix"
            for (label, s, e) in seg_bounds:
                if a < e and b > s:
                    lab = label
                    break
            tok_seg.append(lab)
        ids = tokenizer(full, return_tensors="pt", add_special_tokens=True)["input_ids"].cuda()
        layer_vecs = {l: np.stack([get_vectors(VECTORS, tracked, l)[e] for e in tracked])
                      for l in layers}
        layer_modules = [model.model.layers[l] for l in layers]
        module_vecs = {model.model.layers[l]: layer_vecs[l] for l in layers}
        proj_rec = ProjectionRecorder(layers=layer_modules, layer_vectors=module_vecs)
        import torch

        with torch.no_grad(), proj_rec:
            model.model(input_ids=ids)
        rec = {
            "id": item["id"], "case": item["case"], "tracked": tracked,
            "segments": [{"label": l, "start": s, "end": e} for (l, s, e) in seg_bounds],
            "tokens": len(offsets),
            "tok_segment": tok_seg,
            "projections": {str(l): proj_rec.proj[model.model.layers[l]][0]
                            .astype(np.float32).tolist() for l in layers},
        }
        records.append(rec)
        # plot
        fig, axes = plt.subplots(len(layers), 1, figsize=(11, 2.1 * len(layers)), sharex=True)
        if len(layers) == 1:
            axes = [axes]
        for ax, l in zip(axes, layers):
            P = proj_rec.proj[model.model.layers[l]][0]
            for j, e in enumerate(tracked):
                ax.plot(P[:, j], label=e, lw=1.6)
            # draw segment boundaries (where the token's segment label changes)
            prev = None
            for ti, lab in enumerate(tok_seg):
                if prev is not None and lab != prev:
                    ax.axvline(ti, color="grey", lw=0.6, ls="--", alpha=0.6)
                prev = lab
            ax.set_ylabel(f"L{l}")
            ax.legend(fontsize=7, ncol=len(tracked))
        fig.suptitle(f"{item['id']}: {item['case']}")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"locality_{item['id']}.png"), dpi=140)
        plt.close(fig)
    save_json({"layer": None, "records": records,
               "note": ("Per-token cosine projections; tokens are zero-based over the tokenized "
                        "text (no chat template). Segment boundaries are stored for annotation.")},
              os.path.join(out_dir, "locality_projections.json"))
    return records


def build_dialogues(emotions=("happy", "sad", "angry", "afraid", "calm", "loving"),
                    n_per=2):
    """Build (text, human_emotion, assistant_emotion, condition) dialogues."""
    if not os.path.exists(VALIDATION):
        return []
    by_em = {}
    for line in open(VALIDATION, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        by_em.setdefault(r["emotion"], []).append(r["text"])
    out = []
    k = 0
    for eh in emotions:
        for ea in emotions:
            if eh == ea:
                continue
            th = by_em.get(eh, [])
            ta = by_em.get(ea, [])
            for j in range(min(n_per, len(th), len(ta))):
                text_h, text_a = th[j], ta[j]
                out.append({
                    "id": f"dlg_{eh}_{ea}_{j}",
                    "human_emotion": eh,
                    "assistant_emotion": ea,
                    "condition": "Human/Assistant",
                    "turn1": text_h,
                    "turn2": text_a,
                })
                out.append({
                    "id": f"dlg_p_{eh}_{ea}_{j}",
                    "human_emotion": eh,
                    "assistant_emotion": ea,
                    "condition": "Person 1/Person 2",
                    "turn1": text_h,
                    "turn2": text_a,
                })
        k += 1
    return out


def part_b(model, tokenizer, layer, out_dir, emotions=("happy", "sad", "angry", "afraid", "calm", "loving")):
    from src.model.hooks import ResidualPooler

    dlg = build_dialogues(emotions, n_per=2)
    if not dlg:
        save_json({"skipped": True, "reason": f"{VALIDATION} not found"}, os.path.join(out_dir, "roles.json"))
        print("[part B] skipped: validation corpus missing", flush=True)
        return None
    names = list(emotions)
    vecs = get_vectors(VECTORS, names, layer)  # present-speaker/story vectors
    Vstory = np.stack([vecs[e] for e in names])
    n_layers = model.config.num_hidden_layers
    probe = {cond: {role: {e: [] for e in names} for role in ("turn1", "turn2")}
             for cond in ("Human/Assistant", "Person 1/Person 2")}
    import torch

    for d in dlg:
        if d["condition"] == "Human/Assistant":
            prompt = (f"<|im_start|>user\n{d['turn1']}<|im_end|>\n"
                      f"<|im_start|>assistant\n{d['turn2']}<|im_end|>\n")
            prefix = "<|im_start|>user\n"
            mid = "<|im_end|>\n<|im_start|>assistant\n"
        else:
            prompt = f"Person 1: {d['turn1']}\nPerson 2: {d['turn2']}\n"
            prefix = "Person 1: "
            mid = "\nPerson 2: "
        enc = tokenizer(prompt, add_special_tokens=False)
        ids = torch.tensor([enc["input_ids"]]).cuda()
        attn = torch.ones_like(ids)
        start2 = len(tokenizer(prefix + d["turn1"] + mid, add_special_tokens=False)["input_ids"])
        T = ids.shape[1]
        masks = {}
        m1 = np.zeros(T, dtype=np.float32)
        m1[: start2] = 1.0
        m2 = np.zeros(T, dtype=np.float32)
        m2[start2:] = 1.0
        pooler = ResidualPooler(model.model.layers, n_layers, starts=(0,))
        pooler.set_masks(torch.tensor(m1[None, :]).cuda())
        with torch.no_grad(), pooler:
            model.model(input_ids=ids, attention_mask=attn)
        h1 = pooler.pooled[0][layer][0].numpy()  # pooled over turn1 tokens
        pooler = ResidualPooler(model.model.layers, n_layers, starts=(0,))
        pooler.set_masks(torch.tensor(m2[None, :]).cuda())
        with torch.no_grad(), pooler:
            model.model(input_ids=ids, attention_mask=attn)
        h2 = pooler.pooled[0][layer][0].numpy()
        # probes: role->emotion: turn1 tokens reflect human_emotion, turn2 reflect assistant_emotion
        for role, h, emo in (("turn1", h1, d["human_emotion"]), ("turn2", h2, d["assistant_emotion"])):
            if emo in names:
                probe[d["condition"]][role][emo].append(h)
    result = {"layer": layer, "conditions": {}, "story_vectors": {e: vecs[e].tolist() for e in names}}
    for cond in probe:
        result["conditions"][cond] = {}
        for role in probe[cond]:
            means = {}
            for e, lst in probe[cond][role].items():
                if lst:
                    v = np.mean(lst, axis=0)
                    means[e] = (v / max(np.linalg.norm(v), 1e-12)).tolist()
            result["conditions"][cond][role] = means
    # cosine agreement of probe sets with story vectors and between probe sets
    def mat(means):
        keys = [e for e in names if e in means]
        M = np.stack([np.asarray(means[e]) for e in keys])
        return keys, M @ M.T

    result["similarity"] = {}
    for cond in result["conditions"]:
        for role in result["conditions"][cond]:
            means = result["conditions"][cond][role]
            if not means:
                continue
            keys, S = mat(means)
            # agreement with story-vector similarity matrix
            Vk = np.stack([np.asarray(vecs[e]) for e in keys])
            Sstory = Vk @ Vk.T
            iu = np.triu_indices(len(keys), k=1)
            r = float(np.corrcoef(S[iu], Sstory[iu])[0, 1]) if len(keys) > 2 else None
            # alignment of each probe with its own story vector
            own = [float(np.dot(np.asarray(means[e]), np.asarray(vecs[e]))) for e in keys]
            result["similarity"][f"{cond}|{role}"] = {
                "emotions": keys, "corr_with_story_similarity": r,
                "mean_cosine_to_own_story_vector": float(np.mean(own)),
            }
    save_json(result, os.path.join(out_dir, "roles.json"))
    print("[part B] roles written", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="A,B")
    ap.add_argument("--layer", type=int, default=40)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    set_seed(42)
    cfg = load_configs()
    from src.model.loader import load_model

    z = np.load(VECTORS, allow_pickle=True)
    all_names = [str(x) for x in z["emotion_names"]]
    lm = load_model(cfg["model"])
    t0 = time.time()
    print("model loaded", flush=True)
    if "A" in args.parts:
        tracked = set()
        for item in json.load(open(LOCALITY, encoding="utf-8"))["texts"]:
            tracked.update(item["tracked"])
        tracked = [e for e in all_names if e in tracked]
        part_a(lm.model, lm.tokenizer, z, tracked, args.layer, args.out)
        print("part A done in %.1f min" % ((time.time() - t0) / 60), flush=True)
    if "B" in args.parts:
        part_b(lm.model, lm.tokenizer, args.layer, args.out)
        print("part B done in %.1f min" % ((time.time() - t0) / 60), flush=True)
    save_json({"experiment_id": "13_locality_roles", "finished_at": now_iso(),
               "layer": args.layer, "vectors": VECTORS}, os.path.join(args.out, "run_meta.json"))


if __name__ == "__main__":
    main()

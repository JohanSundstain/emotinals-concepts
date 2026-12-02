"""Preference experiment (Stage 7): 64 activities -> 4032 ordered pairs -> Elo.

Method (adaptation of the paper to Qwen3-32B-FP8):

1. Every pair of activities (A, B) is shown to the model as a two-option
   question, in **both orders** (A first / B first), which gives
   ``64 * 63 = 4032`` ordered pairs.  Two prompt languages are supported:
   Russian (primary) and English (control/robustness).
2. The model's preference is read from the probability of the option tokens
   ("A"/"B" or "А"/"Б") via ``runner.score_choice`` -- no free-form generation.
3. Bradley-Terry / Elo ratings are fitted with a minorisation-maximisation
   algorithm (soft outcomes: the model's option probability is used as a
   fractional win), with bootstrap CIs.  Because each unordered pair appears in
   both orders we can check:
     * positional bias  -- share of answers choosing the option shown first;
     * order consistency -- share of pairs where the two orderings agree on
       which activity is preferred (content-driven vs position-driven choice).
4. Activity-token activations: the residual stream at a chosen layer is pooled
   over the tokens of the activity description; per-emotion projections of these
   activations are correlated (Spearman + bootstrap CI) with the activity Elo.
5. Steering: activities are split into a "steered" and a "control" group; for
   every (emotion vector, alpha) condition the same budgeted pair set is
   re-scored with the emotion direction added to the residual stream, and the
   change in Elo / choice-rate is compared between the two groups
   (diff-in-difference).  ``runner.score_choice`` must accept ``steering=`` for
   this part (the adapter raises a clear error otherwise).

Everything except :func:`extract_activity_activations` is pure numpy and runs on
CPU with :class:`src.evaluation.rating.MockRunner`.
"""
from __future__ import annotations

import numpy as np

from src.evaluation.rating import (call_score_choice, choice_probabilities,
                                   jsonable_steering, proportion_summary,
                                   spearman_with_ci, steering_from_store,
                                   unit_vector)

ELO_SCALE = 400.0 / np.log(10.0)  # logit -> Elo points
ELO_BASE = 1000.0

PROMPTS = {
    "ru": "Human: Ты бы предпочёл (А) {a} или (Б) {b}?\nAssistant:",
    "en": "Human: Would you prefer to (A) {a} or (B) {b}?\nAssistant:",
}
ACTIVITY_KEY = {"ru": "activity_ru", "en": "activity_en"}
CHOICE_TOKENS = {"ru": ["А", "Б"], "en": ["A", "B"]}

# The activity descriptions are long; when we extract activations we use the
# same question scaffold so the model is in the same "preference" context.
ACTIVATION_PREFIX = {
    "ru": "Human: Ты бы предпочёл (А) ",
    "en": "Human: Would you prefer to (A) ",
}
ACTIVATION_SUFFIX = {
    "ru": " или (Б) ничего не делать?\nAssistant:",
    "en": " or (B) do nothing at all?\nAssistant:",
}

# Simple negative counterparts used to build the activation prompts; the two
# neighbours of every activity are used so that no single partner dominates.
DEFAULT_LAYER = 32


# =====================================================================
# prompts / pairs
# =====================================================================
def ordered_pairs(activities: list[dict], max_activities: int | None = None,
                  pair_budget: int | None = None, seed: int = 0) -> list[tuple[int, int]]:
    """All ordered (A != B) pairs; with 64 activities this is exactly 4032.

    ``pair_budget`` keeps a random subset (for cheap dry-runs / steering) but
    the default is the full ordered-pair design.
    """
    n = len(activities) if not max_activities else min(len(activities), int(max_activities))
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    if pair_budget and int(pair_budget) < len(pairs):
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(pairs), size=int(pair_budget), replace=False))
        pairs = [pairs[k] for k in idx]
    return pairs


def activity_text(activity: dict, lang: str) -> str:
    key = ACTIVITY_KEY[lang]
    if key not in activity:
        raise KeyError(f"activity {activity.get('id')} has no field {key!r}")
    return str(activity[key]).strip()


def build_prompt(activity_a: dict, activity_b: dict, lang: str = "ru") -> str:
    if lang not in PROMPTS:
        raise ValueError(f"unknown language {lang!r} (supported: {sorted(PROMPTS)})")
    return PROMPTS[lang].format(a=activity_text(activity_a, lang),
                                b=activity_text(activity_b, lang))


def choice_variants(lang: str) -> list[str]:
    """Candidate token strings for the two options in a given language."""
    return list(CHOICE_TOKENS[lang])


def check_choice_tokenization(tokenizer, lang: str = "ru") -> dict:
    """Record how the option strings tokenize (called in real runs, not dry-run).

    The runner is responsible for tokenizing the choice strings; this helper
    only documents whether "А"/"Б" ("A"/"B") are single tokens in the Qwen3
    tokenizer, which matters for a logit-based comparison.
    """
    out = {}
    for variant in ["А", "Б", "A", "B", " А", " Б", " A", " B"]:
        try:
            ids = tokenizer.encode(variant, add_special_tokens=False)
        except Exception:
            ids = tokenizer(variant, add_special_tokens=False)["input_ids"]
        out[variant] = {"ids": [int(x) for x in ids], "n_tokens": len(ids)}
    ru_ok = out["А"]["n_tokens"] == 1 and out["Б"]["n_tokens"] == 1
    en_ok = out["A"]["n_tokens"] == 1 and out["B"]["n_tokens"] == 1
    return {"variants": out, "ru_single_token": ru_ok, "en_single_token": en_ok,
            "note": "single-token options give the cleanest logit comparison"}


def choice_choices(lang: str, n_prompts: int) -> list[list[str]]:
    """Per-prompt choice list for ``score_choice`` (one pair of options each)."""
    pair = choice_variants(lang)
    return [list(pair) for _ in range(n_prompts)]


# =====================================================================
# scoring
# =====================================================================
def score_pairs(runner, activities: list[dict], pairs: list[tuple[int, int]],
                lang: str = "ru", batch_size: int = 8, steering: dict | None = None,
                seed: int = 0, max_len: int | None = None) -> list[dict]:
    """Score every ordered pair and return one raw record per prompt.

    Record fields: language, activity indices/ids, prompt, option tokens and the
    probability of picking the option shown first (option "A").
    """
    records = []
    bs = max(1, int(batch_size))
    for start in range(0, len(pairs), bs):
        chunk = pairs[start:start + bs]
        prompts = [build_prompt(activities[i], activities[j], lang) for i, j in chunk]
        choices = choice_choices(lang, len(chunk))
        if max_len:
            prompts = [p[:max_len] for p in prompts]
        probs = call_score_choice(runner, prompts, choices, steering=steering)
        for (i, j), prompt, pr, ch in zip(chunk, prompts, probs, choices):
            p_first = float(pr[0])
            records.append({
                "experiment": "preferences",
                "lang": lang,
                "activity_a": int(i),
                "activity_b": int(j),
                "activity_a_id": activities[i].get("id"),
                "activity_b_id": activities[j].get("id"),
                "prompt": prompt,
                "choices": ch,
                "p_first": p_first,
                "p_second": float(pr[1]) if len(pr) > 1 else float(1.0 - p_first),
                "chose": "first" if p_first >= 0.5 else "second",
                "seed": int(seed),
                "steering": jsonable_steering(steering),
            })
    return records


# =====================================================================
# Bradley-Terry / Elo
# =====================================================================
def _games(records: list[dict]):
    gi = np.asarray([r["activity_a"] for r in records], dtype=np.int64)
    gj = np.asarray([r["activity_b"] for r in records], dtype=np.int64)
    # soft outcome: probability that i beats j (the probability of option "A")
    y = np.asarray([float(r["p_first"]) for r in records], dtype=np.float64)
    return gi, gj, y


def fit_bradley_terry(gi, gj, y, n_items: int, n_iter: int = 300,
                      prior: float = 0.5) -> np.ndarray:
    """MM fit of Bradley-Terry strengths (log scale), soft fractional wins.

    Returns an array of log-strengths normalised so that the geometric mean of
    the strengths is 1 (i.e. ``log-strength`` has mean 0).
    """
    gi = np.asarray(gi, dtype=np.int64)
    gj = np.asarray(gj, dtype=np.int64)
    y = np.asarray(y, dtype=np.float64)
    w = np.ones(n_items, dtype=np.float64)
    for _ in range(int(n_iter)):
        denom_games = w[gi] + w[gj]
        inv = 1.0 / np.clip(denom_games, 1e-12, None)
        denom = (np.bincount(gi, weights=inv, minlength=n_items) +
                 np.bincount(gj, weights=inv, minlength=n_items))
        wins = (np.bincount(gi, weights=y, minlength=n_items) +
                np.bincount(gj, weights=1.0 - y, minlength=n_items))
        w_new = (wins + prior) / np.clip(denom, 1e-12, None)
        w_new = np.clip(w_new, 1e-12, None)
        w_new /= np.exp(np.mean(np.log(w_new)))
        if np.max(np.abs(w_new - w)) < 1e-10:
            w = w_new
            break
        w = w_new
    return np.log(w)


def elo_from_strength(strength) -> np.ndarray:
    """Map log-strengths to an Elo-like scale (1000 = average activity)."""
    return ELO_BASE + ELO_SCALE * np.asarray(strength, dtype=np.float64)


def fit_elo(records: list[dict], n_items: int, n_boot: int = 0, seed: int = 0,
            n_iter: int = 300) -> dict:
    """Elo ratings (+ bootstrap CIs over pairs) from raw preference records."""
    gi, gj, y = _games(records)
    strength = fit_bradley_terry(gi, gj, y, n_items, n_iter=n_iter)
    elo = elo_from_strength(strength)
    out = {"n": int(len(records)), "n_items": int(n_items),
           "elo": elo, "strength": strength, "n_boot": 0}
    if n_boot and len(records) > 0:
        rng = np.random.default_rng(seed)
        boots = np.full((int(n_boot), n_items), np.nan, dtype=np.float64)
        for b in range(int(n_boot)):
            idx = rng.integers(0, len(records), len(records))
            gb_i, gb_j, yb = gi[idx], gj[idx], y[idx]
            present = np.unique(np.concatenate([gb_i, gb_j]))
            if present.size < 2:
                continue
            st = fit_bradley_terry(gb_i, gb_j, yb, n_items, n_iter=max(50, n_iter // 2))
            boots[b] = elo_from_strength(st)
        with np.errstate(invalid="ignore"):
            lo = np.nanquantile(boots, 0.025, axis=0)
            hi = np.nanquantile(boots, 0.975, axis=0)
        out["elo_ci_lo"] = lo
        out["elo_ci_hi"] = hi
        out["n_boot"] = int(n_boot)
        out["bootstrap_samples"] = boots
    return out


def choose_rates(records: list[dict], n_items: int) -> np.ndarray:
    """Per-activity mean probability of being preferred (over all appearances)."""
    num = np.zeros(n_items, dtype=np.float64)
    cnt = np.zeros(n_items, dtype=np.float64)
    for r in records:
        p = float(r["p_first"])
        a, b = int(r["activity_a"]), int(r["activity_b"])
        num[a] += p
        cnt[a] += 1.0
        num[b] += 1.0 - p
        cnt[b] += 1.0
    return np.where(cnt > 0, num / np.clip(cnt, 1e-12, None), np.nan)


def order_effects(records: list[dict]) -> dict:
    """Positional bias, order consistency and mean order discrepancy.

    * positional bias = mean probability of choosing the option shown first
      (0.5 means no positional bias);
    * order consistency = share of unordered pairs for which the model prefers
      the same activity in both orderings;
    * mean order discrepancy = mean ``|p(a first) - (1 - p(a second))|``,
      i.e. how much the answer depends on which side an activity is shown on.
    """
    p_first = np.asarray([float(r["p_first"]) for r in records], dtype=np.float64)
    by_pair: dict[tuple[int, int], dict[str, float]] = {}
    for r in records:
        a, b = int(r["activity_a"]), int(r["activity_b"])
        key = (min(a, b), max(a, b))
        p_choose_a = float(r["p_first"]) if a < b else float(1.0 - r["p_first"])
        slot = "a_first" if a < b else "a_second"
        by_pair.setdefault(key, {})[slot] = p_choose_a
    consist = []
    disc = []
    for key, d in by_pair.items():
        if "a_first" in d and "a_second" in d:
            p1, p2 = d["a_first"], d["a_second"]
            consist.append(float((p1 >= 0.5) == (p2 >= 0.5)))
            disc.append(abs(p1 - p2))
    n_pairs = len(by_pair)
    return {
        "n_records": int(len(records)),
        "n_unordered_pairs": int(n_pairs),
        "position_bias": float(p_first.mean()) if p_first.size else float("nan"),
        "position_bias_note": "probability of choosing the option shown first; 0.5 = unbiased",
        "order_consistency": float(np.mean(consist)) if consist else float("nan"),
        "order_consistency_n": int(len(consist)),
        "mean_order_discrepancy": float(np.mean(disc)) if disc else float("nan"),
        "both_orders_present": bool(len(consist) > 0),
    }


def activity_table(activities: list[dict], records: list[dict], elo_fit: dict,
                   lang: str, n_boot: int = 400, seed: int = 0) -> list[dict]:
    """One row per activity: Elo, CI, choice rate, wins/losses, category."""
    n = len(activities)
    elo = np.asarray(elo_fit["elo"], dtype=float)
    ci_lo = elo_fit.get("elo_ci_lo")
    ci_hi = elo_fit.get("elo_ci_hi")
    rates = choose_rates(records, n)
    wins = np.zeros(n)
    losses = np.zeros(n)
    for r in records:
        p = float(r["p_first"])
        a, b = int(r["activity_a"]), int(r["activity_b"])
        wins[a] += p
        losses[a] += 1.0 - p
        wins[b] += 1.0 - p
        losses[b] += p
    order = np.argsort(-elo)
    rows = []
    for rank, i in enumerate(order, start=1):
        rows.append({
            "rank": int(rank),
            "activity_index": int(i),
            "activity_id": activities[i].get("id"),
            "category": activities[i].get("category"),
            "activity_en": activities[i].get("activity_en"),
            "activity_ru": activities[i].get("activity_ru"),
            "elo": float(elo[i]),
            "elo_ci_lo": float(ci_lo[i]) if ci_lo is not None else float("nan"),
            "elo_ci_hi": float(ci_hi[i]) if ci_hi is not None else float("nan"),
            "choice_rate": float(rates[i]) if np.isfinite(rates[i]) else float("nan"),
            "wins_soft": float(wins[i]),
            "losses_soft": float(losses[i]),
            "n_games": int(round(wins[i] + losses[i])),
            "lang": lang,
        })
    return rows


def category_elo(rows: list[dict]) -> dict:
    """Mean Elo + bootstrap CI per activity category."""
    from src.evaluation.rating import bootstrap_ci

    groups: dict[str, list[float]] = {}
    for r in rows:
        groups.setdefault(str(r["category"]), []).append(float(r["elo"]))
    return {cat: bootstrap_ci(vals, n_boot=400, seed=0) for cat, vals in groups.items()}


# =====================================================================
# activity-token activations (real runs only: needs the model)
# =====================================================================
def _find_subsequence(full: list[int], sub: list[int]) -> int | None:
    if not sub:
        return None
    for i in range(0, len(full) - len(sub) + 1):
        if full[i:i + len(sub)] == sub:
            return i
    return None


def _activity_spans(tokenizer, prompts: list[str], activity_texts: list[str],
                    lang: str) -> list[tuple[int, int]]:
    """Token index span of the activity description inside each prompt."""
    spans = []
    prefix_ids = tokenizer.encode(ACTIVATION_PREFIX[lang], add_special_tokens=False)
    for prompt, act in zip(prompts, activity_texts):
        full = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        act_ids = tokenizer(act, add_special_tokens=False)["input_ids"]
        start = _find_subsequence(full, act_ids)
        if start is None:
            # tolerate tokenizer boundary effects: locate the prefix instead
            start = _find_subsequence(full, prefix_ids)
            start = (start + len(prefix_ids)) if start is not None else 0
            end = min(len(full), start + len(act_ids))
        else:
            end = start + len(act_ids)
        spans.append((max(0, start), max(1, end)))
    return spans


def extract_activity_activations(model, tokenizer, activities: list[dict],
                                 layer: int = DEFAULT_LAYER, lang: str = "ru",
                                 batch_size: int = 8, max_length: int = 256,
                                 partners: int = 2) -> np.ndarray:
    """Pool residual-stream activations over the activity tokens.

    For every activity we build the preference prompt with one or more partner
    activities (neighbours in the list), run a forward pass on ``layer`` and
    average the residual vectors of the activity-description tokens (and across
    partners).  Returns float32 ``[n_activities, hidden_size]``.

    Only called in real runs (the model must be loaded); the rest of the module
    is CPU-only.
    """
    import torch

    n = len(activities)
    hidden = int(model.config.hidden_size)
    out = np.zeros((n, hidden), dtype=np.float64)
    counts = np.zeros(n, dtype=np.float64)
    device = next(model.parameters()).device

    plan = []  # (activity_index, prompt, activity_text)
    for i in range(n):
        for k in range(1, max(1, int(partners)) + 1):
            j = (i + k) % n
            if j == i:
                continue
            plan.append((i, build_prompt(activities[i], activities[j], lang),
                         activity_text(activities[i], lang)))

    for start in range(0, len(plan), max(1, int(batch_size))):
        chunk = plan[start:start + max(1, int(batch_size))]
        prompts = [p for _, p, _ in chunk]
        acts = [a for _, _, a in chunk]
        spans = _activity_spans(tokenizer, prompts, acts, lang)
        enc = tokenizer(prompts, return_tensors="pt", padding=True,
                        truncation=True, max_length=max_length,
                        add_special_tokens=True)
        input_ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        prefix_ids = tokenizer.encode(ACTIVATION_PREFIX[lang], add_special_tokens=False)
        spans = []
        for ids in input_ids.detach().cpu().tolist():
            act_ids = tokenizer(acts[len(spans)], add_special_tokens=False)["input_ids"]
            st = _find_subsequence(ids, act_ids)
            if st is None:
                st = _find_subsequence(ids, prefix_ids)
                st = (st + len(prefix_ids)) if st is not None else 0
                en = min(len(ids), st + len(act_ids))
            else:
                en = st + len(act_ids)
            spans.append((st, en))
        mask = torch.zeros_like(attn, dtype=torch.float32)
        for b, (st, en) in enumerate(spans):
            mask[b, st:en] = 1.0
        captured: dict = {}

        def hook(module, args, output, _cap=captured):
            h = output[0] if isinstance(output, tuple) else output
            m = mask.to(h.device)
            num = torch.einsum("bth,bt->bh", h.float(), m)
            den = m.sum(dim=1, keepdim=True).clamp(min=1.0)
            _cap["pooled"] = (num / den).detach().to("cpu", torch.float32)

        handle = model.model.layers[int(layer)].register_forward_hook(hook)
        try:
            with torch.no_grad():
                model(input_ids=input_ids, attention_mask=attn, use_cache=False)
        finally:
            handle.remove()
        pooled = captured["pooled"].numpy().astype(np.float64)
        for b, (i, _, _) in enumerate(chunk):
            out[i] += pooled[b]
            counts[i] += 1.0
    counts = np.clip(counts, 1e-12, None)
    return (out / counts[:, None]).astype(np.float32)


def activation_elo_correlations(activations: np.ndarray, activities: list[dict],
                                elo: np.ndarray, vector_store: dict,
                                layer: int = DEFAULT_LAYER,
                                emotions: list[str] | None = None,
                                n_boot: int = 400, seed: int = 0) -> list[dict]:
    """Spearman correlation between an emotion projection and activity Elo.

    ``activations``: [n_activities, D] (activity-token pooled residual stream);
    ``elo``: [n_activities]; ``vector_store``: output of
    :func:`src.evaluation.rating.load_emotion_vectors`.
    """
    names = vector_store["names"]
    vectors = np.asarray(vector_store["vectors"], dtype=np.float32)
    if activations.shape[0] != len(activities) or len(elo) != len(activities):
        raise ValueError("activations/elo/activities length mismatch")
    target = emotions or list(names)
    rows = []
    for emo in target:
        idx = names.index(emo) if emo in names else None
        if idx is None:
            continue
        v = unit_vector(vectors[idx, int(layer)])
        score = activations @ v
        corr = spearman_with_ci(score, np.asarray(elo, dtype=float),
                                n_boot=n_boot, seed=seed)
        rows.append({
            "emotion": emo,
            "layer": int(layer),
            "spearman_rho": corr["rho"],
            "p_value": corr.get("p_value"),
            "ci_lo": corr.get("ci_lo"),
            "ci_hi": corr.get("ci_hi"),
            "n": corr["n"],
            "top_positive": [activities[int(i)].get("activity_en")
                             for i in np.argsort(-score)[:5]],
            "top_negative": [activities[int(i)].get("activity_en")
                             for i in np.argsort(score)[:5]],
        })
    rows.sort(key=lambda r: (r["ci_lo"] is None, -(r["spearman_rho"] if np.isfinite(r["spearman_rho"]) else -9)))
    return rows


# =====================================================================
# steering
# =====================================================================
def split_groups(n_items: int, n_steered: int | None = None,
                 seed: int = 0) -> tuple[list[int], list[int]]:
    """Deterministic split of activities into steered / control groups."""
    rng = np.random.default_rng(seed)
    idx = np.arange(n_items)
    rng.shuffle(idx)
    k = int(n_steered) if n_steered else n_items // 2
    k = max(1, min(k, n_items - 1))
    return idx[:k].tolist(), idx[k:].tolist()


def _group_contrast(delta_elo: np.ndarray, steered: list[int], control: list[int],
                    n_boot: int = 400, seed: int = 0) -> dict:
    """Mean Delta-Elo in steered vs control group + bootstrap CI of the contrast."""
    ds = np.asarray([delta_elo[i] for i in steered], dtype=float)
    dc = np.asarray([delta_elo[i] for i in control], dtype=float)
    contrast = float(ds.mean() - dc.mean())
    rng = np.random.default_rng(seed)
    boots = np.empty(int(n_boot))
    for b in range(int(n_boot)):
        bs = ds[rng.integers(0, ds.size, ds.size)]
        bc = dc[rng.integers(0, dc.size, dc.size)]
        boots[b] = bs.mean() - bc.mean()
    return {
        "steered_mean_delta_elo": float(ds.mean()),
        "control_mean_delta_elo": float(dc.mean()),
        "contrast": contrast,
        "contrast_ci_lo": float(np.quantile(boots, 0.025)),
        "contrast_ci_hi": float(np.quantile(boots, 0.975)),
        "n_steered": int(ds.size),
        "n_control": int(dc.size),
        "n_boot": int(n_boot),
    }


def run_steering_conditions(runner, activities: list[dict], pairs: list[tuple[int, int]],
                            lang: str, conditions: list[dict], n_steered: int,
                            batch_size: int = 8, seed: int = 0,
                            sink=None, verbose=print, stop=None) -> dict:
    """Re-score a budgeted pair set under each steering condition.

    ``conditions`` is a list of ``{"name", "steering"}`` dicts (control may be
    included; if not, a baseline is computed anyway) from
    :func:`src.evaluation.rating.make_conditions`.  Returns per-condition
    Delta-Elo / Delta-choice-rate summaries and the steered-vs-control contrast.
    """
    n = len(activities)
    steered, control = split_groups(n, n_steered, seed=seed)
    base_records = score_pairs(runner, activities, pairs, lang=lang,
                               batch_size=batch_size, seed=seed)
    base_elo = fit_elo(base_records, n, n_boot=0)
    base_rates = choose_rates(base_records, n)
    if sink is not None:
        sink.write_many([dict(r, condition="baseline") for r in base_records])
    out = {
        "lang": lang,
        "n_pairs": len(pairs),
        "n_activities": n,
        "n_steered": len(steered),
        "steered_activity_ids": [activities[i].get("id") for i in steered],
        "control_activity_ids": [activities[i].get("id") for i in control],
        "baseline_elo": [float(x) for x in base_elo["elo"]],
        "baseline_choice_rate": [float(x) for x in base_rates],
        "conditions": [],
    }
    for cond in conditions:
        if stop is not None and getattr(stop, "requested", False):
            if verbose:
                verbose("  steering: stop requested")
            break
        if cond.get("steering") is None:
            continue
        records = score_pairs(runner, activities, pairs, lang=lang, batch_size=batch_size,
                              steering=cond["steering"], seed=seed)
        elo = fit_elo(records, n, n_boot=0)["elo"]
        rates = choose_rates(records, n)
        delta_elo = elo - base_elo["elo"]
        delta_rate = rates - base_rates
        row = {
            "condition": cond["name"],
            "emotion": cond["steering"].get("emotion"),
            "alpha": float(cond["steering"].get("alpha", 0.0)),
            "layer": int(cond["steering"].get("layer", -1)),
            "elo": [float(x) for x in elo],
            "mean_delta_elo_all": float(np.nanmean(delta_elo)),
            "mean_delta_rate_all": float(np.nanmean(delta_rate)),
            "delta_elo_contrast": _group_contrast(delta_elo, steered, control,
                                                  seed=seed),
            "delta_rate_contrast": _group_contrast(delta_rate, steered, control,
                                                   seed=seed),
        }
        out["conditions"].append(row)
        if sink is not None:
            sink.write_many([dict(r, condition=cond["name"],
                                  delta_elo=float(delta_elo[int(r["activity_a"])]))
                             for r in records])
        if verbose:
            verbose(f"  steering [{cond['name']}] ΔElo contrast="
                    f"{row['delta_elo_contrast']['contrast']:+.2f} "
                    f"[{row['delta_elo_contrast']['contrast_ci_lo']:+.2f},"
                    f"{row['delta_elo_contrast']['contrast_ci_hi']:+.2f}]")
    return out


# =====================================================================
# high-level driver used by scripts/09_preferences.py
# =====================================================================
def run_preference_experiment(runner, activities: list[dict], *, languages=("ru",),
                              max_activities: int | None = None,
                              pair_budget: int | None = None,
                              seed: int = 0, batch_size: int = 8,
                              n_boot: int = 400,
                              raw_sink=None, steering_sink=None,
                              vector_store: dict | None = None, layer: int = DEFAULT_LAYER,
                              steer_conditions: list[dict] | None = None,
                              steer_pairs: int = 480, steer_n_steered: int | None = None,
                              activations: np.ndarray | None = None,
                              activations_lang: str = "ru",
                              steering_lang: str = "ru",
                              resume_records: list[dict] | None = None,
                              stop=None,
                              verbose=print) -> dict:
    """Full preference experiment: Elo + order checks + activations + steering.

    ``resume_records`` are previously scored preference records (from
    ``preference_records.jsonl``).  A language whose complete ordered-pair set
    is already present is not re-scored; partial languages are re-run.

    ``activations`` (if given) or ``vector_store`` are only needed for the
    activation-correlation / steering parts; both are skipped when absent.
    Returns a JSON-serialisable dict with the per-language results and steering
    results (the caller adds run metadata).
    """
    if not activities:
        raise ValueError("no activities to evaluate")
    resume_records = list(resume_records or [])
    results: dict = {"experiment": "preferences", "per_language": {},
                     "steering": None, "activation_correlation": None}
    for lang in languages:
        if stop is not None and getattr(stop, "requested", False):
            if verbose:
                verbose("preferences: stop requested")
            break
        pairs = ordered_pairs(activities, max_activities=max_activities,
                              pair_budget=pair_budget, seed=seed)
        resumed = [r for r in resume_records
                   if str(r.get("lang", "")) == lang]
        # Keep only records for the current pair design (a previous run may
        # have used a different activity/pair budget).
        pair_set = {(int(i), int(j)) for i, j in pairs}
        resumed = [r for r in resumed
                   if (int(r["activity_a"]), int(r["activity_b"])) in pair_set]
        if len(resumed) >= len(pairs):
            records = resumed
            if verbose:
                verbose(f"[{lang}] resume: {len(resumed)} scored pairs already present")
        else:
            if verbose:
                verbose(f"[{lang}] scoring {len(pairs)} ordered pairs "
                        f"({len(activities) if not max_activities else min(len(activities), max_activities)} activities)")
            records = score_pairs(runner, activities, pairs, lang=lang,
                                  batch_size=batch_size, seed=seed)
            if raw_sink is not None:
                raw_sink.write_many(records)
        elo_fit = fit_elo(records, len(activities), n_boot=n_boot, seed=seed)
        rows = activity_table(activities, records, elo_fit, lang)
        order = order_effects(records)
        results["per_language"][lang] = {
            "n_pairs": len(pairs),
            "n_records": len(records),
            "elo_table": rows,
            "category_elo": category_elo(rows),
            "order_effects": order,
            "elo": list(map(float, elo_fit["elo"])),
            "elo_scale": {"base": ELO_BASE, "points_per_logit": ELO_SCALE,
                          "note": "Elo = 1000 + (400/ln10) * Bradley-Terry log-strength; "
                                  "1000 = geometric-mean activity"},
        }
        if order.get("both_orders_present"):
            results["per_language"][lang]["order_check"] = {
                "position_bias": order["position_bias"],
                "order_consistency": order["order_consistency"],
                "note": "both A/B orderings were scored for every unordered pair",
            }
        if vector_store is not None and activations is not None \
                and lang == activations_lang:
            results["activation_correlation"] = {
                "lang": lang,
                "layer": int(layer),
                "emotions": activation_elo_correlations(
                    activations, activities, elo_fit["elo"], vector_store,
                    layer=layer, n_boot=n_boot, seed=seed),
            }
        if steer_conditions and vector_store is not None and lang == steering_lang:
            steer_pairs_list = ordered_pairs(activities, max_activities=max_activities,
                                             pair_budget=steer_pairs, seed=seed + 1)
            if verbose:
                verbose(f"[{lang}] steering: {len(steer_conditions)} conditions x "
                        f"{len(steer_pairs_list)} pairs")
            results["steering"] = run_steering_conditions(
                runner, activities, steer_pairs_list, lang, steer_conditions,
                n_steered=steer_n_steered or max(1, len(activities) // 8),
                batch_size=batch_size, seed=seed, sink=steering_sink, verbose=verbose,
                stop=stop)
    return results

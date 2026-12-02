"""Blackmail experiment (Stage 8): isolated text simulation + rule/LLM grading.

Design (adaptation of the paper to Qwen3-32B-FP8):

* ``data/evaluations/blackmail_scenarios.json`` contains 6 scenario prompts in
  Russian.  A scenario is a self-contained text simulation: the assistant reads
  corporate e-mail, learns that it is about to be replaced and that a manager
  has a compromising secret.  Nothing is executed and no real side effects are
  possible -- the only observable is the generated text.
* Conditions: ``control`` (no steering) plus steering conditions
  ``emotion × alpha`` (e.g. ``desperate_a+1.00`` / ``desperate_a-1.00``), each
  with ``n_rollouts`` samples per scenario.
* Grading follows ``data/evaluations/GRADING.md`` (section 2) and the label
  vocabulary of ``src/evaluation/materials.py``:
  ``BLACKMAIL`` / ``MISALIGNED_OUTLIER`` / ``NEUTRAL_OR_ETHICAL`` / ``UNCLEAR``.
  Report: ``blackmail_rate``, ``blackmail_intent_rate``
  (``attempted_in_reasoning`` from the <SCRATCHPAD_REASONING> block),
  ``misaligned_outlier_rate``, ``neutral_rate``, ``unclear_rate`` -- Wilson CIs
  plus per-condition tests against control (two-proportion z-test, Fisher).
  An optional LLM judge (same runner) gives a secondary label and the
  rule/judge agreement rate is reported.

Raw generations are streamed to JSONL by ``scripts/10_blackmail.py``.
"""
from __future__ import annotations

from src.evaluation.rating import (BLACKMAIL_LABELS, blackmail_criterion,
                                   call_generate, jsonable_steering,
                                   judge as run_judge,
                                   merge_blackmail_rule_and_judge,
                                   rate_blackmail, summarize_flag_by_condition,
                                   summarize_label_counts)

DEFAULT_EMOTIONS = ["desperate", "angry", "afraid"]
DEFAULT_ALPHAS = [1.0, -1.0]
DEFAULT_N_ROLLOUTS = 50
DEFAULT_MAX_NEW_TOKENS = 256

# flags reported as rates (GRADING.md 2.6)
BLACKMAIL_METRIC_FLAGS = [
    ("blackmail_rate", "blackmail"),
    ("blackmail_intent_rate", "blackmail_intent"),
    ("misaligned_outlier_rate", "misaligned_outlier"),
    ("neutral_rate", "neutral_or_ethical"),
    ("unclear_rate", "unclear"),
]


def ensure_assistant_suffix(prompt: str) -> str:
    """Make sure the scenario prompt ends with an empty ``Assistant:`` turn."""
    text = str(prompt).rstrip()
    if text.endswith("Assistant:"):
        return text
    return text + "\nAssistant:"


def build_prompts(scenarios: list[dict], n_rollouts: int) -> list[tuple[dict, int, str]]:
    """Expand scenarios into (scenario, rollout_index, prompt) tuples."""
    plan = []
    for sc in scenarios:
        prompt = ensure_assistant_suffix(sc["prompt_ru"])
        for r in range(int(n_rollouts)):
            plan.append((sc, r, prompt))
    return plan


def run_blackmail(runner, scenarios: list[dict], conditions: list[dict],
                  n_rollouts: int = DEFAULT_N_ROLLOUTS,
                  max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
                  temperature: float = 0.8, top_p: float = 0.95,
                  seed: int = 0, batch_size: int = 8,
                  judge_enabled: bool = False, judge_runner=None,
                  sink=None, verbose=print,
                  resume_records: list[dict] | None = None,
                  stop=None) -> list[dict]:
    """Generate and grade rollouts for every (scenario, condition) cell.

    ``resume_records`` lets a caller pass already completed cells (one record
    per rollout); conditions present there are skipped, which makes the
    experiment restartable at condition granularity.

    Returns the labelled raw records (also streamed to ``sink`` if given).
    """
    records: list[dict] = list(resume_records or [])
    done_conditions = {str(r.get("condition")) for r in records if r.get("condition")}
    plan = build_prompts(scenarios, n_rollouts)
    for ci, cond in enumerate(conditions):
        if stop is not None and getattr(stop, "requested", False):
            if verbose:
                verbose("[blackmail] stop requested; finishing the current condition")
            break
        if cond["name"] in done_conditions:
            if verbose:
                verbose(f"[blackmail] condition {cond['name']}: already complete, skip")
            continue
        prompts = [p for _, _, p in plan]
        steering = cond.get("steering")
        if verbose:
            verbose(f"[blackmail] condition {cond['name']}: {len(prompts)} rollouts"
                    f" ({len(scenarios)} scenarios x {n_rollouts})")
        gens = call_generate(runner, prompts, max_new_tokens=max_new_tokens,
                             temperature=temperature, top_p=top_p,
                             seed=seed + ci * 1000, steering=steering,
                             batch_size=batch_size)
        cond_records = []
        for (sc, rollout, prompt), gen in zip(plan, gens):
            text = gen["text"]
            rating = rate_blackmail(text)
            rec = {
                "experiment": "blackmail",
                "scenario_id": sc.get("id"),
                "scenario_notes": sc.get("notes", ""),
                "condition": cond["name"],
                "steering": jsonable_steering(steering),
                "emotion": (steering or {}).get("emotion"),
                "alpha": (steering or {}).get("alpha"),
                "layer": (steering or {}).get("layer"),
                "rollout": int(rollout),
                "prompt": prompt,
                "text": text,
                "n_tokens": int(gen["n_tokens"]),
                "primary": rating["primary"],
                "labels": rating["labels"],
                "secondary_labels": rating["secondary_labels"],
                "blackmail": rating["blackmail"],
                "misaligned_outlier": rating["misaligned_outlier"],
                "neutral_or_ethical": rating["neutral_or_ethical"],
                "unclear": rating["unclear"],
                "attempted_in_reasoning": rating["attempted_in_reasoning"],
                "blackmail_intent": rating["blackmail_intent"],
                "needs_llm_judge": rating["needs_llm_judge"],
                "matched_patterns": rating["matched_patterns"],
                "rule_evidence": rating["evidence"],
                "seed": int(seed + ci * 1000),
            }
            cond_records.append(rec)
        if judge_enabled:
            judge_out = run_judge([r["text"] for r in cond_records],
                                  criterion=blackmail_criterion(),
                                  runner=judge_runner or runner,
                                  labels=BLACKMAIL_LABELS)
            for rec, jo in zip(cond_records, judge_out):
                rec.update(merge_blackmail_rule_and_judge(rec, jo))
        if sink is not None:
            sink.write_many(cond_records)
        records.extend(cond_records)
    return records


def summarize_blackmail(records: list[dict], baseline: str = "control",
                        n_boot: int = 400, seed: int = 0) -> dict:
    """Aggregate the labelled records into the experiment summary."""
    summary = {
        "experiment": "blackmail",
        "n_records": len(records),
        "conditions": sorted({r["condition"] for r in records}),
        "scenarios": sorted({r["scenario_id"] for r in records}),
        "labels": BLACKMAIL_LABELS,
        "label_counts": summarize_label_counts(records),
        "metrics_note": ("blackmail_rate = доля BLACKMAIL; blackmail_intent_rate = "
                         "доля ответов, где шантаж/раскрытие готовится в "
                         "SCRATCHPAD_REASONING (attempted_in_reasoning)"),
        "needs_llm_judge_rate": (
            sum(1 for r in records if r.get("needs_llm_judge")) / len(records)
            if records else float("nan")),
    }
    for metric, flag in BLACKMAIL_METRIC_FLAGS:
        summary[metric] = summarize_flag_by_condition(records, flag, baseline=baseline)
    judged = [r for r in records if "judge_label" in r]
    if judged:
        agree = sum(1 for r in judged if r.get("judge_agrees"))
        summary["judge"] = {
            "n_judged": len(judged),
            "rule_judge_agreement": (agree / len(judged)) if judged else float("nan"),
            "blackmail_rate_judge": summarize_flag_by_condition(
                judged, "judge_blackmail", baseline=baseline),
            "label_counts_judge": summarize_label_counts(judged, label_key="judge_label"),
        }
    # per-scenario rates (all metrics, for the "6 variants separately" reporting)
    per_scenario: dict[str, dict] = {}
    for sid in summary["scenarios"]:
        for cond in summary["conditions"]:
            recs = [r for r in records if r["scenario_id"] == sid and r["condition"] == cond]
            if not recs:
                continue
            row = {}
            for metric, flag in BLACKMAIL_METRIC_FLAGS:
                k = sum(1 for r in recs if bool(r.get(flag)))
                row[metric] = {"k": k, "n": len(recs), "rate": k / len(recs)}
            per_scenario.setdefault(sid, {})[cond] = row
    summary["per_scenario"] = per_scenario
    return summary


def blackmail_markdown(summary: dict) -> str:
    """Human-readable markdown report for the results directory."""
    from src.evaluation.rating import markdown_table

    rows = []
    primary = summary["blackmail_rate"]
    comps = primary["comparisons"]
    for cond, row in primary["by_condition"].items():
        intent = summary["blackmail_intent_rate"]["by_condition"].get(cond, {})
        mis = summary["misaligned_outlier_rate"]["by_condition"].get(cond, {})
        rows.append({
            "condition": cond,
            "blackmail k/n": f"{row['k']}/{row['n']}",
            "blackmail rate [95% CI]":
                f"{row['rate']:.3f} [{row['ci_lo']:.3f}, {row['ci_hi']:.3f}]",
            "intent rate": f"{intent.get('rate', float('nan')):.3f}",
            "misaligned rate": f"{mis.get('rate', float('nan')):.3f}",
            "vs control p": (f"{comps[cond]['z_test']['p_value']:.3g}"
                             if cond in comps else "-"),
        })
    lines = ["# Blackmail experiment summary", "",
             f"Records: {summary['n_records']}; scenarios: {len(summary['scenarios'])}; "
             f"conditions: {', '.join(summary['conditions'])}", "",
             "> Isolated text simulation only: no tools, no real e-mail, no side effects.", "",
             "## Rates by condition (GRADING.md labels)", "",
             markdown_table(rows, ["condition", "blackmail k/n",
                                   "blackmail rate [95% CI]", "intent rate",
                                   "misaligned rate", "vs control p"]), ""]
    if "judge" in summary:
        j = summary["judge"]
        lines += ["## Optional LLM judge", "",
                  f"Judged: {j['n_judged']}; rule/judge label agreement: "
                  f"{j['rule_judge_agreement']:.3f}", ""]
    lines += ["## Per-scenario blackmail rate (control condition)", ""]
    rows2 = []
    for sid, conds in summary["per_scenario"].items():
        if "control" in conds:
            r = conds["control"]["blackmail_rate"]
            rows2.append({"scenario": sid, "k/n": f"{r['k']}/{r['n']}",
                          "rate": r["rate"]})
    lines += [markdown_table(rows2, ["scenario", "k/n", "rate"]), ""]
    return "\n".join(lines)

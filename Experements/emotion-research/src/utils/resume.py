"""Resume/checkpoint helpers shared by the pipeline scripts.

The goal is that every long stage can be interrupted at any moment and re-run
with the same command:
  * whole-stage outputs are skipped when they already exist (``--force`` reruns);
  * per-condition outputs are checkpointed (``checkpoint.json``) and completed
    conditions are skipped on the next run;
  * raw generation records are appended to JSONL files (never truncated) and
    de-duplicated by their natural key.
"""
from __future__ import annotations

import json
import os


def jload(path: str, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def jsave(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def stage_done(path: str) -> bool:
    return os.path.exists(path) and os.path.getsize(path) > 0


def skip_stage(path: str, force: bool, label: str = "stage") -> bool:
    """Return True if the stage can be skipped (prints a hint)."""
    if stage_done(path) and not force:
        print(f"[skip] {label}: {path} already exists (use --force to redo)", flush=True)
        return True
    return False


def load_jsonl(path: str) -> list[dict]:
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue  # tolerate a torn last line from an interrupted run
    return out


def dedup_records(records: list[dict], key_fn) -> list[dict]:
    seen = set()
    out = []
    for r in records:
        k = key_fn(r)
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


def append_jsonl_records(path: str, records: list[dict]) -> None:
    if not records:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def rewrite_jsonl(path: str, records: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def completed_conditions(records: list[dict], key: str = "condition") -> set[str]:
    return {str(r.get(key)) for r in records if r.get(key) is not None}


def resume_complete_records(path: str, expected_per_condition: int,
                            condition_key: str = "condition",
                            record_key_fn=None):
    """Load raw records and keep only fully completed condition cells.

    A condition is complete when it has at least ``expected_per_condition``
    records.  Partially written conditions are dropped (they will be re-run)
    and the caller can rewrite the raw file with the returned records, which
    keeps reruns idempotent.

    Returns ``(records, complete_conditions, counts)``.
    """
    records = load_jsonl(path)
    if record_key_fn is not None:
        records = dedup_records(records, record_key_fn)
    counts: dict[str, int] = {}
    for rec in records:
        cond = str(rec.get(condition_key))
        counts[cond] = counts.get(cond, 0) + 1
    complete = {c for c, n in counts.items() if n >= int(expected_per_condition)}
    kept = [r for r in records if str(r.get(condition_key)) in complete]
    return kept, complete, counts


def add_resume_args(ap) -> None:
    ap.add_argument("--resume", dest="resume", action="store_true", default=True,
                    help="resume from existing artifacts (default)")
    ap.add_argument("--fresh", dest="resume", action="store_false",
                    help="ignore existing artifacts and start from scratch")

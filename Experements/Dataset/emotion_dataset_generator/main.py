"""Command-line entry point.

Commands:
    python main.py --check-api
    python main.py --mode mvp
    python main.py --mode full
    python main.py --mode full --resume
    python main.py --sample 10      (manual review of a random sample)
    python main.py --report         (print statistics and exit)
"""

import argparse
import atexit
import ctypes
import json
import logging
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import yaml

from generator import StoryGenerator, detect_model
from validator import Validator
from dataset import Store, slug

try:
    from lgbt import lgbt as _lgbt_bar  # optional progress-bar dependency
except Exception:
    _lgbt_bar = None

log = logging.getLogger("main")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _pid_alive(pid):
    """True if a Windows process with the given pid currently exists."""
    try:
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    except Exception:
        return True  # fail safe: assume alive if we cannot check


def _acquire_lock(data_dir):
    """Prevent two generation runs from writing to the same output directory."""
    os.makedirs(data_dir, exist_ok=True)
    lock_path = os.path.join(data_dir, ".generation.lock")
    if os.path.exists(lock_path):
        pid = None
        try:
            pid = int(open(lock_path, encoding="utf-8").read().strip())
        except Exception:
            pid = None
        if pid and _pid_alive(pid):
            print("ERROR: another generation process is already running (pid %d)." % pid)
            print("Stop it first, or delete the stale lock file: %s" % lock_path)
            raise SystemExit(1)
        try:
            os.remove(lock_path)  # stale lock left by a killed process
        except OSError:
            pass
    with open(lock_path, "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    return lock_path


def _release_lock(lock_path):
    try:
        os.remove(lock_path)
    except OSError:
        pass


def progress(iterable, total, mode):
    """Wrap `iterable` in a progress bar.

    Uses the `lgbt` package when installed; otherwise iterates plainly.
    """
    if _lgbt_bar is not None:
        return _lgbt_bar(iterable, total=total, desc="Combo", mode=mode)
    return iterable


def select_lists(cfg, emotions_data, topics):
    """Return (emotion_names, emotion_lookup, topics, stories_per_combination)."""
    mode = cfg["mode"]
    if mode not in ("mvp", "full"):
        raise ValueError("Unknown mode %r (expected mvp or full)" % mode)
    if mode == "full":
        names = [e["en"] for e in emotions_data]
        sel_topics = list(topics)
        spc = int(cfg["full"]["stories_per_combination"])
    else:
        names = [str(n).strip() for n in cfg["mvp"]["emotions"]]
        sel_topics = list(topics[: int(cfg["mvp"]["num_topics"])])
        spc = int(cfg["mvp"]["stories_per_combination"])
    known = {e["en"]: e for e in emotions_data}
    missing = [n for n in names if n not in known]
    if missing:
        raise ValueError("Emotions not found in emotions.json: %s" % missing)
    return names, known, sel_topics, spc


def check_api(cfg):
    base = cfg["base_url"].rstrip("/")
    print("Checking API at %s ..." % base)
    model = cfg["model"] or detect_model(base, timeout=cfg.get("timeout", 30))
    print("Model: %s" % model)
    gen = StoryGenerator(cfg, model, {"requests": 0, "api_errors": 0, "retries": 0},
                         threading.Lock())
    content, _rid = gen.client.chat([
        {"role": "user", "content": "Reply with exactly the word OK and nothing else."},
    ])
    print("Test completion: %r" % (content or "")[:80])
    print("API OK.")
    return model


def build_record(record_id, emotion, topic, story, model, gen_params,
                 status, request_id, attempt, rejection_reason=None):
    rec = {
        "id": record_id,
        "emotion": emotion,
        "topic": topic,
        "story": story,
        "model": model,
        "generation_parameters": gen_params,
        "status": status,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "attempt": attempt,
    }
    if rejection_reason:
        rec["rejection_reason"] = rejection_reason
    return rec


def run_generation(cfg, model, limit=0):
    data_dir = os.path.join(BASE_DIR, cfg["output_directory"])
    lock_path = _acquire_lock(data_dir)
    atexit.register(_release_lock, lock_path)
    emotions_data = load_json(os.path.join(BASE_DIR, "emotions.json"))
    topics = load_json(os.path.join(BASE_DIR, "topics.json"))
    names, lookup, sel_topics, spc = select_lists(cfg, emotions_data, topics)

    validator = Validator(cfg["validation"]["min_chars"], cfg["validation"]["max_chars"])
    validator.set_emotions(emotions_data)

    store = Store(data_dir)
    prev = store.load_progress() or {}
    prev_stats = prev.get("stats") or {}
    stats = {
        "requests": int(prev_stats.get("requests", 0)),
        "api_errors": int(prev_stats.get("api_errors", 0)),
        "retries": int(prev_stats.get("retries", 0)),
        "accepted": int(prev_stats.get("accepted", sum(store.stats_by_combo().values()))),
        "rejected": int(prev_stats.get("rejected", store.total_rejected)),
        "combinations_processed": int(prev_stats.get("combinations_processed", 0)),
    }
    stats_lock = threading.Lock()
    gen_params = {
        "temperature": cfg["temperature"],
        "top_p": cfg["top_p"],
        "max_tokens": cfg["max_tokens"],
    }

    planned = len(names) * len(sel_topics) * spc
    print("Mode: %s | emotions=%d topics=%d stories/combination=%d planned=%d"
          % (cfg["mode"], len(names), len(sel_topics), spc, planned))

    # Build the list of combinations still needing stories.
    todo = []
    for topic_idx, topic in enumerate(sel_topics, 1):
        for emotion in names:
            have = store.accepted_count(emotion, topic)
            if have < spc:
                todo.append((emotion, topic, topic_idx, spc - have))
    print("Combinations to process: %d (already complete: %d)"
          % (len(todo), len(names) * len(sel_topics) - len(todo)))
    if limit and limit > 0:
        todo = todo[:limit]
        print("Limited to first %d combinations." % len(todo))

    def process(item):
        emotion, topic, topic_idx, need = item
        gen = StoryGenerator(cfg, model, stats, stats_lock)
        next_idx = store.accepted_count(emotion, topic) + 1
        remaining = need
        max_rounds = max(1, int(cfg["max_retries"]))
        for round_no in range(1, max_rounds + 1):
            if remaining <= 0:
                break
            prior = store.prior_openings(emotion, topic)
            try:
                results = gen.generate(emotion, topic, remaining, prior)
            except Exception as e:  # network/parse failure: skip, retried on resume
                log.error("generate failed for %s / %s: %s", emotion, topic, e)
                break
            if round_no > 1:
                with stats_lock:
                    stats["retries"] += 1
            if not results:
                log.warning("No stories for %s / %s (round %d)", emotion, topic, round_no)
                continue
            for (story, request_id) in results:
                ok, reason = validator.validate(story, emotion, store.seen_keys)
                if ok:
                    rid = "%s_%03d_%03d" % (slug(emotion), topic_idx, next_idx)
                    rec = build_record(rid, emotion, topic, story, model,
                                       gen_params, "accepted", request_id, round_no)
                    store.add(rec)
                    next_idx += 1
                    remaining -= 1
                    with stats_lock:
                        stats["accepted"] += 1
                else:
                    rec = build_record(store.rejected_id(emotion, topic_idx),
                                       emotion, topic, story, model, gen_params,
                                       "rejected", request_id, round_no,
                                       rejection_reason=reason)
                    store.add(rec)
                    with stats_lock:
                        stats["rejected"] += 1
        with stats_lock:
            stats["combinations_processed"] += 1
        # Persist progress after each combination.
        store.save_progress({"mode": cfg["mode"],
                             "updated_at": datetime.now(timezone.utc).isoformat(),
                             "stats": dict(stats)})

    concurrency = max(1, int(cfg.get("concurrency", 1)))
    progress_mode = cfg.get("progress_bar_mode", "rainbow")
    if concurrency == 1:
        for item in progress(todo, len(todo), progress_mode):
            process(item)
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            for _ in progress(ex.map(process, todo), len(todo), progress_mode):
                pass

    store.save_progress({"mode": cfg["mode"],
                         "updated_at": datetime.now(timezone.utc).isoformat(),
                         "stats": dict(stats)})
    print("Done. See %s" % data_dir)
    return store


def compute_report(cfg):
    data_dir = os.path.join(BASE_DIR, cfg["output_directory"])
    store = Store(data_dir)
    names, _lookup, sel_topics, spc = select_lists(
        cfg, load_json(os.path.join(BASE_DIR, "emotions.json")),
        load_json(os.path.join(BASE_DIR, "topics.json")))

    accepted = 0
    rejected = 0
    per_emotion = {}
    total_len = 0
    stories_path = os.path.join(data_dir, "stories.jsonl")
    if os.path.exists(stories_path):
        with open(stories_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("status") == "accepted":
                    accepted += 1
                    total_len += len(r.get("story") or "")
                    emo = r.get("emotion")
                    per_emotion[emo] = per_emotion.get(emo, 0) + 1
    rejected_path = os.path.join(data_dir, "rejected.jsonl")
    if os.path.exists(rejected_path):
        with open(rejected_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rejected += 1

    prev = store.load_progress() or {}
    prev_stats = prev.get("stats") or {}

    planned = len(names) * len(sel_topics) * spc
    print("=" * 60)
    print("Dataset report (mode=%s)" % cfg["mode"])
    print("=" * 60)
    print("Planned stories:            %d" % planned)
    print("Generated stories:          %d" % (accepted + rejected))
    print("Accepted stories:           %d" % accepted)
    print("Rejected stories:           %d" % rejected)
    print("API errors:                 %d" % prev_stats.get("api_errors", 0))
    print("Retry requests:             %d" % prev_stats.get("retries", 0))
    print("Total API requests:         %d" % prev_stats.get("requests", 0))
    print("Combinations processed:     %d" % prev_stats.get("combinations_processed", 0))
    avg = (total_len / accepted) if accepted else 0.0
    print("Average story length:       %.1f chars" % avg)
    print("-" * 60)
    print("Stories per emotion (accepted):")
    expected = len(sel_topics) * spc
    for emo in names:
        n = per_emotion.get(emo, 0)
        flag = "" if n == expected else "  <-- MISMATCH"
        print("  %-18s %d/%d%s" % (emo, n, expected, flag))


def print_sample(cfg, n):
    data_dir = os.path.join(BASE_DIR, cfg["output_directory"])
    stories_path = os.path.join(data_dir, "stories.jsonl")
    if not os.path.exists(stories_path):
        print("No stories yet.")
        return
    rows = []
    with open(stories_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("status") == "accepted":
                rows.append(r)
    random.shuffle(rows)
    for r in rows[:n]:
        print("-" * 60)
        print("[%s] emotion=%s topic=%s" % (r.get("id"), r.get("emotion"), r.get("topic")))
        print(r.get("story"))
    print("-" * 60)
    print("Shown %d of %d accepted stories." % (min(n, len(rows)), len(rows)))


def main(argv=None):
    p = argparse.ArgumentParser(description="Emotional stories dataset generator")
    p.add_argument("--config", default=os.path.join(BASE_DIR, "config.yaml"))
    p.add_argument("--mode", choices=["mvp", "full"], default=None,
                   help="override the mode in config.yaml")
    p.add_argument("--resume", action="store_true",
                   help="resume (resume is automatic; flag kept for clarity)")
    p.add_argument("--check-api", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--sample", type=int, default=0,
                   help="print N random accepted stories for manual review")
    p.add_argument("--limit", type=int, default=0,
                   help="process at most N combinations (0 = all); for testing")
    args = p.parse_args(argv)

    # Ensure Cyrillic output is encoded as UTF-8 (Windows consoles may otherwise
    # default to a legacy codepage and garble --sample / --report output).
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    if args.mode:
        cfg["mode"] = args.mode

    if args.check_api:
        check_api(cfg)
        return 0

    if args.report:
        compute_report(cfg)
        return 0

    if args.sample > 0:
        print_sample(cfg, args.sample)
        return 0

    model = cfg["model"] or detect_model(cfg["base_url"], timeout=cfg.get("timeout", 30))
    print("Using model: %s" % model)
    store = run_generation(cfg, model, limit=args.limit)
    compute_report(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Verify that a generated dataset matches the planned structure.

Checks (for accepted stories in stories.jsonl):
  * total count == emotions x topics x stories_per_combination
  * every (emotion, topic) combination has exactly the required number of stories
  * per-emotion and per-topic counts are correct
  * no duplicate ids, no parse errors, no corrupt (non-UTF-8) lines
  * no unknown emotions or topics

Usage:
    python verify_dataset.py              # uses config.yaml (mode + output_directory)
    python verify_dataset.py --mode full
    python verify_dataset.py --data-dir data_full

Exit code: 0 = all checks passed, 1 = problems found.
"""

import argparse
import collections
import json
import os
import sys

import yaml

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main(argv=None):
    p = argparse.ArgumentParser(description="Verify generated dataset structure")
    p.add_argument("--config", default=os.path.join(BASE_DIR, "config.yaml"))
    p.add_argument("--mode", choices=["mvp", "full"], default=None)
    p.add_argument("--data-dir", default=None,
                   help="override output_directory from config")
    args = p.parse_args(argv)

    cfg = {}
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    mode = args.mode or cfg["mode"]
    data_dir = args.data_dir or os.path.join(BASE_DIR, cfg["output_directory"])

    all_emotions = [e["en"] for e in load_json(os.path.join(BASE_DIR, "emotions.json"))]
    all_topics = load_json(os.path.join(BASE_DIR, "topics.json"))

    if mode == "full":
        emotions = all_emotions
        topics = all_topics
        spc = int(cfg["full"]["stories_per_combination"])
    else:
        emotions = [str(n).strip() for n in cfg["mvp"]["emotions"]]
        topics = all_topics[: int(cfg["mvp"]["num_topics"])]
        spc = int(cfg["mvp"]["stories_per_combination"])

    expected_total = len(emotions) * len(topics) * spc
    print("=" * 66)
    print("Dataset verification (mode=%s)" % mode)
    print("=" * 66)
    print("Emotions: %d | Topics: %d | Stories/combination: %d" %
          (len(emotions), len(topics), spc))
    print("Planned stories: %d" % expected_total)

    stories_path = os.path.join(data_dir, "stories.jsonl")
    if not os.path.exists(stories_path):
        print("\nFAIL: %s not found" % stories_path)
        return 1

    accepted = 0
    parse_errors = 0
    corrupt_lines = 0
    ids = set()
    dup_ids = collections.Counter()
    combo_count = collections.Counter()
    per_emotion = collections.Counter()
    per_topic = collections.Counter()
    unknown_emotions = set()
    unknown_topics = set()

    with open(stories_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "\ufffd" in line:
                corrupt_lines += 1
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                parse_errors += 1
                continue
            if rec.get("status") != "accepted":
                continue
            accepted += 1
            rid = rec.get("id")
            if rid in ids:
                dup_ids[rid] += 1
            ids.add(rid)
            emo = rec.get("emotion")
            top = rec.get("topic")
            combo_count[(emo, top)] += 1
            per_emotion[emo] += 1
            per_topic[top] += 1
            if emo not in emotions:
                unknown_emotions.add(emo)
            if top not in topics:
                unknown_topics.add(top)

    problems = []

    # 1. total
    print("\nAccepted stories: %d (planned %d)" % (accepted, expected_total))
    if accepted != expected_total:
        problems.append("total count: got %d, expected %d" % (accepted, expected_total))

    # 2. duplicates
    print("Duplicate ids: %d" % len(dup_ids))
    if dup_ids:
        problems.append("duplicate ids: %d (e.g. %s)" %
                        (len(dup_ids), list(dup_ids)[:5]))

    # 3. parse / corrupt
    print("Parse errors: %d | Corrupt lines: %d" % (parse_errors, corrupt_lines))
    if parse_errors or corrupt_lines:
        problems.append("parse_errors=%d corrupt_lines=%d" % (parse_errors, corrupt_lines))

    # 4. unknown values
    print("Unknown emotions: %d | Unknown topics: %d" %
          (len(unknown_emotions), len(unknown_topics)))
    if unknown_emotions:
        problems.append("unknown emotions: %s" % sorted(unknown_emotions)[:10])
    if unknown_topics:
        problems.append("unknown topics: %s" % sorted(unknown_topics)[:10])

    # 5. per-combination completeness
    expected_combos = set()
    for t in topics:
        for e in emotions:
            expected_combos.add((e, t))
    missing = sorted(expected_combos - set(combo_count.keys()))
    overfilled = sorted((k for k, v in combo_count.items() if v != spc), key=str)
    underfilled = [k for k in expected_combos if combo_count.get(k, 0) < spc]
    print("Missing combinations: %d" % len(missing))
    print("Combinations with wrong story count: %d" % len(overfilled))
    if missing:
        problems.append("missing combinations: %d (e.g. %s)" %
                        (len(missing), missing[:5]))
    if overfilled:
        problems.append("combinations with !=%d stories: %d (e.g. %s)" %
                        (spc, len(overfilled), overfilled[:5]))
    if underfilled:
        problems.append("underfilled combinations: %d" % len(underfilled))

    # 6. per-emotion
    emo_mismatch = [(e, per_emotion.get(e, 0)) for e in emotions
                    if per_emotion.get(e, 0) != len(topics) * spc]
    print("Emotions with wrong total: %d" % len(emo_mismatch))
    if emo_mismatch:
        problems.append("emotion mismatches: %s" % emo_mismatch[:10])

    # 7. per-topic
    top_mismatch = [(t, per_topic.get(t, 0)) for t in topics
                    if per_topic.get(t, 0) != len(emotions) * spc]
    print("Topics with wrong total: %d" % len(top_mismatch))
    if top_mismatch:
        problems.append("topic mismatches: %s" % top_mismatch[:10])

    # 8. rejected file sanity
    rejected_path = os.path.join(data_dir, "rejected.jsonl")
    rej_count = 0
    rej_errors = 0
    if os.path.exists(rejected_path):
        with open(rejected_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if "\ufffd" in line:
                    rej_errors += 1
                    continue
                try:
                    json.loads(line)
                    rej_count += 1
                except ValueError:
                    rej_errors += 1
    print("\nRejected stories: %d (parse/corrupt: %d)" % (rej_count, rej_errors))

    print("\n" + "=" * 66)
    if problems:
        print("RESULT: FAIL")
        for pr in problems:
            print("  - %s" % pr)
        return 1
    print("RESULT: PASS - all %d stories present and correctly grouped" % accepted)
    return 0


if __name__ == "__main__":
    sys.exit(main())

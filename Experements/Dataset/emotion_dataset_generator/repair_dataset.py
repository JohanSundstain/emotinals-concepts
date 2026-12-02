"""Repair a dataset directory: remove duplicate ids and corrupt/invalid lines,
then drop the stale checkpoint so resume rebuilds from the cleaned files.

Streams line-by-line (safe for multi-hundred-MB files).

Usage:
    python repair_dataset.py [data_dir]
"""

import json
import os
import sys


def repair(path):
    if not os.path.exists(path):
        print("skip (missing):", path)
        return
    seen = set()
    tmp = path + ".tmp"
    n_corrupt = 0
    n_parse = 0
    n_dup = 0
    n_kept = 0
    with open(path, "rb") as fin, open(tmp, "w", encoding="utf-8") as fout:
        for raw_line in fin:
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError:
                n_corrupt += 1
                continue
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                n_parse += 1
                continue
            rid = rec.get("id")
            if rid is not None and rid in seen:
                n_dup += 1
                continue
            if rid is not None:
                seen.add(rid)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_kept += 1
    os.replace(tmp, path)
    print("  %-14s kept=%d  removed: corrupt=%d parse=%d dup=%d"
          % (os.path.basename(path), n_kept, n_corrupt, n_parse, n_dup))


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else \
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_full")
    print("Repairing directory:", d)
    repair(os.path.join(d, "stories.jsonl"))
    repair(os.path.join(d, "rejected.jsonl"))

    prog = os.path.join(d, "progress.json")
    if os.path.exists(prog):
        os.remove(prog)
        print("removed stale progress.json (rebuilt on next run)")
    print("done")


if __name__ == "__main__":
    main()

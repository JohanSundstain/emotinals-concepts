"""Disk-backed storage: JSONL files, dedup keys, and resume state.

Nothing about the full dataset is kept in memory; only per-combination counters
and dedup hashes are. Records are appended and flushed immediately so an
interrupted run never loses accepted stories.
"""

import json
import os
import re
import threading

from validator import dedup_key

log = __import__("logging").getLogger("dataset")


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", (s or "").lower()).strip("_")


def combo_key(emotion, topic):
    return "%s\t%s" % (emotion, topic)


class Store:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self.stories_path = os.path.join(data_dir, "stories.jsonl")
        self.rejected_path = os.path.join(data_dir, "rejected.jsonl")
        self.progress_path = os.path.join(data_dir, "progress.json")
        self.lock = threading.Lock()
        self.counts = {}       # combo_key -> accepted count
        self.openings = {}     # combo_key -> [first 80 chars, ...] (accepted)
        self.seen_keys = set()  # dedup keys already written to disk
        self.total_accepted = 0
        self.total_rejected = 0
        self._scan()
        self.rej_seq = self.total_rejected

    def rejected_id(self, emotion, topic_idx):
        with self.lock:
            self.rej_seq += 1
            return "%s_%03d_r%05d" % (slug(emotion), topic_idx, self.rej_seq)

    def _scan(self):
        for path in (self.stories_path, self.rejected_path):
            if not os.path.exists(path):
                continue
            # errors="replace" keeps _scan working even if a previous run was
            # killed mid-write and left an invalid UTF-8 byte in the file.
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if "\ufffd" in line:  # corrupt line: skip it
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    story = rec.get("story") or ""
                    self.seen_keys.add(dedup_key(story))
                    if rec.get("status") == "accepted":
                        key = combo_key(rec.get("emotion"), rec.get("topic"))
                        self.counts[key] = self.counts.get(key, 0) + 1
                        self.openings.setdefault(key, []).append(story[:80])
                        self.total_accepted += 1
                    else:
                        self.total_rejected += 1

    def accepted_count(self, emotion, topic):
        return self.counts.get(combo_key(emotion, topic), 0)

    def prior_openings(self, emotion, topic):
        return self.openings.get(combo_key(emotion, topic), [])

    def seen(self):
        return self.seen_keys

    def add(self, record):
        """Write one record. `record["status"]` selects the target file."""
        is_rejected = record.get("status") == "rejected"
        path = self.rejected_path if is_rejected else self.stories_path
        with self.lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
            story = record.get("story") or ""
            self.seen_keys.add(dedup_key(story))
            if not is_rejected:
                key = combo_key(record.get("emotion"), record.get("topic"))
                self.counts[key] = self.counts.get(key, 0) + 1
                self.openings.setdefault(key, []).append(story[:80])

    def save_progress(self, payload):
        with self.lock:
            tmp = self.progress_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self.progress_path)

    def load_progress(self):
        if not os.path.exists(self.progress_path):
            return None
        try:
            with open(self.progress_path, encoding="utf-8") as f:
                return json.load(f)
        except (ValueError, OSError):
            return None

    def stats_by_combo(self):
        return dict(self.counts)

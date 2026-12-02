"""Streaming access to the prepared emotion-story dataset (JSONL).

The dataset itself is never modified and never loaded into memory as a whole.
Two access patterns are supported:

* :func:`iter_stories` / :func:`iter_story_batches` -- a single forward pass
  over the file, validating every record and skipping incomplete/rejected
  ones.  This is what extraction and auditing use.
* :class:`StoryIndex` -- a compact on-disk index of byte offsets, emotions and
  ids (a few MB for 205k stories).  It allows a stage to process stories
  grouped by emotion without holding the texts in RAM: build once, then
  ``seek`` to the required rows.  The index is validated against the dataset
  size/mtime and is rebuilt automatically when the dataset changes.

Record schema (required): ``id``, ``emotion``, ``story``.
Optional: ``topic``, ``model``, ``generation_parameters``, ``status``,
``generated_at``, ``request_id``, ``attempt``.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Mapping, Sequence

REQUIRED_FIELDS = ("id", "emotion", "story")
DEFAULT_STATUS_FILTER = "accepted"


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
class DatasetValidationError(ValueError):
    """A dataset record violates the schema."""


@dataclass
class RecordProblem:
    line_no: int
    record_id: str | None
    problems: list[str]

    def as_dict(self) -> dict:
        return {"line": self.line_no, "id": self.record_id, "problems": self.problems}


def validate_record(record: Mapping, *, line_no: int | None = None,
                    known_emotions: set[str] | None = None,
                    min_story_chars: int = 1,
                    status_filter: str | None | bool = DEFAULT_STATUS_FILTER,
                    require_status: bool = False) -> list[str]:
    """Return a (possibly empty) list of human-readable problems."""
    problems: list[str] = []
    if not isinstance(record, Mapping):
        return [f"line {line_no}: record is not a JSON object"]
    for key in REQUIRED_FIELDS:
        if key not in record:
            problems.append(f"missing field {key!r}")
        elif record[key] is None:
            problems.append(f"field {key!r} is null")
    if problems:
        return problems
    rid, emotion, story = record["id"], record["emotion"], record["story"]
    if not isinstance(rid, str) or not rid.strip():
        problems.append("id must be a non-empty string")
    if not isinstance(emotion, str) or not emotion.strip():
        problems.append("emotion must be a non-empty string")
    elif known_emotions is not None and emotion not in known_emotions:
        problems.append(f"unknown emotion {emotion!r}")
    if not isinstance(story, str):
        problems.append("story must be a string")
    elif len(story.strip()) < int(min_story_chars):
        problems.append(f"story is shorter than {min_story_chars} characters")
    status = record.get("status", None)
    if require_status and status is None:
        problems.append("missing field 'status'")
    if status_filter not in (None, False, "") and status is not None \
            and isinstance(status, str) and status != status_filter:
        problems.append(f"status {status!r} != required {status_filter!r}")
    return problems


def record_is_acceptable(record: Mapping, *, known_emotions: set[str] | None = None,
                         status_filter: str | None | bool = DEFAULT_STATUS_FILTER,
                         require_status: bool = False,
                         min_story_chars: int = 1) -> bool:
    return not validate_record(
        record, known_emotions=known_emotions, status_filter=status_filter,
        require_status=require_status, min_story_chars=min_story_chars,
    )


# ---------------------------------------------------------------------------
# streaming iteration
# ---------------------------------------------------------------------------
@dataclass
class Story:
    index: int          # zero-based row index in the source JSONL
    id: str
    emotion: str
    story: str
    topic: str | None = None
    status: str | None = None
    record: dict = field(default_factory=dict, repr=False)


@dataclass
class StreamStats:
    lines_read: int = 0
    records_valid: int = 0
    records_selected: int = 0
    skipped_status: int = 0
    skipped_invalid: int = 0
    skipped_duplicate: int = 0
    skipped_filtered: int = 0
    problems: list[RecordProblem] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "lines_read": self.lines_read,
            "records_valid": self.records_valid,
            "records_selected": self.records_selected,
            "skipped_status": self.skipped_status,
            "skipped_invalid": self.skipped_invalid,
            "skipped_duplicate": self.skipped_duplicate,
            "skipped_filtered": self.skipped_filtered,
            "n_problems": len(self.problems),
            "problems_sample": [p.as_dict() for p in self.problems[:50]],
        }


def _open_text(path: str):
    return open(path, "r", encoding="utf-8", errors="replace")


def read_record_at(fh, offset: int) -> dict:
    """Read one JSON record at a known byte offset (binary or text file handle)."""
    fh.seek(offset)
    line = fh.readline()
    if isinstance(line, bytes):
        line = line.decode("utf-8", errors="replace")
    return json.loads(line)


def iter_stories(path: str, *, status_filter: str | None = DEFAULT_STATUS_FILTER,
                 emotions: Iterable[str] | None = None,
                 known_emotions: set[str] | None = None,
                 start: int = 0, limit: int | None = None,
                 skip_ids: set[str] | None = None,
                 check_duplicates: bool = True,
                 strict: bool = False,
                 collect_problems: bool = True,
                 min_story_chars: int = 1,
                 require_status: bool = False,
                 stats: StreamStats | None = None,
                 log_every: int = 0) -> Iterator[Story]:
    """Yield validated stories from ``path`` in file order.

    Parameters
    ----------
    status_filter : keep only records with this ``status`` (``None`` keeps all).
    emotions : optional allow-list of emotions.
    start : number of *selected* stories to skip (after filtering).
    limit : maximum number of selected stories.
    skip_ids : ids already processed by an earlier run (resume).
    check_duplicates : detect repeated ids (kept in memory as a set of ids).
    strict : raise :class:`DatasetValidationError` on the first invalid record
        instead of skipping it.
    """
    stats = stats if stats is not None else StreamStats()
    emotion_set = set(emotions) if emotions is not None else None
    skip_ids = set(skip_ids or ())
    seen: set[str] = set()
    selected = 0
    emitted = 0
    with _open_text(path) as f:
        for line_no, line in enumerate(f, start=1):
            stats.lines_read += 1
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                stats.skipped_invalid += 1
                problem = RecordProblem(line_no, None, [f"invalid JSON: {exc}"])
                stats.problems.append(problem)
                if strict:
                    raise DatasetValidationError(f"line {line_no}: invalid JSON: {exc}") from exc
                continue
            problems = validate_record(
                record, line_no=line_no, known_emotions=known_emotions,
                status_filter=status_filter, require_status=require_status,
                min_story_chars=min_story_chars,
            )
            # Status mismatch is a normal filter, not a data error.
            non_status = [p for p in problems if not p.startswith("status ")]
            if non_status:
                stats.skipped_invalid += 1
                if collect_problems:
                    stats.problems.append(RecordProblem(
                        line_no, record.get("id") if isinstance(record, dict) else None,
                        problems))
                if strict:
                    raise DatasetValidationError(
                        f"line {line_no}: " + "; ".join(problems))
                continue
            if problems:
                stats.skipped_status += 1
                continue
            stats.records_valid += 1
            rid = str(record["id"])
            emo = str(record["emotion"])
            if check_duplicates:
                if rid in seen:
                    stats.skipped_duplicate += 1
                    if strict:
                        raise DatasetValidationError(
                            f"line {line_no}: duplicate id {rid!r}")
                    continue
                seen.add(rid)
            if emotion_set is not None and emo not in emotion_set:
                stats.skipped_filtered += 1
                continue
            if rid in skip_ids:
                continue
            if selected < int(start):
                selected += 1
                continue
            if limit is not None and emitted >= int(limit):
                break
            selected += 1
            emitted += 1
            stats.records_selected += 1
            yield Story(
                index=line_no - 1, id=rid, emotion=emo, story=str(record["story"]),
                topic=record.get("topic"), status=record.get("status"), record=record,
            )
            if log_every and emitted % log_every == 0:
                print(f"[dataset] selected {emitted} stories "
                      f"(read {stats.lines_read} lines)", flush=True)


def iter_story_batches(path: str, batch_size: int, **kwargs) -> Iterator[list[Story]]:
    """Yield lists of at most ``batch_size`` stories from :func:`iter_stories`."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    batch: list[Story] = []
    for story in iter_stories(path, **kwargs):
        batch.append(story)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def count_stories(path: str, **kwargs) -> tuple[int, StreamStats]:
    """Count selected stories without keeping them in memory."""
    stats = StreamStats()
    n = 0
    for _ in iter_stories(path, stats=stats, collect_problems=False, **kwargs):
        n += 1
    return n, stats


def required_fields_present(record: Mapping) -> bool:
    return all(k in record and record[k] not in (None, "") for k in REQUIRED_FIELDS)


# ---------------------------------------------------------------------------
# compact on-disk index
# ---------------------------------------------------------------------------
@dataclass
class StoryIndex:
    """Byte-offset index over a JSONL dataset (texts stay on disk)."""

    path: str
    offsets: "object"                 # np.ndarray int64 [N]
    ids: list[str]                    # length N
    emotions: list[str]               # length N
    dataset_size: int
    dataset_mtime_ns: int
    status_filter: str | None
    n_lines: int
    problems: int = 0
    emotion_groups: dict[str, list[int]] = field(default_factory=dict, repr=False)
    options: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not self.emotion_groups:
            groups: dict[str, list[int]] = OrderedDict()
            for i, emo in enumerate(self.emotions):
                groups.setdefault(emo, []).append(i)
            self.emotion_groups = dict(groups)

    # ------------------------------------------------------------------ io
    def __len__(self) -> int:
        return len(self.ids)

    @property
    def emotion_names(self) -> list[str]:
        return sorted(self.emotion_groups)

    def read(self, row: int) -> dict:
        with open(self.path, "rb") as f:
            return read_record_at(f, int(self.offsets[row]))

    def read_many(self, rows: Sequence[int]) -> list[dict]:
        out = []
        with open(self.path, "rb") as f:
            for row in rows:
                out.append(read_record_at(f, int(self.offsets[int(row)])))
        return out

    def rows_for_emotions(self, emotions: Iterable[str] | None = None) -> list[int]:
        if emotions is None:
            return list(range(len(self)))
        rows: list[int] = []
        for emo in emotions:
            rows.extend(self.emotion_groups.get(emo, []))
        rows.sort()
        return rows

    def subset(self, emotions: Iterable[str] | None = None,
               ids: Iterable[str] | None = None) -> "StoryIndex":
        rows = self.rows_for_emotions(emotions)
        if ids is not None:
            keep = set(ids)
            rows = [r for r in rows if self.ids[r] in keep]
        if len(rows) == len(self):
            return self
        import numpy as np

        return StoryIndex(
            path=self.path, offsets=self.offsets[rows],
            ids=[self.ids[r] for r in rows], emotions=[self.emotions[r] for r in rows],
            dataset_size=self.dataset_size, dataset_mtime_ns=self.dataset_mtime_ns,
            status_filter=self.status_filter, n_lines=self.n_lines,
            problems=self.problems, options=dict(self.options),
        )

    # ------------------------------------------------------------- metadata
    def signature(self) -> dict:
        return {
            "options": self.options,
            "dataset": os.path.abspath(self.path),
            "dataset_size": self.dataset_size,
            "dataset_mtime_ns": self.dataset_mtime_ns,
            "status_filter": self.status_filter,
            "n_indexed": len(self),
            "n_lines": self.n_lines,
            "problems": self.problems,
        }

    def save(self, directory: str, name: str = "stories_index") -> dict:
        """Save the index as ``.npz`` + JSON metadata; returns written paths."""
        import numpy as np

        os.makedirs(directory, exist_ok=True)
        npz_path = os.path.join(directory, f"{name}.npz")
        meta_path = os.path.join(directory, f"{name}_meta.json")
        from src.utils.checkpoint import atomic_save_npz, atomic_write_json

        atomic_save_npz(npz_path, {
            "offsets": np.asarray(self.offsets, dtype=np.int64),
            "ids": np.asarray(self.ids, dtype=object),
            "emotions": np.asarray(self.emotions, dtype=object),
        }, compressed=True, backup=False)
        atomic_write_json(meta_path, {
            **self.signature(),
            "schema_version": 1,
            "index_file": os.path.abspath(npz_path),
        })
        return {"index": npz_path, "meta": meta_path}

    @classmethod
    def load(cls, path: str) -> "StoryIndex":
        import numpy as np

        if path.endswith(".npz"):
            npz_path, meta_path = path, path[:-4] + "_meta.json"
        else:
            npz_path, meta_path = path + ".npz", path + "_meta.json"
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        z = np.load(npz_path, allow_pickle=True)
        return cls(
            path=meta["dataset"], offsets=z["offsets"],
            ids=[str(x) for x in z["ids"]],
            emotions=[str(x) for x in z["emotions"]],
            dataset_size=int(meta["dataset_size"]),
            dataset_mtime_ns=int(meta["dataset_mtime_ns"]),
            status_filter=meta.get("status_filter"),
            n_lines=int(meta.get("n_lines", len(z["offsets"]))),
            problems=int(meta.get("problems", 0)),
            options=dict(meta.get("options", {})),
        )

    @classmethod
    def build(cls, path: str, *, status_filter: str | None = DEFAULT_STATUS_FILTER,
              known_emotions: set[str] | None = None,
              min_story_chars: int = 1,
              require_status: bool = False,
              strict: bool = False,
              options: dict | None = None,
              log: bool = True) -> "StoryIndex":
        """Scan the JSONL once, recording byte offsets of accepted records."""
        import numpy as np

        offsets: list[int] = []
        ids: list[str] = []
        emotions: list[str] = []
        seen: set[str] = set()
        problems = 0
        n_lines = 0
        st = os.stat(path)
        with open(path, "rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                n_lines += 1
                if not line.strip():
                    continue
                try:
                    record = json.loads(line.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    problems += 1
                    continue
                if validate_record(
                    record, line_no=n_lines, known_emotions=known_emotions,
                    status_filter=status_filter, require_status=require_status,
                    min_story_chars=min_story_chars,
                ):
                    problems += 1
                    if strict:
                        raise DatasetValidationError(
                            f"line {n_lines}: invalid record "
                            f"{validate_record(record, known_emotions=known_emotions, status_filter=status_filter)}")
                    continue
                rid = str(record["id"])
                if rid in seen:
                    problems += 1
                    continue
                seen.add(rid)
                offsets.append(offset)
                ids.append(rid)
                emotions.append(str(record["emotion"]))
                if log and n_lines % 50000 == 0:
                    print(f"[dataset] indexed {len(ids)} stories "
                          f"({n_lines} lines)", flush=True)
        if log:
            print(f"[dataset] index built: {len(ids)} stories, {problems} problems, "
                  f"{n_lines} lines", flush=True)
        return cls(path=path, offsets=np.asarray(offsets, dtype=np.int64), ids=ids,
                   emotions=emotions, dataset_size=st.st_size,
                   dataset_mtime_ns=st.st_mtime_ns, status_filter=status_filter,
                   n_lines=n_lines, problems=problems, options=dict(options or {}))


def load_or_build_index(path: str, cache_dir: str, *, status_filter: str | None = DEFAULT_STATUS_FILTER,
                        known_emotions: set[str] | None = None,
                        min_story_chars: int = 1,
                        require_status: bool = False,
                        options: dict | None = None,
                        force: bool = False,
                        log: bool = True) -> StoryIndex:
    """Load a cached index when it matches the dataset; rebuild otherwise.

    The cache key covers the dataset path, size and mtime, plus the filtering
    options that affect the index.  A stale or mismatched index is rebuilt
    (the dataset itself is never modified).
    """
    os.makedirs(cache_dir, exist_ok=True)
    name = "stories_index"
    meta_path = os.path.join(cache_dir, f"{name}_meta.json")
    npz_path = os.path.join(cache_dir, f"{name}.npz")
    st = os.stat(path)
    if not force and os.path.exists(meta_path) and os.path.exists(npz_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            same = (
                os.path.abspath(meta.get("dataset", "")) == os.path.abspath(path)
                and int(meta.get("dataset_size", -1)) == st.st_size
                and int(meta.get("dataset_mtime_ns", -1)) == st.st_mtime_ns
                and meta.get("status_filter") == status_filter
                and meta.get("options") == dict(options or {})
            )
            if same:
                idx = StoryIndex.load(npz_path)
                if log:
                    print(f"[dataset] loaded cached index ({len(idx)} stories)", flush=True)
                return idx
        except Exception as exc:  # noqa: BLE001 - any cache problem -> rebuild
            if log:
                print(f"[dataset] index cache unusable ({exc}); rebuilding", flush=True)
    idx = StoryIndex.build(path, status_filter=status_filter,
                           known_emotions=known_emotions,
                           min_story_chars=min_story_chars,
                           require_status=require_status,
                           options=options, log=log)
    idx.save(cache_dir, name)
    return idx


def dataset_sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


__all__ = [
    "DEFAULT_STATUS_FILTER", "REQUIRED_FIELDS", "DatasetValidationError",
    "RecordProblem", "StreamStats", "Story", "StoryIndex",
    "count_stories", "dataset_sha256", "iter_stories",
    "iter_story_batches", "load_or_build_index", "read_record_at",
    "record_is_acceptable", "required_fields_present", "validate_record",
]

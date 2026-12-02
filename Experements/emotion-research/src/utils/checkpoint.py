"""Durable, resumable checkpointing for every long-running stage.

The module provides one small, dependency-free contract that all pipeline
stages use:

* :class:`CheckpointManager` stores a JSON manifest with the experiment id,
  stage type, resolved configuration (and its hash), model revision, compute
  parameters, number of processed objects, the ids of processed objects, the
  last completed batch, the checkpoint path, the status and the update time.
* :func:`atomic_write_json` / :func:`atomic_save_npz` write to a temporary
  file, ``fsync`` it, validate it, rotate the previous good copy to ``.bak``
  and then atomically replace the target.  A crash can therefore never leave a
  truncated primary file.
* :class:`JsonlRecordStore` appends per-item results with an explicit unique
  key and de-duplicates on resume (idempotency).
* :class:`StopFlag` installs SIGINT/SIGTERM handlers so a long loop can finish
  the current batch, persist its state and exit cleanly.

The only hard requirement is the Python standard library; NumPy is imported
lazily inside the array helpers.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import signal
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Iterator, Mapping

SCHEMA_VERSION = 1

#: Values that change between runs but cannot change the numerical result.
#: They are excluded from the compatibility hash unless the caller passes an
#: explicit ``compat_config``.
VOLATILE_CONFIG_KEYS = frozenset({
    "out_dir", "output", "checkpoint", "resume", "fresh", "force", "dry_run",
    "log", "log_level", "verbose", "quiet", "nshards", "shard", "gpu_memory",
    "single_gpu", "max_conditions", "limit", "start", "seed",
})


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# canonical hashing
# ---------------------------------------------------------------------------
def canonical_json(obj: Any) -> str:
    """Deterministic JSON representation used for hashing."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      default=str)


def config_hash(config: Any) -> str:
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def _strip_volatile(cfg: Any) -> Any:
    if isinstance(cfg, Mapping):
        return {k: _strip_volatile(v) for k, v in cfg.items()
                if k not in VOLATILE_CONFIG_KEYS}
    if isinstance(cfg, (list, tuple)):
        return [_strip_volatile(v) for v in cfg]
    return cfg


def compatibility_hash(config: Mapping[str, Any] | None,
                       compat_config: Mapping[str, Any] | None = None) -> str:
    """Hash the part of the configuration that must agree on resume."""
    if compat_config is not None:
        return config_hash(compat_config)
    return config_hash(_strip_volatile(config or {}))


# ---------------------------------------------------------------------------
# atomic file primitives
# ---------------------------------------------------------------------------
def _fsync_dir(path: str) -> None:
    """Best-effort fsync of the directory entry (Linux only)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_bytes(path: str, data: bytes, *, fsync: bool = True) -> None:
    """Write ``data`` to ``path`` atomically (temp + fsync + replace)."""
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".part", dir=directory)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            if fsync:
                os.fsync(f.fileno())
        os.replace(tmp, path)
        if fsync:
            _fsync_dir(directory)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def atomic_write_text(path: str, text: str, *, fsync: bool = True) -> None:
    atomic_write_bytes(path, text.encode("utf-8"), fsync=fsync)


def atomic_write_json(obj_or_path: Any, path_or_obj: Any, *, fsync: bool = True,
                      backup: bool = True, indent: int = 2) -> None:
    """Atomically write JSON; optionally keep the previous copy as ``.bak``.

    Both call orders are accepted for convenience: ``(path, obj)`` and the
    ``save_json``-style ``(obj, path)``.  A mapping/list is recognised as the
    object and a string/path as the destination.
    """
    if isinstance(obj_or_path, (str, os.PathLike)) \
            and isinstance(path_or_obj, (Mapping, list, tuple)):
        path, obj = os.fspath(obj_or_path), path_or_obj
    elif isinstance(obj_or_path, (Mapping, list, tuple)) \
            and isinstance(path_or_obj, (str, os.PathLike)):
        obj, path = obj_or_path, os.fspath(path_or_obj)
    else:  # legacy default: (path, obj)
        path, obj = obj_or_path, path_or_obj
    payload = json.dumps(obj, indent=indent, ensure_ascii=False, default=str)
    # Validate serialisation before touching the target.
    json.loads(payload)
    if backup and os.path.exists(path):
        _rotate_backup(path)
    atomic_write_text(path, payload, fsync=fsync)


def _rotate_backup(path: str) -> None:
    """Copy the current file to ``<path>.bak`` atomically, keeping it intact."""
    bak = path + ".bak"
    directory = os.path.dirname(os.path.abspath(bak)) or "."
    fd, tmp = tempfile.mkstemp(prefix=".tmp_bak_", suffix=".part", dir=directory)
    try:
        with os.fdopen(fd, "wb") as out, open(path, "rb") as src:
            shutil.copyfileobj(src, out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, bak)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def atomic_save_npz(path: str, arrays: Mapping[str, Any], *, compressed: bool = True,
                    backup: bool = True, fsync: bool = True) -> None:
    """Atomically save a NumPy ``.npz`` archive (loadable with ``np.load``)."""
    import numpy as np

    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    if backup and os.path.exists(path):
        _rotate_backup(path)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".npz", dir=directory)
    os.close(fd)
    try:
        if compressed:
            np.savez_compressed(tmp, **arrays)
        else:
            np.savez(tmp, **arrays)
        # verify that the archive is readable before publishing it
        with np.load(tmp, allow_pickle=True) as z:
            for key in arrays:
                if key not in z.files:
                    raise OSError(f"npz validation failed: missing key {key!r}")
        if fsync:
            with open(tmp, "rb") as f:
                os.fsync(f.fileno())
        os.replace(tmp, path)
        if fsync:
            _fsync_dir(directory)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def load_json_with_backup(path: str) -> tuple[Any, str]:
    """Load ``path``; fall back to ``path.bak`` if the primary is corrupt.

    Returns ``(object, path_used)``.  Raises :class:`CheckpointCorrupt` when
    neither copy is readable.
    """
    errors = []
    for candidate in (path, path + ".bak"):
        if not os.path.exists(candidate):
            errors.append(f"{candidate}: missing")
            continue
        try:
            with open(candidate, "r", encoding="utf-8") as f:
                return json.load(f), candidate
        except Exception as exc:  # noqa: BLE001 - report both copies
            errors.append(f"{candidate}: {exc}")
    raise CheckpointCorrupt("cannot read checkpoint: " + "; ".join(errors))


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------
class CheckpointError(RuntimeError):
    """Base class for checkpoint problems."""


class CheckpointCorrupt(CheckpointError):
    """No readable checkpoint (primary and backup are both unusable)."""


class CheckpointConfigMismatch(CheckpointError):
    """The stored configuration is incompatible with the current run."""

    def __init__(self, message: str, stored: Mapping[str, Any], current: Mapping[str, Any]):
        super().__init__(message)
        self.stored = dict(stored)
        self.current = dict(current)


class StopRequested(KeyboardInterrupt):
    """Raised when a second stop signal arrives and the loop cannot finish."""


# ---------------------------------------------------------------------------
# stop signals
# ---------------------------------------------------------------------------
@dataclass
class StopFlag:
    """Cooperative SIGINT/SIGTERM flag.

    The first signal asks the loop to stop after the current safe unit of work.
    A second signal raises :class:`StopRequested` so that a stuck process can
    always be terminated.
    """

    requested: bool = False
    signal_name: str | None = None
    count: int = 0
    _old: dict[int, Any] = field(default_factory=dict, repr=False)

    def handler(self, signum, frame):  # noqa: ARG002
        self.count += 1
        self.requested = True
        self.signal_name = signal.Signals(signum).name
        if self.count >= 2:
            raise StopRequested(f"received {self.signal_name} twice")

    def __enter__(self) -> "StopFlag":
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(ValueError, OSError):
                self._old[sig] = signal.getsignal(sig)
                signal.signal(sig, self.handler)
        return self

    def __exit__(self, *exc) -> bool:
        for sig, old in self._old.items():
            with contextlib.suppress(ValueError, TypeError, OSError):
                signal.signal(sig, old)
        self._old.clear()
        return False

    def check(self, where: str = "") -> bool:
        """Return True when the loop should stop."""
        if self.requested:
            suffix = f" ({where})" if where else ""
            print(f"[stop] {self.signal_name} received{suffix}; finishing safely",
                  flush=True)
        return self.requested


def install_stop_handlers() -> StopFlag:
    """Install handlers and return the flag (caller keeps a reference)."""
    flag = StopFlag()
    flag.__enter__()
    return flag


# ---------------------------------------------------------------------------
# per-item JSONL store
# ---------------------------------------------------------------------------
class JsonlRecordStore:
    """Append-only JSONL store de-duplicated by a stable key.

    Each record must contain a unique key (``key_fn`` returns it).  On open the
    existing file is scanned once; a torn final line from a crash is ignored.
    ``append``/``append_many`` are idempotent: records whose key is already
    present are skipped, and each write is flushed+fsynced when ``fsync`` is on.
    """

    def __init__(self, path: str, key_fn: Callable[[dict], str] | None = None,
                 *, fsync: bool = True, truncate: bool = False):
        self.path = path
        self.key_fn = key_fn or (lambda r: str(r.get("key")))
        self.fsync = fsync
        self.keys: set[str] = set()
        self.n_skipped = 0
        self.n_appended = 0
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        if truncate:
            atomic_write_text(path, "")
        else:
            self._scan()

    def _scan(self) -> None:
        if not os.path.exists(self.path):
            return
        with open(self.path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # torn last line after a crash
                key = self.key_fn(rec)
                if key and key != "None":
                    self.keys.add(key)

    def has(self, key: str) -> bool:
        return str(key) in self.keys

    def append(self, record: dict) -> bool:
        return self.append_many([record]) == 1

    def append_many(self, records: Iterable[dict]) -> int:
        """Append a batch, flushing/fsyncing once at the end (fast path)."""
        lines = []
        for record in records:
            key = str(self.key_fn(record))
            if not key or key == "None":
                raise ValueError("record has no unique key")
            if key in self.keys:
                self.n_skipped += 1
                continue
            lines.append(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self.keys.add(key)
        if not lines:
            return 0
        with open(self.path, "a", encoding="utf-8") as f:
            f.writelines(lines)
            f.flush()
            if self.fsync:
                os.fsync(f.fileno())
        self.n_appended += len(lines)
        return len(lines)

    def count(self) -> int:
        return len(self.keys)


# ---------------------------------------------------------------------------
# checkpoint manager
# ---------------------------------------------------------------------------
class CheckpointManager:
    """Manifest + processed-id log for one stage/run.

    Parameters
    ----------
    experiment_id : stable id, e.g. ``"extraction"``.
    stage : sub-stage name used in paths, e.g. ``"extraction_shard0"``.
    checkpoint_dir : directory that holds ``state.json`` and
        ``processed_ids.jsonl``.
    config : resolved configuration recorded verbatim in the manifest.
    compat_config : optional subset used for compatibility hashing (defaults to
        ``config`` minus volatile keys).
    """

    def __init__(self, experiment_id: str, stage: str, checkpoint_dir: str,
                 config: Mapping[str, Any] | None = None, *,
                 model_version: Mapping[str, Any] | None = None,
                 compute: Mapping[str, Any] | None = None,
                 total_objects: int | None = None,
                 compat_config: Mapping[str, Any] | None = None,
                 enabled: bool = True,
                 save_every_batches: int = 10,
                 keep_backup: bool = True,
                 inline_ids_limit: int = 5000,
                 run_id: str | None = None):
        self.experiment_id = experiment_id
        self.stage = stage
        self.dir = os.path.abspath(checkpoint_dir)
        os.makedirs(self.dir, exist_ok=True)
        self.config = dict(config or {})
        self.compat_config = dict(compat_config) if compat_config is not None else None
        self.model_version = dict(model_version or {})
        self.compute = dict(compute or {})
        self.total_objects = total_objects
        self.enabled = bool(enabled)
        self.save_every_batches = max(1, int(save_every_batches))
        self.keep_backup = bool(keep_backup)
        self.inline_ids_limit = int(inline_ids_limit)
        self.run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

        self.state_path = os.path.join(self.dir, "state.json")
        self.ids_path = os.path.join(self.dir, "processed_ids.jsonl")
        self._ids: set[str] | None = None
        self._tail: list[str] = []
        self._state: dict[str, Any] = self._new_state()
        self._last_saved_batch: int | None = None

    # ------------------------------------------------------------------ state
    def _new_state(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": self.experiment_id,
            "stage": self.stage,
            "run_id": self.run_id,
            "status": "initialized",
            "config": self.config,
            "config_hash": compatibility_hash(self.config, self.compat_config),
            "compat_config": self.compat_config,
            "model": self.model_version,
            "compute": self.compute,
            "total_objects": self.total_objects,
            "processed_count": 0,
            "processed_ids_file": self.ids_path,
            "processed_ids_sha256": None,
            "processed_ids_tail": [],
            "last_batch": None,
            "last_checkpoint_path": self.state_path,
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "message": None,
            "extra": {},
        }

    def compatibility_difference(self, loaded: Mapping[str, Any]) -> dict[str, Any]:
        stored_hash = loaded.get("config_hash")
        current_hash = compatibility_hash(self.config, self.compat_config)
        if stored_hash == current_hash:
            return {}
        stored_cfg = loaded.get("config", {})
        if self.compat_config is not None and loaded.get("compat_config") is not None:
            stored_cfg = loaded.get("compat_config") or {}
            current_cfg = self.compat_config
        else:
            current_cfg = self.config
        # Keep the message compact but actionable: report top-level keys whose
        # values differ.
        diff = {}
        keys = set(stored_cfg) | set(current_cfg)
        for key in sorted(keys):
            if canonical_json(stored_cfg.get(key)) != canonical_json(current_cfg.get(key)):
                diff[key] = {"stored": stored_cfg.get(key), "current": current_cfg.get(key)}
        if not diff:
            diff["config_hash"] = {"stored": stored_hash, "current": current_hash}
        return diff

    def load(self, *, require_config_match: bool = True) -> dict[str, Any] | None:
        """Load the manifest; fall back to ``.bak``; validate compatibility."""
        if not os.path.exists(self.state_path) and not os.path.exists(self.state_path + ".bak"):
            return None
        loaded, used = load_json_with_backup(self.state_path)
        if not isinstance(loaded, dict):
            raise CheckpointCorrupt(f"checkpoint {used} is not a JSON object")
        version = loaded.get("schema_version")
        if version != SCHEMA_VERSION:
            raise CheckpointConfigMismatch(
                f"checkpoint schema {version!r} != {SCHEMA_VERSION}; "
                "start a fresh run (--fresh) or migrate the checkpoint",
                loaded.get("config", {}), self.config)
        if used.endswith(".bak"):
            print(f"[checkpoint] primary state was corrupt; recovered {used}", flush=True)
            # Repair the primary from the backup immediately.
            atomic_write_json(self.state_path, loaded, backup=False)

        diff = self.compatibility_difference(loaded)
        if diff and require_config_match:
            pretty = json.dumps(diff, ensure_ascii=False, indent=2, default=str)
            raise CheckpointConfigMismatch(
                "checkpoint configuration is incompatible with this run; "
                "refusing to continue silently.\n"
                f"checkpoint: {self.state_path}\n"
                f"differences (stored -> current):\n{pretty}\n"
                "Use a matching configuration, or start a separate run with --fresh "
                "(old results are archived, not deleted).",
                loaded.get("config", {}), self.config)
        self._state = loaded
        self._state["processed_ids_file"] = self.ids_path
        self._ids = None
        self._tail = list(loaded.get("processed_ids_tail", []) or [])
        return loaded

    def processed_ids(self) -> set[str]:
        if self._ids is None:
            ids: set[str] = set()
            if os.path.exists(self.ids_path):
                with open(self.ids_path, "rb") as f:
                    payload = f.read()
                # Ignore a torn final line left by a crash mid-append.
                lines = payload.split(b"\n")
                if lines and lines[-1] == b"":
                    lines = lines[:-1]
                else:
                    lines = lines[:-1]  # last chunk has no newline -> incomplete
                for raw in lines:
                    if raw:
                        ids.add(raw.decode("utf-8", errors="replace").strip())
            # Also trust ids in the manifest (small runs store them inline).
            for key in self._state.get("processed_ids", []) or []:
                ids.add(str(key))
            self._ids = ids
        return self._ids

    def is_processed(self, key: str) -> bool:
        return str(key) in self.processed_ids()

    @property
    def processed_count(self) -> int:
        return max(int(self._state.get("processed_count", 0)), len(self.processed_ids()))

    @property
    def last_batch(self) -> int | None:
        value = self._state.get("last_batch")
        return int(value) if value is not None else None

    # -------------------------------------------------------------- mutations
    def set_total(self, total: int | None) -> None:
        self.total_objects = total
        self._state["total_objects"] = total

    def set_status(self, status: str, message: str | None = None) -> None:
        self._state["status"] = status
        if message is not None:
            self._state["message"] = message

    def add_extra(self, **values: Any) -> None:
        self._state.setdefault("extra", {}).update(values)

    def extra(self) -> dict[str, Any]:
        return dict(self._state.get("extra", {}) or {})

    def mark_processed(self, keys: Iterable[str]) -> int:
        """Append newly processed object ids (idempotent)."""
        keys = [str(k) for k in keys if k is not None and str(k) != ""]
        if not keys:
            return 0
        known = self.processed_ids()
        new = []
        for key in keys:
            if key not in known:
                known.add(key)
                new.append(key)
        if not new:
            return 0
        os.makedirs(os.path.dirname(os.path.abspath(self.ids_path)) or ".", exist_ok=True)
        with open(self.ids_path, "a", encoding="utf-8") as f:
            for key in new:
                f.write(key + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._tail.extend(new)
        if len(self._tail) > 100:
            self._tail = self._tail[-100:]
        self._state["processed_count"] = len(known)
        return len(new)

    def _ids_digest(self) -> str | None:
        if not os.path.exists(self.ids_path):
            return None
        h = hashlib.sha256()
        with open(self.ids_path, "rb") as f:
            while True:
                block = f.read(1 << 20)
                if not block:
                    break
                h.update(block)
        return h.hexdigest()

    def save(self, *, batch_index: int | None = None, status: str | None = None,
             extra: Mapping[str, Any] | None = None, message: str | None = None) -> str:
        """Persist the manifest atomically and return its path."""
        if not self.enabled:
            return self.state_path
        if status is not None:
            self._state["status"] = status
        elif self._state.get("status") in (None, "initialized"):
            self._state["status"] = "running"
        if message is not None:
            self._state["message"] = message
        ids = self.processed_ids()
        self._state["processed_count"] = len(ids)
        self._state["total_objects"] = self.total_objects
        self._state["config"] = self.config
        self._state["config_hash"] = compatibility_hash(self.config, self.compat_config)
        self._state["compat_config"] = self.compat_config
        self._state["model"] = self.model_version
        self._state["compute"] = self.compute
        if batch_index is not None:
            self._state["last_batch"] = int(batch_index)
            self._last_saved_batch = int(batch_index)
        self._state["last_checkpoint_path"] = os.path.abspath(self.state_path)
        self._state["processed_ids_file"] = os.path.abspath(self.ids_path)
        self._state["processed_ids_sha256"] = self._ids_digest()
        self._state["processed_ids_tail"] = (self._tail[-20:] if self._tail
                                             else self._state.get("processed_ids_tail", []))
        if len(ids) <= self.inline_ids_limit:
            self._state["processed_ids"] = sorted(ids)
        else:
            self._state.pop("processed_ids", None)
        if extra:
            self._state.setdefault("extra", {}).update(dict(extra))
        self._state["updated_at"] = now_iso()
        atomic_write_json(self.state_path, self._state, backup=self.keep_backup)
        return self.state_path

    def complete(self, *, extra: Mapping[str, Any] | None = None) -> str:
        return self.save(status="completed", extra=extra)

    def fail(self, message: str) -> str:
        return self.save(status="failed", message=str(message)[:4000])

    def interrupt(self, message: str = "interrupted") -> str:
        return self.save(status="interrupted", message=message)

    # ---------------------------------------------------------------- resets
    def reset(self, *, archive: bool = True) -> str | None:
        """Start a fresh run; archive the previous manifest and id log."""
        if not os.path.exists(self.state_path) and not os.path.exists(self.ids_path):
            self._state = self._new_state()
            self._ids = set()
            return None
        if not archive:
            for path in (self.state_path, self.state_path + ".bak", self.ids_path):
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(path)
            self._state = self._new_state()
            self._ids = set()
            return None
        archive_dir = os.path.join(self.dir, "archive", f"run_{self.run_id}")
        os.makedirs(archive_dir, exist_ok=True)
        moved = []
        for path in (self.state_path, self.state_path + ".bak", self.ids_path):
            if os.path.exists(path):
                target = os.path.join(archive_dir, os.path.basename(path))
                os.replace(path, target)
                moved.append(target)
        self._state = self._new_state()
        self._ids = set()
        return archive_dir

    # ------------------------------------------------------------- diagnostics
    def describe(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "stage": self.stage,
            "checkpoint_dir": self.dir,
            "state_path": self.state_path,
            "processed_ids_file": self.ids_path,
            "status": self._state.get("status"),
            "processed_count": self.processed_count,
            "last_batch": self._state.get("last_batch"),
        }


# ---------------------------------------------------------------------------
# small helpers used by stages
# ---------------------------------------------------------------------------
def stage_checkpoint_dir(results_root: str, stage: str) -> str:
    return os.path.join(results_root, "checkpoints", stage)


def read_stage_state(results_root: str, stage: str) -> dict[str, Any] | None:
    path = os.path.join(stage_checkpoint_dir(results_root, stage), "state.json")
    if not os.path.exists(path):
        return None
    try:
        value, _ = load_json_with_backup(path)
        return value if isinstance(value, dict) else None
    except CheckpointCorrupt:
        return None


def stage_completed(results_root: str, stage: str) -> bool:
    state = read_stage_state(results_root, stage)
    return bool(state and state.get("status") == "completed")


@contextlib.contextmanager
def checkpointed_run(manager: CheckpointManager, *, status: str = "running") -> Iterator[CheckpointManager]:
    """Context manager that saves ``running`` on entry and handles failures."""
    manager.save(status=status)
    try:
        yield manager
    except (StopRequested, KeyboardInterrupt):
        manager.interrupt()
        raise
    except BaseException as exc:
        manager.fail(f"{type(exc).__name__}: {exc}")
        raise


class JsonlShardWriter:
    """Tiny append-only writer that records how many objects it has written."""

    def __init__(self, path: str, *, fsync: bool = True):
        self.path = path
        self.fsync = fsync
        self.n_written = 0
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)

    def write_many(self, records: Iterable[dict]) -> int:
        n = 0
        with open(self.path, "a", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                n += 1
            f.flush()
            if self.fsync:
                os.fsync(f.fileno())
        self.n_written += n
        return n


def atomic_torch_save(path: str, obj: Any, *, backup: bool = False) -> None:
    """Atomically save a torch object (used by stages that keep tensors)."""
    import torch

    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    if backup and os.path.exists(path):
        _rotate_backup(path)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".pt", dir=directory)
    os.close(fd)
    try:
        torch.save(obj, tmp)
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(directory)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


__all__ = [
    "CheckpointManager", "CheckpointError", "CheckpointCorrupt",
    "CheckpointConfigMismatch", "JsonlRecordStore", "JsonlShardWriter",
    "StopFlag", "StopRequested", "atomic_save_npz", "atomic_write_json",
    "atomic_write_text", "atomic_write_bytes", "atomic_torch_save",
    "canonical_json", "config_hash", "compatibility_hash", "install_stop_handlers",
    "load_json_with_backup", "stage_checkpoint_dir", "stage_completed",
    "read_stage_state", "checkpointed_run", "now_iso",
]

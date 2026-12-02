"""Streaming, resumable residual-stream extraction.

The extractor walks the prepared JSONL dataset through a compact byte-offset
index (:class:`src.data.stories.StoryIndex`), so neither the 205 200 stories
nor all tokenised sequences are ever held in memory.  Work is organised in
small units that are safe to lose and cheap to checkpoint:

* ``sums`` mode (default, memory-light): stories are grouped by emotion
  (``group_size`` emotions per group).  For every group we keep running
  per-emotion sums and counts; a partial group file is written every
  ``save_every_batches`` batches, and the final group file replaces it
  atomically.  Emotion vectors can then be built from the sums exactly as in
  the original study, without storing a 100+ GiB per-story tensor.
* ``per_story`` mode: every story's pooled vector for each selected layer is
  written to a sharded ``.npz`` (float16).  This is the literal Stage I
  artifact (``h_{i,l}``) and is much larger on disk; it is opt-in.

Every completed unit is recorded in the :class:`CheckpointManager` together
with the ids of the processed stories, so a rerun skips finished work and never
duplicates results.  SIGINT/SIGTERM is handled cooperatively: the current batch
finishes, its results are written, the manifest is marked ``interrupted`` and
the process exits.
"""
from __future__ import annotations

import gc
import os
import time
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from src.data.stories import StoryIndex
from src.extraction.activations import extract_pooled_batch
from src.utils.checkpoint import CheckpointManager, StopFlag, atomic_save_npz


@dataclass
class ExtractionResult:
    mode: str
    n_stories_total: int
    n_stories_processed: int
    n_batches: int
    seconds: float
    stopped: bool = False
    groups_done: int = 0
    output_files: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "n_stories_total": self.n_stories_total,
            "n_stories_processed": self.n_stories_processed,
            "n_batches": self.n_batches,
            "seconds": round(self.seconds, 2),
            "stopped": self.stopped,
            "groups_done": self.groups_done,
            "output_files": self.output_files,
        }


def _parse_starts(starts: Sequence[int]) -> tuple[int, ...]:
    out = tuple(sorted({int(s) for s in starts}, reverse=True))
    if any(s < 0 for s in out):
        raise ValueError("pooling start positions must be >= 0")
    return out


class StreamingExtractor:
    """Extract pooled residual-stream vectors from an indexed dataset."""

    def __init__(self, model, tokenizer, index: StoryIndex, *, n_layers: int,
                 hidden_size: int, out_dir: str, manager: CheckpointManager,
                 batch_size: int = 64, starts: Sequence[int] = (50, 0),
                 layers: Sequence[int] | None = None,
                 emotions: Sequence[str] | None = None,
                 mode: str = "sums", group_size: int = 2,
                 save_every_batches: int = 10,
                 stop: StopFlag | None = None,
                 token_counts: np.ndarray | None = None,
                 per_story_part_size: int = 256,
                 per_story_dtype: str = "float16",
                 max_length: int = 1024,
                 log=print):
        if mode not in ("sums", "per_story"):
            raise ValueError("mode must be 'sums' or 'per_story'")
        self.model = model
        self.tokenizer = tokenizer
        self.index = index
        self.n_layers = int(n_layers)
        self.hidden_size = int(hidden_size)
        self.out_dir = out_dir
        self.manager = manager
        self.batch_size = max(1, int(batch_size))
        self.starts = _parse_starts(starts)
        if not self.starts:
            raise ValueError("at least one pooling start is required")
        self.layers = (list(range(self.n_layers)) if layers is None
                       else sorted({int(l) for l in layers}))
        if not self.layers or min(self.layers) < 0 or max(self.layers) >= self.n_layers:
            raise ValueError(f"invalid layer selection {layers} for {self.n_layers} layers")
        self.emotions = (sorted(emotions) if emotions is not None
                         else index.emotion_names)
        unknown = sorted(set(self.emotions) - set(index.emotion_names))
        if unknown:
            raise KeyError(f"emotions not present in the dataset: {unknown[:10]}")
        self.mode = mode
        self.group_size = max(1, int(group_size))
        self.save_every_batches = max(1, int(save_every_batches))
        self.stop = stop or StopFlag()
        self.token_counts = token_counts
        self.per_story_part_size = max(1, int(per_story_part_size))
        self.per_story_dtype = np.dtype(per_story_dtype)
        self.max_length = int(max_length)
        self.log = log
        self.partial_dir = os.path.join(out_dir, "partial")
        self.per_story_dir = os.path.join(out_dir, "per_story")
        self._n_batches = int(manager.last_batch or 0)
        self._t0 = time.time()
        self._total_tokens = 0

    # ------------------------------------------------------------------ utils
    def _groups(self) -> list[list[str]]:
        names = self.emotions
        return [names[i:i + self.group_size]
                for i in range(0, len(names), self.group_size)]

    def _tokenize(self, text: str, max_length: int) -> list[int]:
        enc = self.tokenizer(text, add_special_tokens=True, truncation=True,
                             max_length=max_length)
        return enc["input_ids"]

    def _done_groups(self) -> set[int]:
        extra = self.manager.extra() if hasattr(self.manager, "extra") else {}
        return {int(x) for x in extra.get("done_groups", [])}

    def _note_token_counts(self, rows: Sequence[int], counts: Sequence[int]) -> None:
        if self.token_counts is None:
            return
        for row, n in zip(rows, counts):
            self.token_counts[int(row)] = int(n)

    # -------------------------------------------------------------- sums mode
    def _partial_path(self, group_id: int) -> str:
        return os.path.join(self.partial_dir, f"group_{group_id:03d}.partial.npz")

    def _final_path(self, group_id: int) -> str:
        return os.path.join(self.partial_dir, f"group_{group_id:03d}.npz")

    def _save_partial(self, group_id: int, subset: list[str], sums: dict, counts: dict,
                      done_ids: set[str], n_batches: int) -> None:
        arrays = {
            "emotion_names": np.asarray(subset),
            "layer_indices": np.asarray(self.layers, dtype=np.int32),
            "n_batches": np.asarray([n_batches], dtype=np.int64),
            "total_tokens": np.asarray([self._total_tokens], dtype=np.int64),
            "done_ids": np.asarray(sorted(done_ids), dtype=object),
        }
        for s in self.starts:
            arrays[f"sum_{s}"] = sums[s]
            arrays[f"counts_{s}"] = counts[s]
        atomic_save_npz(self._partial_path(group_id), arrays, compressed=False,
                        backup=True)

    def _load_partial(self, group_id: int, subset: list[str]):
        path = self._partial_path(group_id)
        candidates = [path, path + ".bak"]
        z = None
        used = None
        for candidate in candidates:
            if not os.path.exists(candidate):
                continue
            try:
                z = np.load(candidate, allow_pickle=True)
                used = candidate
                break
            except Exception as exc:  # noqa: BLE001 - corrupted partial -> try backup
                self.log(f"[extract] cannot read partial {candidate} ({exc})")
        if z is None:
            if os.path.exists(path):
                self.log(f"[extract] no usable partial for group {group_id}; "
                         "restarting the group")
            return None
        if used and used.endswith(".bak"):
            self.log(f"[extract] recovered partial group {group_id} from {used}")
        if "emotion_names" not in z.files:
            return None
        names = [str(x) for x in z["emotion_names"]]
        layers = [int(x) for x in z["layer_indices"]]
        if names != list(subset) or layers != self.layers:
            self.log(f"[extract] partial {path} has incompatible layout; restarting group")
            return None
        g = len(subset)
        n_l = len(self.layers)
        sums = {s: np.asarray(z[f"sum_{s}"], dtype=np.float64)
                for s in self.starts}
        counts = {s: np.asarray(z[f"counts_{s}"], dtype=np.int64)
                  for s in self.starts}
        for s in self.starts:
            if sums[s].shape != (g, n_l, self.hidden_size) or counts[s].shape != (g,):
                self.log(f"[extract] partial {path} has wrong shape; restarting group")
                return None
        return {
            "sums": sums, "counts": counts,
            "done_ids": {str(x) for x in z["done_ids"]},
            "n_batches": int(z["n_batches"][0]),
            "total_tokens": int(z["total_tokens"][0]),
        }

    def _run_sums(self) -> ExtractionResult:
        os.makedirs(self.partial_dir, exist_ok=True)
        groups = self._groups()
        done_groups = self._done_groups()
        n_l = len(self.layers)
        g_stories = len(self.index.rows_for_emotions(self.emotions))
        self.manager.set_total(g_stories)
        processed_start = len(self.manager.processed_ids())
        last_save = time.time()
        stopped = False
        groups_done = len(done_groups)

        for group_id, subset in enumerate(groups):
            final_path = self._final_path(group_id)
            if group_id in done_groups and os.path.exists(final_path):
                continue
            if os.path.exists(final_path) and not os.path.exists(self._partial_path(group_id)):
                # Completed by an older version of the pipeline: trust the file,
                # but record its story ids so the manifest stays consistent.
                try:
                    with np.load(final_path, allow_pickle=True) as z:
                        ids = ([str(x) for x in z["story_ids"]] if "story_ids" in z.files
                               else [self.index.ids[r] for r in
                                     self.index.rows_for_emotions(subset)])
                    self.manager.mark_processed(ids)
                except Exception:  # noqa: BLE001
                    pass
                done_groups.add(group_id)
                self.manager.add_extra(done_groups=sorted(done_groups))
                self.manager.save()
                groups_done += 1
                continue

            rows = self.index.rows_for_emotions(subset)
            partial = self._load_partial(group_id, subset)
            if partial is None:
                sums = {s: np.zeros((len(subset), n_l, self.hidden_size), dtype=np.float64)
                        for s in self.starts}
                counts = {s: np.zeros(len(subset), dtype=np.int64) for s in self.starts}
                done_ids: set[str] = set()
                n_batches = 0
            else:
                sums = partial["sums"]
                counts = partial["counts"]
                done_ids = set(partial["done_ids"])
                n_batches = partial["n_batches"]
                self._total_tokens = partial["total_tokens"]
                self.log(f"[extract] resuming group {group_id} ({subset}) "
                         f"with {len(done_ids)} stories already done")

            todo_rows = [r for r in rows if self.index.ids[r] not in done_ids]
            if todo_rows:
                # Read + tokenise only this group (~1200 stories), then sort by
                # length to minimise padding.  Nothing global is loaded.
                texts = [self.index.read(r)["story"] for r in todo_rows]
                max_length = self._max_length
                seqs = [self._tokenize(t, max_length) for t in texts]
                order = sorted(range(len(todo_rows)), key=lambda j: len(seqs[j]))
                del texts
                for b0 in range(0, len(order), self.batch_size):
                    if self.stop.check("extraction"):
                        stopped = True
                        break
                    chunk = order[b0:b0 + self.batch_size]
                    batch_rows = [todo_rows[j] for j in chunk]
                    batch_seqs = [seqs[j] for j in chunk]
                    res = extract_pooled_batch(
                        self.model, self.tokenizer, batch_seqs, self.n_layers,
                        starts=self.starts, layer_indices=self.layers)
                    self._total_tokens += int(res["n_tokens"].sum())
                    self._note_token_counts(batch_rows, res["n_tokens"])
                    for j, row in enumerate(batch_rows):
                        emo = self.index.emotions[row]
                        gi = subset.index(emo)
                        T = int(res["n_tokens"][j])
                        for s in self.starts:
                            if T <= s:
                                continue
                            sums[s][gi] += res[f"pooled_{s}"][:, j, :]
                            counts[s][gi] += 1
                    self.manager.mark_processed(self.index.ids[r] for r in batch_rows)
                    done_ids.update(self.index.ids[r] for r in batch_rows)
                    n_batches += 1
                    self._n_batches += 1
                    del res
                    if n_batches % self.save_every_batches == 0:
                        self._save_partial(group_id, subset, sums, counts, done_ids, n_batches)
                        self.manager.save(batch_index=self._n_batches,
                                          extra={"done_groups": sorted(done_groups),
                                                 "current_group": group_id})
                        gc.collect()
                    if self._n_batches % 200 == 0:
                        self._maybe_empty_cache()
                del seqs, order
            if stopped:
                self._save_partial(group_id, subset, sums, counts, done_ids, n_batches)
                self.manager.interrupt("SIGINT/SIGTERM during extraction")
                break

            arrays = {
                "emotion_names": np.asarray(subset),
                "layer_indices": np.asarray(self.layers, dtype=np.int32),
                "story_ids": np.asarray([self.index.ids[r] for r in rows], dtype=object),
                "n_batches": np.asarray([n_batches], dtype=np.int64),
                "total_tokens": np.asarray([self._total_tokens], dtype=np.int64),
            }
            for s in self.starts:
                arrays[f"sum_{s}"] = sums[s]
                arrays[f"counts_{s}"] = counts[s]
            # Backward-compatible alias for the primary pooling start.
            arrays["counts"] = counts[self.starts[0]]
            atomic_save_npz(final_path, arrays, compressed=False, backup=True)
            with __import__("contextlib").suppress(FileNotFoundError):
                os.unlink(self._partial_path(group_id))
            done_groups.add(group_id)
            groups_done += 1
            self.manager.add_extra(done_groups=sorted(done_groups))
            self.manager.save(batch_index=self._n_batches,
                              extra={"done_groups": sorted(done_groups)})
            self.log(f"[extract] group {group_id} done ({len(subset)} emotions, "
                     f"{len(rows)} stories, {n_batches} batches, "
                     f"{time.time() - self._t0:.0f}s)")
            del sums, counts, done_ids
            gc.collect()

        status = "interrupted" if stopped else "completed"
        if stopped:
            self.manager.interrupt("SIGINT/SIGTERM during extraction")
        else:
            self.manager.complete(extra={"done_groups": sorted(done_groups),
                                         "mode": "sums"})
        return ExtractionResult(
            mode="sums", n_stories_total=g_stories,
            n_stories_processed=len(self.manager.processed_ids()),
            n_batches=self._n_batches, seconds=time.time() - self._t0,
            stopped=stopped, groups_done=groups_done,
        )

    # --------------------------------------------------------- per-story mode
    def _run_per_story(self) -> ExtractionResult:
        os.makedirs(self.per_story_dir, exist_ok=True)
        rows = self.index.rows_for_emotions(self.emotions)
        self.manager.set_total(len(rows))
        stopped = False
        files: list[str] = []
        part_size = self.per_story_part_size

        for ci in range(0, len(rows), part_size):
            chunk = rows[ci:ci + part_size]
            part = os.path.join(self.per_story_dir, f"part_{ci // part_size:06d}.npz")
            partial_path = part[:-4] + ".partial.npz"
            if os.path.exists(part):
                try:
                    with np.load(part, allow_pickle=True) as z:
                        ids = [str(x) for x in z["story_ids"]]
                    self.manager.mark_processed(ids)
                    files.append(part)
                    self.manager.save(batch_index=self._n_batches)
                    continue
                except Exception as exc:  # noqa: BLE001 - corrupt shard -> recompute
                    self.log(f"[extract] corrupt per-story part {part} ({exc}); "
                             "moving it aside and recomputing")
                    with __import__("contextlib").suppress(OSError):
                        os.replace(part, part + ".corrupt")
            done_ids: set[str] = set()
            collected: list[dict] = []
            if os.path.exists(partial_path):
                try:
                    with np.load(partial_path, allow_pickle=True) as z:
                        done_ids = {str(x) for x in z["story_ids"]}
                        for j in range(len(done_ids)):
                            collected.append({
                                "id": str(z["story_ids"][j]),
                                "emotion": str(z["emotions"][j]),
                                "n_tokens": int(z["n_tokens"][j]),
                                **{f"pooled_{s}": z[f"pooled_{s}"][j] for s in self.starts},
                            })
                    self.log(f"[extract] resuming per-story part {part} "
                             f"({len(done_ids)}/{len(chunk)} stories)")
                except Exception:  # noqa: BLE001
                    done_ids, collected = set(), []
            todo = [r for r in chunk if self.index.ids[r] not in done_ids]
            for b0 in range(0, len(todo), self.batch_size):
                if self.stop.check("extraction"):
                    stopped = True
                    break
                batch_rows = todo[b0:b0 + self.batch_size]
                seqs = [self._tokenize(self.index.read(r)["story"], self._max_length)
                        for r in batch_rows]
                res = extract_pooled_batch(
                    self.model, self.tokenizer, seqs, self.n_layers,
                    starts=self.starts, layer_indices=self.layers)
                self._total_tokens += int(res["n_tokens"].sum())
                self._note_token_counts(batch_rows, res["n_tokens"])
                for j, row in enumerate(batch_rows):
                    collected.append({
                        "id": self.index.ids[row],
                        "emotion": self.index.emotions[row],
                        "n_tokens": int(res["n_tokens"][j]),
                        **{f"pooled_{s}": res[f"pooled_{s}"][:, j, :].astype(
                            self.per_story_dtype) for s in self.starts},
                    })
                ids = [self.index.ids[r] for r in batch_rows]
                done_ids.update(ids)
                self.manager.mark_processed(ids)
                self._n_batches += 1
                del res, seqs
            if stopped:
                self._save_per_story_part(partial_path, collected, chunk, partial=True)
                self.manager.interrupt("SIGINT/SIGTERM during per-story extraction")
                break
            if collected:
                self._save_per_story_part(part, collected, chunk, partial=False)
                files.append(part)
                with __import__("contextlib").suppress(FileNotFoundError):
                    os.unlink(partial_path)
            self.manager.save(batch_index=self._n_batches)
            del collected
            gc.collect()
            self.log(f"[extract] per-story part {os.path.basename(part)} done "
                     f"({len(chunk)} stories, {time.time() - self._t0:.0f}s)")

        if stopped:
            self.manager.interrupt("SIGINT/SIGTERM during per-story extraction")
        else:
            self.manager.complete(extra={"mode": "per_story", "n_parts": len(files)})
        return ExtractionResult(
            mode="per_story", n_stories_total=len(rows),
            n_stories_processed=len(self.manager.processed_ids()),
            n_batches=self._n_batches, seconds=time.time() - self._t0,
            stopped=stopped, output_files=files,
        )

    def _save_per_story_part(self, path: str, collected: list[dict], chunk: Sequence[int],
                             *, partial: bool) -> None:
        if not collected:
            return
        arrays = {
            "story_ids": np.asarray([c["id"] for c in collected], dtype=object),
            "emotions": np.asarray([c["emotion"] for c in collected], dtype=object),
            "n_tokens": np.asarray([c["n_tokens"] for c in collected], dtype=np.int32),
            "layer_indices": np.asarray(self.layers, dtype=np.int32),
            "part_rows": np.asarray(list(chunk), dtype=np.int64),
        }
        for s in self.starts:
            arrays[f"pooled_{s}"] = np.stack([c[f"pooled_{s}"] for c in collected])
        atomic_save_npz(path, arrays, compressed=False, backup=not partial)

    # ------------------------------------------------------------------ misc
    def _maybe_empty_cache(self) -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        gc.collect()

    @property
    def _max_length(self) -> int:
        return self.max_length

    def run(self) -> ExtractionResult:
        if self.mode == "per_story":
            return self._run_per_story()
        return self._run_sums()


__all__ = ["ExtractionResult", "StreamingExtractor"]

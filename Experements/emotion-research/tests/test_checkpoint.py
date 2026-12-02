"""Tests for durable checkpointing, resume and streaming dataset access.

These are CPU-only tests.  The extraction-resume test uses a tiny randomly
initialised Qwen3 model together with a minimal fake tokenizer, so it exercises
the real forward hooks and the real streaming extractor without a GPU.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data.stories import (StoryIndex, iter_stories, load_or_build_index,
                              validate_record)
from src.utils.checkpoint import (CheckpointConfigMismatch, CheckpointManager,
                                  JsonlRecordStore, StopFlag, atomic_save_npz,
                                  atomic_write_json, load_json_with_backup)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


@pytest.fixture()
def stories_file(tmp_path):
    records = []
    emotions = ["calm", "afraid"]
    for e_i, emotion in enumerate(emotions):
        for i in range(4):
            records.append({
                "id": f"{emotion}_{i:03d}",
                "emotion": emotion,
                "topic": f"topic {i}",
                "story": " ".join(["слово"] * (60 + i)),
                "status": "accepted",
            })
    records.append({"id": "rejected_1", "emotion": "calm", "story": "x " * 60,
                    "status": "rejected"})
    records.append({"id": "broken_1", "emotion": "calm"})
    path = tmp_path / "stories.jsonl"
    write_jsonl(path, records)
    return str(path)


# ---------------------------------------------------------------------------
# atomic checkpoint primitives
# ---------------------------------------------------------------------------
def test_atomic_json_and_backup_recovery(tmp_path):
    path = str(tmp_path / "state.json")
    atomic_write_json(path, {"value": 1})
    atomic_write_json(path, {"value": 2})       # previous copy -> .bak
    assert json.load(open(path))["value"] == 2
    assert os.path.exists(path + ".bak")
    # Corrupt the primary; the loader must recover the previous good copy.
    with open(path, "w", encoding="utf-8") as f:
        f.write("{not valid json")
    value, used = load_json_with_backup(path)
    assert value["value"] == 1
    assert used.endswith(".bak")


def test_atomic_npz_is_readable(tmp_path):
    path = str(tmp_path / "x.npz")
    atomic_save_npz(path, {"a": np.arange(5), "b": np.ones((2, 3))})
    with np.load(path) as z:
        assert z["a"].tolist() == list(range(5))
        assert z["b"].shape == (2, 3)


# ---------------------------------------------------------------------------
# manifest, ids, mismatch
# ---------------------------------------------------------------------------
def test_checkpoint_roundtrip_and_idempotent_ids(tmp_path):
    ckpt_dir = str(tmp_path / "ckpt")
    mgr = CheckpointManager("exp", "stage", ckpt_dir, config={"x": 1},
                            total_objects=10)
    assert mgr.mark_processed(["a", "b"]) == 2
    assert mgr.mark_processed(["b", "c"]) == 1
    mgr.save(batch_index=3)
    state = mgr.load()
    assert state["processed_count"] == 3
    assert state["last_batch"] == 3
    assert set(mgr.processed_ids()) == {"a", "b", "c"}

    mgr2 = CheckpointManager("exp", "stage", ckpt_dir, config={"x": 1},
                             total_objects=10)
    loaded = mgr2.load()
    assert loaded["status"] == "running"
    assert mgr2.processed_count == 3
    assert mgr2.is_processed("c")
    # Re-marking the same ids must not duplicate the log.
    assert mgr2.mark_processed(["a", "b", "c"]) == 0
    with open(mgr2.ids_path, encoding="utf-8") as f:
        assert len([l for l in f if l.strip()]) == 3


def test_checkpoint_config_mismatch_raises(tmp_path):
    ckpt_dir = str(tmp_path / "ckpt")
    mgr = CheckpointManager("exp", "stage", ckpt_dir, config={"x": 1, "y": 2})
    mgr.mark_processed(["a"])
    mgr.save()
    mgr2 = CheckpointManager("exp", "stage", ckpt_dir, config={"x": 1, "y": 3})
    with pytest.raises(CheckpointConfigMismatch) as exc:
        mgr2.load()
    assert "incompatible" in str(exc.value)
    # Explicitly allowing the mismatch works (used only for diagnostics).
    assert mgr2.load(require_config_match=False)["processed_count"] == 1


def test_fresh_archives_previous_state(tmp_path):
    ckpt_dir = str(tmp_path / "ckpt")
    mgr = CheckpointManager("exp", "stage", ckpt_dir, config={})
    mgr.mark_processed(["a"])
    mgr.save()
    archive = mgr.reset(archive=True)
    assert archive and os.path.isdir(archive)
    assert not os.path.exists(mgr.state_path)
    assert mgr.processed_ids() == set()


def test_jsonl_record_store_dedup(tmp_path):
    path = str(tmp_path / "records.jsonl")
    store = JsonlRecordStore(path, key_fn=lambda r: r["key"])
    assert store.append_many([{"key": "a", "v": 1}, {"key": "b", "v": 2}]) == 2
    store2 = JsonlRecordStore(path, key_fn=lambda r: r["key"])
    assert store2.has("a") and store2.has("b")
    assert store2.append({"key": "a", "v": 99}) is False
    assert store2.append({"key": "c", "v": 3}) is True
    with open(path, encoding="utf-8") as f:
        assert len([l for l in f if l.strip()]) == 3


# ---------------------------------------------------------------------------
# streaming dataset access
# ---------------------------------------------------------------------------
def test_streaming_validation_and_index(stories_file, tmp_path):
    stats = {}
    got = list(iter_stories(stories_file))
    # 8 accepted + rejected/broken skipped
    assert len(got) == 8
    assert {s.emotion for s in got} == {"calm", "afraid"}

    # status_filter=None keeps the rejected record too; the broken one is dropped
    all_records = list(iter_stories(stories_file, status_filter=None))
    assert len(all_records) == 9

    idx = load_or_build_index(stories_file, str(tmp_path / "idx"))
    assert len(idx) == 8
    assert idx.emotion_names == ["afraid", "calm"]
    rows = idx.rows_for_emotions(["afraid"])
    assert len(rows) == 4
    rec = idx.read(rows[0])
    assert rec["emotion"] == "afraid"
    assert validate_record(rec) == []


def test_duplicate_ids_are_reported(stories_file, tmp_path):
    path = tmp_path / "dupes.jsonl"
    rec = {"id": "same", "emotion": "calm", "story": "a " * 60}
    write_jsonl(path, [rec, dict(rec)])
    got = list(iter_stories(str(path), check_duplicates=True))
    assert len(got) == 1


# ---------------------------------------------------------------------------
# real extraction resume (tiny model + fake tokenizer)
# ---------------------------------------------------------------------------
class FakeTokenizer:
    """Whitespace tokenizer with a tiny vocabulary and padding support."""

    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=True, truncation=True, max_length=1024):
        n = len(str(text).split())
        ids = [1 + (i % 120) for i in range(n)]
        if truncation and len(ids) > max_length:
            ids = ids[:max_length]
        return {"input_ids": ids}

    def pad(self, batch, padding=True, return_tensors="pt"):
        import torch

        seqs = batch["input_ids"]
        width = max(len(s) for s in seqs)
        ids = torch.zeros((len(seqs), width), dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, seq in enumerate(seqs):
            ids[i, :len(seq)] = torch.tensor(seq)
            mask[i, :len(seq)] = 1
        return {"input_ids": ids, "attention_mask": mask}


@pytest.fixture(scope="module")
def tiny_model():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8,
                      max_position_embeddings=256)
    model = Qwen3ForCausalLM(cfg)
    model.eval()
    return model


def test_streaming_extraction_resume_real(tmp_path, tiny_model, stories_file, monkeypatch):
    import src.extraction.streaming as streaming

    index = StoryIndex.build(stories_file)
    out = str(tmp_path / "out")
    ckpt_dir = str(tmp_path / "ckpt")
    mgr = CheckpointManager("extraction", "extraction", ckpt_dir,
                            config={"starts": [10, 0], "layers": [0, 2]},
                            total_objects=len(index))
    flag = StopFlag()
    extractor = streaming.StreamingExtractor(
        tiny_model, FakeTokenizer(), index, n_layers=3, hidden_size=32,
        out_dir=out, manager=mgr, batch_size=2, starts=(10, 0),
        layers=[0, 2], mode="sums", group_size=1, save_every_batches=1,
        stop=flag, max_length=256,
    )
    # Interrupt after the first forward pass, exactly like a SIGINT arriving
    # during a batch: the batch finishes and its partial state is saved.
    original = streaming.extract_pooled_batch
    calls = {"n": 0}

    def stopping(*args, **kwargs):
        result = original(*args, **kwargs)
        calls["n"] += 1
        if calls["n"] == 1:
            flag.requested = True
            flag.signal_name = "SIGINT"
        return result

    monkeypatch.setattr(streaming, "extract_pooled_batch", stopping)
    first = extractor.run()
    assert first.stopped
    assert calls["n"] == 1
    assert len(mgr.processed_ids()) == 2  # one batch of two stories
    assert mgr.load()["status"] == "interrupted"

    # Resume with the same manifest: the first batch must be skipped and the
    # final sums must count every story exactly once.
    monkeypatch.setattr(streaming, "extract_pooled_batch", original)
    mgr2 = CheckpointManager("extraction", "extraction", ckpt_dir,
                             config={"starts": [10, 0], "layers": [0, 2]},
                             total_objects=len(index))
    mgr2.load()
    assert mgr2.processed_count == 2
    extractor2 = streaming.StreamingExtractor(
        tiny_model, FakeTokenizer(), index, n_layers=3, hidden_size=32,
        out_dir=out, manager=mgr2, batch_size=2, starts=(10, 0),
        layers=[0, 2], mode="sums", group_size=1, save_every_batches=1,
        stop=StopFlag(), max_length=256,
    )
    second = extractor2.run()
    assert not second.stopped
    assert second.n_stories_processed == len(index)
    assert len(mgr2.processed_ids()) == len(index)
    # Every story must be in exactly one group file, with matching counts.
    files = sorted(f for f in os.listdir(os.path.join(out, "partial"))
                   if f.endswith(".npz") and ".partial." not in f)
    assert len(files) == 2
    names = []
    total = 0
    for f in files:
        z = np.load(os.path.join(out, "partial", f), allow_pickle=True)
        names.extend(str(x) for x in z["emotion_names"])
        total += int(np.asarray(z["counts_10"]).sum())
        assert z["sum_10"].shape[1] == 2  # selected layers only
    assert sorted(names) == ["afraid", "calm"]
    assert total == len(index)


def test_streaming_extraction_per_story_mode(tmp_path, tiny_model, stories_file):
    import src.extraction.streaming as streaming

    index = StoryIndex.build(stories_file)
    out = str(tmp_path / "per_story")
    mgr = CheckpointManager("extraction", "extraction_ps", str(tmp_path / "ckpt_ps"),
                            config={"mode": "per_story", "layers": [0, 2]},
                            total_objects=len(index))
    extractor = streaming.StreamingExtractor(
        tiny_model, FakeTokenizer(), index, n_layers=3, hidden_size=32,
        out_dir=out, manager=mgr, batch_size=2, starts=(10, 0),
        layers=[0, 2], mode="per_story", per_story_part_size=3,
        save_every_batches=1, stop=StopFlag(), max_length=256,
    )
    result = extractor.run()
    assert not result.stopped
    assert result.n_stories_processed == len(index)
    parts = sorted(os.listdir(os.path.join(out, "per_story")))
    assert parts and all(p.endswith(".npz") for p in parts)
    ids = []
    for name in parts:
        with np.load(os.path.join(out, "per_story", name), allow_pickle=True) as z:
            ids.extend(str(x) for x in z["story_ids"])
            assert z["pooled_10"].shape[1:] == (2, 32)  # selected layers x hidden
            assert z["layer_indices"].tolist() == [0, 2]
    assert sorted(ids) == sorted(index.ids)
    assert mgr.load()["status"] == "completed"


# ---------------------------------------------------------------------------
# CLI smoke tests
# ---------------------------------------------------------------------------
def test_main_lists_experiments():
    proc = subprocess.run([sys.executable, os.path.join(ROOT, "main.py"), "--list"],
                          capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert proc.returncode == 0
    for name in ("extraction", "vectors", "debiasing", "validation", "geometry",
                 "logit_lens", "steering", "preferences", "blackmail",
                 "reward_hacking", "sycophancy"):
        assert name in proc.stdout


def test_main_dry_run_reports_plan(tmp_path, stories_file):
    if not os.path.isdir("/app/model"):
        pytest.skip("model snapshot is not available outside the GPU container")
    out = str(tmp_path / "extraction")
    proc = subprocess.run(
        [sys.executable, os.path.join(ROOT, "main.py"), "--experiment", "extraction",
         "--dry-run", "--dataset", stories_file, "--out-dir", out,
         "--layers", "0,1", "--emotions", "calm", "--batch-size", "2"],
        capture_output=True, text=True, cwd=ROOT, timeout=180)
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout[proc.stdout.index("{"):])
    assert plan["experiment"] == "extraction"
    assert "--dataset" in plan["command"]
    assert "--layers" in plan["command"]


def test_main_vectors_stage_resume_and_fresh(tmp_path):
    """End-to-end CLI test: run a stage, resume it (no-op), then --fresh."""
    res = tmp_path / "res"
    act = res / "01_activations"
    (act / "partial").mkdir(parents=True)
    rng = np.random.default_rng(0)
    names = ["afraid", "calm"]
    sums = rng.normal(size=(2, 2, 8))
    np.savez(act / "partial" / "group_000.npz",
             emotion_names=np.asarray(names, dtype=object),
             counts=np.asarray([10, 10], dtype=np.int32),
             counts_50=np.asarray([10, 10], dtype=np.int32),
             counts_0=np.asarray([10, 10], dtype=np.int32),
             sum_50=sums, sum_0=sums,
             layer_indices=np.asarray([0, 1], dtype=np.int32))
    (act / "emotion_names.json").write_text(json.dumps(names), encoding="utf-8")
    out = tmp_path / "vectors"
    cmd = [sys.executable, os.path.join(ROOT, "main.py"), "--experiment", "vectors",
           "--results-root", str(res), "--out-dir", str(out),
           "--emotions", "afraid,calm"]
    first = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=300)
    assert first.returncode == 0, first.stderr + first.stdout
    assert (out / "emotion_vectors.npz").exists()
    state_path = res / "checkpoints" / "vectors" / "state.json"
    state = json.load(open(state_path, encoding="utf-8"))
    assert state["status"] == "completed"
    assert state["config_hash"]
    ids_before = (res / "checkpoints" / "vectors" / "processed_ids.jsonl")
    assert ids_before.exists()

    second = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=300)
    assert second.returncode == 0
    assert "[skip]" in second.stdout
    state2 = json.load(open(state_path, encoding="utf-8"))
    assert state2["status"] == "completed"

    fresh = subprocess.run(cmd + ["--fresh"], capture_output=True, text=True,
                           cwd=ROOT, timeout=300)
    assert fresh.returncode == 0, fresh.stderr + fresh.stdout
    assert (out / "emotion_vectors.npz").exists()
    assert (res / "checkpoints" / "vectors" / "archive").is_dir()


def test_debiasing_resumes_from_per_layer_checkpoints(tmp_path):
    """Simulate an interruption after all layers were computed but before merge."""
    res = tmp_path / "res"
    (res / "02_vectors").mkdir(parents=True)
    (res / "04_corpora_activations").mkdir(parents=True)
    rng = np.random.default_rng(1)
    E, L, D = 4, 3, 6
    vectors = rng.normal(size=(E, L, D)).astype(np.float32)
    np.savez(res / "02_vectors" / "emotion_vectors.npz",
             vectors=vectors,
             emotion_means=vectors + 1,
             global_mean=vectors.mean(axis=0),
             counts=np.full(E, 10, dtype=np.int32),
             emotion_names=np.asarray([f"e{i}" for i in range(E)], dtype=object),
             layer_indices=np.arange(L, dtype=np.int32))
    neutral = rng.normal(size=(20, L, D)).astype(np.float16)
    np.savez(res / "04_corpora_activations" / "neutral.npz",
             pooled_0=neutral, pooled_50=neutral,
             n_tokens=np.full(20, 100, dtype=np.int32),
             ids=np.asarray([f"n{i}" for i in range(20)], dtype=object),
             emotions=np.asarray([""] * 20, dtype=object))
    out = tmp_path / "debias"
    cmd = [sys.executable, os.path.join(ROOT, "main.py"), "--experiment", "debiasing",
           "--results-root", str(res), "--out-dir", str(out),
           "--layers", "0,1,2"]
    first = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=300)
    assert first.returncode == 0, first.stderr + first.stdout
    assert (out / "vectors_debiased.npz").exists()
    # Simulate a crash after the per-layer files were written but before the
    # merged artifact: mark the manifest interrupted and drop the merged file.
    state_path = res / "checkpoints" / "debiasing" / "state.json"
    state = json.load(open(state_path, encoding="utf-8"))
    state["status"] = "interrupted"
    state.setdefault("extra", {})["done_layers"] = [0, 1, 2]
    atomic_write_json(state_path, state, backup=False)
    os.unlink(out / "vectors_debiased.npz")

    second = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=300)
    assert second.returncode == 0, second.stderr + second.stdout
    assert (out / "vectors_debiased.npz").exists()
    # No layer was recomputed (the per-layer progress line is only printed then).
    assert "layer 0: k=" not in second.stdout
    final_state = json.load(open(state_path, encoding="utf-8"))
    assert final_state["status"] == "completed"



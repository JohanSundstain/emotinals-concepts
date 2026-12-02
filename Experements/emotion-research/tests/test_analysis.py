"""Tests for the stage-5/6 analysis code (CPU only, synthetic data, fast).

Run inside the container::

    docker exec emotion-work python3 -m pytest tests/test_analysis.py -q

The end-to-end tests invoke ``scripts/05_geometry.py`` and
``scripts/06_logit_lens.py`` in ``--synthetic`` mode with a tiny synthetic
tensor so the whole artifact-writing path is exercised without the GPU, the
model, or the real extraction artifacts.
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

from src.analysis import clustering, logit_lens, pca, plots, similarity  # noqa: E402

PY = sys.executable or "python3"


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def synth() -> dict:
    """Small synthetic [E, L, D] tensor with layer-dependent family structure."""
    return similarity.make_synthetic_vectors(
        n_emotions=24, n_layers=6, dim=64, n_families=4, seed=0)


@pytest.fixture(scope="module")
def synth_arts(tmp_path_factory) -> dict:
    out = tmp_path_factory.mktemp("vectors")
    paths = similarity.save_synthetic_artifacts(
        str(out), n_emotions=24, n_layers=6, dim=64, n_families=4, seed=0)
    return similarity.load_vector_artifacts(paths["vectors"], paths["debiased"])


@pytest.fixture(scope="module")
def projector_small() -> logit_lens.LmHeadProjector:
    rng = np.random.default_rng(0)
    weight = rng.normal(0, 0.1, size=(64, 32)).astype(np.float32)
    labels = [f" word_{i}" for i in range(64)]
    utils = logit_lens.synthetic_token_utils(labels)
    return logit_lens.LmHeadProjector(weight, token_utils=utils,
                                      norm_weight=np.ones(32, np.float32))


# --------------------------------------------------------------------------- #
# Artifact loading / synthetic data
# --------------------------------------------------------------------------- #

def test_synthetic_shapes(synth):
    assert synth["vectors"].shape == (24, 6, 64)
    assert synth["vectors_raw"].shape == (24, 6, 64)
    assert synth["counts"].shape == (24,)
    assert len(synth["names"]) == 24
    assert len(set(synth["names"])) == 24
    # raw keeps the low-rank bias component that debiased removes
    assert not np.allclose(synth["vectors_raw"], synth["vectors_debiased"], atol=1e-6)


def test_load_vector_artifacts(synth_arts):
    a = synth_arts
    assert a["n_emotions"] == 24 and a["n_layers"] == 6 and a["dim"] == 64
    assert set(a["source_names"]) == {"raw", "debiased"}
    for name in a["source_names"]:
        assert a["sources"][name].shape == (24, 6, 64)
        assert a["sources"][name].dtype == np.float32
    assert len(a["names"]) == 24 and all(isinstance(n, str) for n in a["names"])
    assert a["meta"]["no_debias_artifact"] is False


def test_load_vector_artifacts_missing(tmp_path):
    with pytest.raises(FileNotFoundError) as exc:
        similarity.load_vector_artifacts(str(tmp_path / "nope.npz"),
                                         str(tmp_path / "nope2.npz"))
    assert "synthetic" in str(exc.value).lower()


# --------------------------------------------------------------------------- #
# Cosine similarity
# --------------------------------------------------------------------------- #

def test_cosine_matrix_properties(synth):
    vectors = synth["vectors"]
    sim = similarity.cosine_similarity_matrix(vectors[:, 3, :])
    assert sim.shape == (24, 24)
    assert np.allclose(np.diag(sim), 1.0)
    assert np.allclose(sim, sim.T, atol=1e-6)
    assert np.nanmin(sim) >= -1.0 - 1e-6 and np.nanmax(sim) <= 1.0 + 1e-6


def test_cosine_stack_and_neighbors(synth):
    names = synth["names"]
    stack = similarity.cosine_similarity_stack(synth["vectors"])
    assert stack.shape == (6, 24, 24)
    nn = similarity.top_k_neighbors(stack[4], names, k=3)
    assert len(nn) == 24
    for item in nn:
        assert len(item["neighbors"]) == 3
        assert [nb["rank"] for nb in item["neighbors"]] == [1, 2, 3]
        assert all(nb["neighbor"] != item["emotion"] for nb in item["neighbors"])
        cos = [nb["cosine"] for nb in item["neighbors"]]
        assert cos == sorted(cos, reverse=True)


def test_l2_normalize_zero_vector():
    x = np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32)
    out = similarity.l2_normalize(x)
    assert np.allclose(out[0], 0.0)
    assert np.allclose(out[1], [0.6, 0.8])


def test_layer_statistics(synth):
    rows = similarity.layer_statistics(synth["vectors"])
    assert len(rows) == 6
    for r in rows:
        assert np.isfinite(r["mean_pairwise_cosine"])
        assert np.isfinite(r["mean_norm"])
        assert r["participation_ratio"] >= 1.0 - 1e-6
        assert np.isfinite(r["effective_rank_entropy"])


def test_participation_ratio():
    assert similarity.participation_ratio(np.array([1.0, 0.0, 0.0])) == pytest.approx(1.0)
    assert similarity.participation_ratio(np.array([1.0, 1.0, 0.0])) == pytest.approx(2.0)


# --------------------------------------------------------------------------- #
# Families / synonyms
# --------------------------------------------------------------------------- #

def test_infer_families_synthetic(synth):
    fams = similarity.infer_families(synth["names"])
    assert len(fams) == 4
    assert sum(len(v) for v in fams.values()) == 24


def test_family_analysis(synth):
    names = synth["names"]
    families = similarity.infer_families(names)
    sim = similarity.cosine_similarity_stack(synth["vectors"])
    analysis = similarity.family_analysis_by_layer(sim, names, families)
    assert len(analysis) == 6
    last = analysis[-1]
    assert np.isfinite(last["within_mean"]) and np.isfinite(last["between_mean"])
    # Synthetic data is built so that families are more similar at the last layer.
    assert last["within_mean"] > last["between_mean"]
    assert 0.0 <= last["neighbor_family_purity"] <= 1.0
    rows = similarity.family_stats_rows(analysis)
    assert rows[0][0] == "layer" and len(rows) == 7
    assert "families" in last


def test_real_emotion_families():
    names = ["afraid", "scared", "frightened", "happy", "sad", "at ease", "calm",
             "guilty", "ashamed", "proud"]
    fams = similarity.infer_families(names)
    assert "fear" in fams and "afraid" in fams["fear"] and "frightened" in fams["fear"]


# --------------------------------------------------------------------------- #
# PCA
# --------------------------------------------------------------------------- #

def test_pca_fit(synth):
    x = synth["vectors"][:, 2, :]
    out = pca.pca_fit(x, n_components=5)
    assert out["components"].shape == (5, 64)
    assert out["scores"].shape == (24, 5)
    ratio = out["explained_variance_ratio"]
    assert np.all(ratio >= -1e-7)
    assert ratio.sum() <= 1.0 + 1e-6
    assert np.all(np.diff(out["cumulative"]) >= -1e-9)
    # orthonormal principal axes
    gram = out["components"] @ out["components"].T
    assert np.allclose(gram, np.eye(5), atol=1e-4)


def test_pca_per_layer_and_projection(synth):
    by_layer = pca.pca_per_layer(synth["vectors"], n_components=4)
    assert sorted(by_layer) == list(range(6))
    summary = pca.pca_variance_summary(by_layer, n_report=4)
    assert len(summary) == 6
    layer = pca.most_structured_layer(summary)
    assert 0 <= layer < 6
    coords = pca.project(synth["vectors"][:, layer, :], by_layer[layer], n_components=3)
    assert coords.shape == (24, 3)
    rows = pca.pca_variance_rows(summary, n_report=4)
    assert rows[0] == ["layer", "component", "explained_variance_ratio", "cumulative"]


# --------------------------------------------------------------------------- #
# Clustering
# --------------------------------------------------------------------------- #

def test_parse_k_range():
    assert clustering.parse_k_range("2-5") == [2, 3, 4, 5]
    assert clustering.parse_k_range("2,5") == [2, 5]
    assert clustering.parse_k_range([3, 4]) == [3, 4]


def test_kmeans_and_scan(synth):
    x = synth["vectors"][:, 4, :]
    z, model, explained = clustering.reduce_for_clustering(x, n_components=8)
    assert z.shape == (24, 8)
    fit = clustering.kmeans_fit(z, 4, seed=0)
    assert len(set(fit["labels"].tolist())) == 4
    sil = clustering.safe_silhouette(z, fit["labels"])
    assert -1.0 <= sil <= 1.0
    scan = clustering.k_scan(z, [2, 3, 4], seed=0)
    assert len(scan) == 3
    assert clustering.best_k(scan) in (2, 3, 4)
    assert clustering.elbow_k(scan) in (2, 3, 4)
    report = clustering.cluster_report(z, fit["labels"], synth["names"], k=4)
    all_names = [n for members in report["clusters"].values() for n in members]
    assert sorted(all_names) == sorted(synth["names"])
    assert set(report["cluster_sizes"].keys()) == set(report["clusters"].keys())


def test_embedding_2d(synth):
    x = synth["vectors"][:, 3, :]
    coords, method, info = clustering.embedding_2d(x, method="pca", seed=0)
    assert coords.shape == (24, 2) and method == "pca"
    coords_auto, method_auto, _ = clustering.embedding_2d(x, method="auto", seed=0)
    assert coords_auto.shape == (24, 2)
    assert method_auto in ("tsne", "umap", "pca")


def test_silhouette_per_layer(synth):
    x = synth["vectors"]
    z, _, _ = clustering.reduce_for_clustering(x[:, 5, :], n_components=8)
    labels = clustering.kmeans_fit(z, 4, seed=0)["labels"]
    rows = clustering.silhouette_per_layer(x, labels, n_components=8)
    assert len(rows) == 6
    fresh = clustering.clustering_per_layer(x, k=4, n_components=8, seed=0,
                                            reference_labels=labels)
    assert len(fresh) == 6 and "ari_vs_main_layer" in fresh[0]


# --------------------------------------------------------------------------- #
# Logit lens: dequantisation / norm / projector
# --------------------------------------------------------------------------- #

def test_dequantize_fp8_blockwise():
    weight = np.array([[1.0, 2.0, 3.0, 4.0],
                       [5.0, 6.0, 7.0, 8.0],
                       [9.0, 10.0, 11.0, 12.0],
                       [13.0, 14.0, 15.0, 16.0]], dtype=np.float32)
    scale_inv = np.array([[0.5, 0.25], [2.0, 1.0]], dtype=np.float32)
    out = logit_lens.dequantize_fp8_blockwise(weight, scale_inv, block_size=(2, 2))
    expected = np.array([[0.5, 1.0, 0.75, 1.0],
                         [2.5, 3.0, 1.75, 2.0],
                         [18.0, 20.0, 11.0, 12.0],
                         [26.0, 28.0, 15.0, 16.0]], dtype=np.float32)
    assert np.allclose(out, expected)


def test_rmsnorm():
    x = np.array([[3.0, 4.0]], dtype=np.float32)  # mean square = 12.5
    out = logit_lens.rmsnorm(x)
    assert np.allclose(out, x / np.sqrt(12.5 + 1e-6), rtol=1e-4)
    gamma = np.array([1.0, 2.0], dtype=np.float32)
    out_g = logit_lens.rmsnorm(x, gamma)
    assert np.allclose(out_g, out * gamma, rtol=1e-4)


def test_projector_shapes(projector_small):
    x = np.random.default_rng(0).normal(size=(5, 32)).astype(np.float32)
    logits = projector_small.project(x)
    assert logits.shape == (5, 64)
    z = projector_small.zscore_rows(logits)
    assert np.allclose(z.mean(axis=1), 0.0, atol=1e-5)
    assert np.allclose(z.std(axis=1), 1.0, atol=1e-5)
    # final-norm variant changes the vector direction and therefore the logits
    logits_norm = projector_small.project(x, apply_final_norm=True)
    assert logits_norm.shape == (5, 64)
    dirs = projector_small.token_directions([0, 1, 2])
    assert dirs.shape == (3, 32)
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0, atol=1e-5)
    cos = projector_small.cosine_to_directions(x, dirs)
    assert cos.shape == (5, 3)
    assert np.all(cos <= 1.0 + 1e-5)


def test_top_tokens(projector_small):
    row = np.linspace(-1.0, 1.0, projector_small.vocab_size).astype(np.float32)
    top = projector_small.top_tokens(row, k=5)
    ids_up = [i for i, _ in top["top_up"]]
    vals_up = [v for _, v in top["top_up"]]
    assert len(ids_up) == 5 and vals_up == sorted(vals_up, reverse=True)
    assert ids_up[0] == projector_small.vocab_size - 1
    ids_down = [i for i, _ in top["top_down"]]
    assert ids_down[0] == 0
    labels = projector_small.decode(ids_up)
    assert len(labels) == 5 and all(isinstance(s, str) for s in labels)


def test_projector_excludes_padding_rows():
    """Rows beyond the tokenizer's valid ids are never reported as top tokens."""
    weight = np.arange(40, dtype=np.float32).reshape(10, 4)  # rows 0..9
    labels = [f"t{i}" for i in range(6)]  # tokenizer knows only 6 ids
    utils = logit_lens.synthetic_token_utils(labels)
    p = logit_lens.LmHeadProjector(weight, token_utils=utils)
    assert p.vocab_size == 10 and p.n_valid == 6
    row = np.zeros(10, dtype=np.float32)
    row[9] = 100.0        # padding rows must be ignored even if highest
    row[8] = -100.0
    row[5] = 3.0
    top = p.top_tokens(row, k=3)
    assert all(i < 6 for i, _ in top["top_up"])
    assert all(i < 6 for i, _ in top["top_down"])
    assert top["top_up"][0][0] == 5
    res = logit_lens.rank_of_token(row, [5], n_valid=6)
    assert res["rank"] == 1


def test_rank_of_token():
    row = np.array([5.0, 1.0, 4.0, 3.0, 2.0], dtype=np.float32)
    res = logit_lens.rank_of_token(row, [0])
    assert res["rank"] == 1 and res["best_id"] == 0
    res = logit_lens.rank_of_token(row, [4])
    assert res["rank"] == 4 and res["best_id"] == 4
    # multiple sub-tokens of one word are scored by their best sub-token
    res = logit_lens.rank_of_token(row, [4, 3])
    assert res["rank"] == 3 and res["best_id"] == 3
    assert logit_lens.rank_of_token(row, [])["rank"] is None


def test_alignment_score():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(20, 20))
    a = (a + a.T) / 2
    res = logit_lens.alignment_score(a, a)
    assert res["spearman"] == pytest.approx(1.0, abs=1e-6)
    res0 = logit_lens.alignment_score(a, rng.normal(size=(20, 20)))
    assert -1.0 <= res0["spearman"] <= 1.0


def test_markdown_table():
    md = logit_lens.markdown_table(["a", "b"], [[1, 2], [3, 4]])
    assert md.startswith("| a | b |")
    assert "| 3 | 4 |" in md


# --------------------------------------------------------------------------- #
# Logit lens: synthetic unembedding + FP8 round-trip
# --------------------------------------------------------------------------- #

def test_synthetic_lm_head_roundtrip(tmp_path, synth):
    path = str(tmp_path / "head.npz")
    data = logit_lens.save_synthetic_lm_head(
        path, vocab_size=64, dim=64, seed=0, emotion_names=synth["names"][:8],
        vectors=synth["vectors"], layer=3)
    assert data["weight"].shape == (64, 64)
    loaded = logit_lens.load_lm_head_npz(path)
    assert np.allclose(loaded["weight"], data["weight"], atol=1e-6)
    assert loaded["token_labels"] == data["token_labels"]
    utils = logit_lens.synthetic_token_utils(loaded["token_labels"])
    assert utils["word_ids"](synth["names"][0])


def test_synthetic_lm_head_fp8_roundtrip(tmp_path, synth):
    path = str(tmp_path / "head_fp8.npz")
    logit_lens.save_synthetic_lm_head(
        path, vocab_size=64, dim=64, seed=0, emotion_names=synth["names"][:8],
        vectors=synth["vectors"], layer=3, quantize=True)
    with np.load(path) as z:
        assert "fp8_bits" in z and "scale_inv" in z
        assert "weight" not in z
        assert z["fp8_bits"].shape == (64, 64)
    loaded = logit_lens.load_lm_head_npz(path)
    assert loaded["weight"].shape == (64, 64)
    assert loaded["quantized"] is True
    # Dequantisation must approximately recover the float32 matrix.
    ref = logit_lens.make_synthetic_lm_head(
        vocab_size=64, dim=64, seed=0, emotion_names=synth["names"][:8],
        vectors=synth["vectors"], layer=3)["weight"]
    cos = (loaded["weight"].ravel() @ ref.ravel()) / (
        np.linalg.norm(loaded["weight"]) * np.linalg.norm(ref))
    assert cos > 0.99


def test_find_lm_head_spec_real_checkpoint():
    """If the local model snapshot is mounted, its index must be readable."""
    model_dir = logit_lens.DEFAULT_MODEL_DIR
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        pytest.skip("model snapshot not available in this environment")
    spec = logit_lens.find_lm_head_spec(model_dir)
    assert spec["safetensors"].endswith(".safetensors")
    assert spec["tensor_name"] == "lm_head.weight"
    assert spec["vocab_size"] == 151936


# --------------------------------------------------------------------------- #
# CLI help + end-to-end pipeline on tiny synthetic data
# --------------------------------------------------------------------------- #

def _run_script(script: str, args: list[str], cwd: str = ROOT) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([PY, os.path.join(ROOT, "scripts", script), *args],
                          cwd=cwd, env=env, capture_output=True, text=True, timeout=600)


@pytest.mark.parametrize("script", ["05_geometry.py", "06_logit_lens.py"])
def test_cli_help(script):
    res = _run_script(script, ["--help"])
    assert res.returncode == 0, res.stderr
    assert "usage" in res.stdout.lower()


def test_geometry_end_to_end(tmp_path):
    out = tmp_path / "results05"
    figs = tmp_path / "figs"
    res = _run_script("05_geometry.py", [
        "--synthetic",
        "--synthetic-emotions", "24", "--synthetic-layers", "6", "--synthetic-dim", "64",
        "--synthetic-families", "4",
        "--layers", "0,2,4", "--fig-layers", "0,2,4",
        "--out-dir", str(out), "--figures-dir", str(figs), "--fig-prefix", "05_test_",
        "--k", "4", "--k-range", "2-6", "--n-pca-components", "5",
        "--n-cluster-pcs", "8", "--top-k-neighbors", "3",
    ])
    assert res.returncode == 0, res.stdout + res.stderr
    required = [
        "summary.json", "run_meta.json",
        "similarity_stack_raw.npz", "similarity_stack_debiased.npz",
        "nearest_neighbors_raw.csv", "nearest_neighbors_debiased.csv",
        "layer_stats_raw.csv", "layer_stats_debiased.csv",
        "pca_summary_raw.csv", "pca_variance_raw.csv",
        "family_stats_raw.csv", "family_analysis_raw.json",
        "synonym_pairs_raw.csv", "clustering_by_layer_raw.csv",
    ]
    for name in required:
        assert (out / name).exists(), f"missing {name}"
    # main-layer-specific files (layer number is auto-selected)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    for src in ("raw", "debiased"):
        s = summary["sources"][src]
        assert s["main_layer"] is not None
        assert (out / f"clusters_{src}_layer{s['main_layer']}_k4.json").exists()
        assert (out / f"pca_projection_{src}_layer{s['main_layer']}.npz").exists()
        assert (out / f"clustering_by_layer_{src}.csv").exists()
    meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
    for key in ("experiment_id", "started_at", "finished_at", "seed", "inputs", "environment"):
        assert key in meta
    assert list(figs.glob("05_test_*.png")), "no figures were written"


def test_logit_lens_end_to_end(tmp_path):
    out05 = tmp_path / "results05"
    out06 = tmp_path / "results06"
    figs = tmp_path / "figs"
    # Reuse the geometry run's synthetic inputs; run geometry first (cheap).
    res0 = _run_script("05_geometry.py", [
        "--synthetic", "--synthetic-emotions", "24", "--synthetic-layers", "6",
        "--synthetic-dim", "64", "--synthetic-families", "4",
        "--layers", "0,2,4", "--fig-layers", "0", "--skip-figures",
        "--out-dir", str(out05), "--figures-dir", str(figs),
        "--k", "4", "--k-range", "2-6", "--n-cluster-pcs", "8",
    ])
    assert res0.returncode == 0, res0.stdout + res0.stderr
    syn_dir = out05 / "synthetic_inputs"
    res = _run_script("06_logit_lens.py", [
        "--synthetic", "--synthetic-dir", str(syn_dir),
        "--synthetic-vocab", "96",
        "--layers", "0,2,4", "--main-layer", "2",
        "--emotions", "fear_000,joy_001,anger_002",
        "--top-k", "5",
        "--out-dir", str(out06), "--figures-dir", str(figs), "--fig-prefix", "06_test_",
    ])
    assert res.returncode == 0, res.stdout + res.stderr
    required = [
        "summary.json", "run_meta.json", "top_tokens.json",
        "top_tokens_up.csv", "top_tokens_down.csv", "own_token_rank.csv",
        "layer_summary.csv", "alignment.csv", "emotion_token_cosines.npz",
        "emotion_token_cosines.csv", "tables.md",
    ]
    for name in required:
        assert (out06 / name).exists(), f"missing {name}"
    top = json.loads((out06 / "top_tokens.json").read_text(encoding="utf-8"))
    assert "records" in top and "raw" in top["records"]
    rec = top["records"]["raw"]["raw_projection"]["2"]["fear_000"]
    assert len(rec["top_up"]) == 5 and len(rec["top_down"]) == 5
    assert list(figs.glob("06_test_*.png")), "no logit-lens figures were written"
    meta = json.loads((out06 / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["synthetic"] is True

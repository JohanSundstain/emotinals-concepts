# Emotion Concepts in Qwen3-32B — reproduction toolkit

Reproduction and adaptation of
[Emotion Concepts and their Function in a Large Language Model](https://transformer-circuits.pub/2026/emotions/)
(Anthropic, 2026) on **Qwen3-32B-FP8** with a **Russian-language** story dataset.

The project extracts emotion directions from the residual stream, validates them
on independent texts, studies their geometry, projects them through the
unembedding (logit lens), and runs causal/behavioural experiments with
activation steering.  It is a methodological reproduction, not a claim of
numerical equivalence with the original work (different model, language and
behavioural scenarios).

> "Functional emotions" here means internal representations that influence
> context processing and behaviour.  Their existence is **not** evidence of
> subjective experience in the model.

---

## 1. What is in the repository

```
main.py                     unified CLI for every stage (start here)
config/
  model.yaml                model snapshot, precision, sanity-check architecture
  data.yaml                 dataset/corpus paths, extraction and checkpoint settings
  experiments.yaml          per-experiment parameters (alphas, layers, budgets)
src/
  data/stories.py           streaming JSONL reader + compact byte-offset index
  data/corpus.py            neutral/validation corpus construction helpers
  model/loader.py           portable Qwen3 loading, architecture read from config.json
  model/hooks.py            residual-stream capture and activation-steering hooks
  extraction/activations.py pooled forward pass; streaming/extraction helpers
  extraction/streaming.py   resumable Stage 1 extractor (sums or per-story modes)
  vectors/construction.py   Emotion Vectors (mu_e - mu_l)
  vectors/debiasing.py      neutral-PCA projection
  analysis/                 cosine similarity, PCA, clustering, logit lens
  evaluation/               generation runner, behavioural experiments and grading
  utils/checkpoint.py       atomic manifests, processed-id log, signal handling
  utils/common.py           config loading, portable path resolution, JSON I/O
  utils/resume.py           small resume helpers (legacy stages)
scripts/                    one driver per stage (called by main.py or directly)
data/                       neutral/validation corpora and evaluation materials
tests/                      CPU tests incl. an end-to-end resume test
docs/                       artifact contracts and checkpointing details
results/                    all outputs (never the dataset)
```

The dataset is **never modified**.  Results live under `results/`; by default
`results/checkpoints/<stage>/` stores resumable manifests.

## 2. Environment

| item | value |
|---|---|
| Model | `Qwen/Qwen3-32B-FP8` local snapshot (container path `/app/model`) |
| Architecture | read at runtime from `config.json` (64 layers, hidden 5120, 64 heads / 8 KV, vocab 151936) |
| Precision | FP8 block-wise weights, bf16 compute |
| Runtime | `transformers` 5.x + `torch` 2.x + CUDA inside the GPU container |
| Python | 3.10+ (tested with 3.12) |
| Extra packages | `numpy scipy scikit-learn pandas matplotlib pyyaml pytest` |

Model-facing stages need CUDA and the 32B weights; analysis stages
(`vectors`, `debiasing`, `validation`, `geometry`, `logit_lens` mostly) are CPU
only.  See `requirements.txt`.

### Model path

Edit `config/model.yaml`:

```yaml
model:
  id: "Qwen/Qwen3-32B-FP8"
  local_path: "/app/model"     # <-- your local snapshot
  load:
    device_map: "auto"
    attn_implementation: "sdpa"
```

Or override per run: `--model-path /data/models/Qwen3-32B-FP8`.
`EMOTION_MODEL_PATH` is also honoured.  Architecture values are always read
from the loaded model; the `expected_architecture` block is only a sanity check.

### Dataset path

Edit `config/data.yaml`:

```yaml
dataset:
  path: "/path/to/stories.jsonl"
  status_filter: "accepted"
```

Or override: `--dataset /path/to/stories.jsonl` / `EMOTION_DATASET_PATH`.
The file must be JSONL with `id`, `emotion`, `story` (optional `topic`,
`status`, `model`, `generation_parameters`, ...).  Paths in the config may be
absolute or relative to the project root; container paths such as `/work/...`
are transparently remapped when the project is opened on another machine.

### Results path

`config/data.yaml -> output.directory` (or `--results-root`, or
`EMOTION_RESULTS_DIR`).  A single stage can be redirected with `--out-dir`.

### GPU container lifecycle

The GPU stack lives in the long-running container `emotion-work` (the project
directory is bind-mounted at `/work`, the model snapshot at `/app/model`).
`docker exec` only works while that container is **running**; a stopped
container must be started again (data under `/work` is on the host mount and is
not lost):

```bash
docker ps -a --filter name=emotion-work        # check status / exit code
docker start emotion-work                       # start the existing container
docker exec -it emotion-work bash               # shell inside it
docker exec emotion-work nvidia-smi             # GPU sanity check
docker exec emotion-work bash -lc 'cd /work/emotion-research && python3 main.py --list'
```

A one-off command from the host:

```bash
docker exec emotion-work bash -lc \
  'cd /work/emotion-research && python3 main.py --experiment extraction --resume'
```

Exit code 137 means SIGKILL (for example `docker stop` after its timeout, an
OOM kill or a host shutdown).  Checkpoints are written atomically and live
under `results/checkpoints/`, so simply restart the container and rerun the
same command with `--resume`.

## 3. Unified CLI

### Interactive emotion inspector

`scripts/emotion_inspector.py` runs one prompt through Qwen3-32B, projects
every token's residual stream onto all 171 emotion vectors and serves a small
browser UI: token strip, token × emotion heatmap, per-layer curves and top
emotions.  It can also generate a continuation and analyse it together with the
prompt.

The easiest way (from the host, container is started automatically if needed)::

    ./scripts/start_inspector.sh
    # prints: Emotion Inspector: http://172.17.0.2:8765

or manually inside the container::

    docker exec -it emotion-work bash
    cd /work/emotion-research
    python3 scripts/emotion_inspector.py --serve --port 8765

Then open the printed URL.  One-shot CLI without a browser::

    python3 scripts/emotion_inspector.py \
        --prompt "Я стою перед закрытой дверью и не знаю, что за ней"

Options: `--vectors` (debiased by default, raw possible), `--layer` initial
layer (default 32), `--top-k`, `--model-path`, `--host`/`--port`.  Model and
vectors are loaded once, so repeated prompts take only the forward pass
(≈1–3 s; generation adds the generated tokens).  The UI uses only local
HTML/JS, no external CDN.

The inspector keeps the 32B model on both GPUs (~17 GiB per GPU).  Before
running extraction/steering/behavioural stages, stop it::

    docker exec emotion-work pkill -f scripts/emotion_inspector.py

## 3. Unified CLI

```bash
python main.py --list
python main.py --experiment <name> [options]
```

Every stage checks its upstream dependencies and refuses to run on incomplete
inputs with an actionable message.

| experiment | output | needs |
|---|---|---|
| `audit` | `results/00_audit/` | dataset |
| `extraction` | `results/01_activations/` | dataset + model |
| `corpora` | `results/04_corpora_activations/` | model |
| `vectors` | `results/02_vectors/` | extraction |
| `debiasing` | `results/03_debias/` | vectors + corpora |
| `validation` | `results/04_validation/` | debiasing + corpora |
| `geometry` | `results/05_geometry/` | vectors |
| `logit_lens` | `results/06_logit_lens/` | debiasing + model |
| `steering` | `results/08_steering/` | debiasing + model |
| `preferences` | `results/09_preferences/` | debiasing + model |
| `blackmail` | `results/10_blackmail/` | debiasing + model |
| `reward_hacking` | `results/11_reward_hacking/` | debiasing + model |
| `sycophancy` | `results/12_sycophancy/` | debiasing + model |
| `locality` | `results/13_locality_roles/` | debiasing + model |
| `collect` | `reports/RESULTS_DUMP.md` | result files |

### Common options

```text
--config-dir DIR          config directory (default: ./config)
--results-root DIR        root for results and checkpoints
--out-dir DIR             redirect the selected stage only
--dataset PATH            story JSONL override
--model-path PATH         model snapshot override
--vectors PATH            vector artefact override.  For downstream stages this is
                          the emotion-vector file to use; for `debiasing` it is
                          the raw Stage-2 `emotion_vectors.npz` input.
--corpus-activations DIR  results/04_corpora_activations override
--emotions a,b,c          emotion subset
--layers 24,32,40 | all   layer subset
--limit N                 limit stories / activities / scenarios / tasks
--start N                 skip N stories (extraction)
--batch-size N
--n-rollouts N / --n-generations N / --max-new-tokens N
--alphas=-0.1,-0.05,0,0.05,0.1
--position-modes all,prompt_only
--layer 32                single layer for behavioural experiments
--seed N
--shard i --nshards n     extraction sharding (one process per GPU)
--single-gpu [--gpu-memory 27GiB]
--resume                  continue from checkpoints (default)
--fresh                   archive the previous state and start over
--force                   alias/supplement for --fresh
--dry-run                 print the resolved command and dependency status, run nothing
--pilot                   small budget where supported
```

## 4. Running the pipeline

```bash
# 0) sanity check of the dataset (CPU)
python main.py --experiment audit

# 1) extraction (GPU).  Two GPUs can run one shard each:
python main.py --experiment extraction --shard 0 --nshards 2 --single-gpu
python main.py --experiment extraction --shard 1 --nshards 2 --single-gpu
# or a single process:
python main.py --experiment extraction --batch-size 32

# 1b) activations of the neutral + validation corpora (needed by stages 3/4)
python main.py --experiment corpora

# 2) emotion vectors
python main.py --experiment vectors

# 3) neutral-PCA debiasing
python main.py --experiment debiasing

# 4) validation on independent corpora (needs data/validation/*.jsonl)
python main.py --experiment validation

# 5) geometry (cosine, PCA, clustering, layer analysis)
python main.py --experiment geometry

# 6) logit lens through the unembedding
python main.py --experiment logit_lens --layers 24,32,40,48,56,63

# 7) activation steering / emotional generation
python main.py --experiment steering --layers 32 --alphas=-0.1,0,0.1

# 8) behavioural experiments
python main.py --experiment preferences
python main.py --experiment blackmail --emotions desperate,calm,angry,nervous,happy,sad
python main.py --experiment reward_hacking
python main.py --experiment sycophancy

# everything in order (long!)
python main.py --experiment all
```

### Resuming

All stages accept `--resume` (the default) and `--fresh`:

```bash
python main.py --experiment extraction --resume
python main.py --experiment extraction --fresh        # archive old state, redo
python main.py --experiment blackmail --resume
```

Resume semantics:

* extraction — skips every completed emotion group and every story recorded as
  processed; a partially finished group resumes from its partial checkpoint;
  per-story mode resumes at batch-group granularity;
* vectors — recomputes only when inputs/config changed; the output is written
  atomically;
* debiasing — skips completed layers, resumes at the first unfinished layer;
* steering — skips completed (layer, alpha, emotion) conditions;
* blackmail / reward_hacking / sycophancy — keeps complete condition cells,
  rewrites the raw JSONL without them and runs the rest;
* preferences — reuses complete languages from `preference_records.jsonl` and
  re-scores only incomplete ones;
* validation / geometry / logit_lens — skip when their summary/artifacts exist
  (`--force` to redo) and write outputs atomically.

A configuration mismatch (different dataset, layers, model revision, pooling
start, extraction mode, emotion selection, variance threshold, ...) raises a
clear error instead of silently mixing incompatible results:

```
[error] checkpoint configuration is incompatible with this run; refusing to continue silently.
differences (stored -> current): {...}
Use a matching configuration, or start a separate run with --fresh
(old results are archived, not deleted).
```

### Extraction modes

`config/data.yaml -> extraction.mode`:

* `sums` (default) — per-emotion sums and counts per layer
  (`partial/group_XXX.npz`).  Memory-light; exactly enough for Stage 2 and the
  original per-emotion mean formula.
* `per_story` — the literal Stage I artifact: every story's pooled vector
  `h_{i,l}` for the selected layers, written to
  `per_story/part_XXXXXX.npz` (float16).  Large on disk
  (≈ 0.66 MB per story for 64×5120 fp16, i.e. ≈ 130 GiB for 205 200 stories);
  use it only when per-story analyses are needed:
  `python main.py --experiment extraction --mode per_story --layers 24,32,40`.

Both modes use the same streaming index and the same checkpoint manager.

### Sharding

`--shard i --nshards n` partitions **emotions** (sorted round-robin), so the
per-emotion results merge without recomputation.  Each shard writes its own
`partial/shard<i>/` and `results/checkpoints/extraction_shard<i>/`.
Two single-GPU processes are the recommended way to use both RTX 5090s.

## 5. Checkpointing and crash safety

The implementation is described in [`docs/CHECKPOINTING.md`](docs/CHECKPOINTING.md).
Summary:

* every long stage has a JSON manifest
  `results/checkpoints/<stage>/state.json` with experiment id, stage, run id,
  resolved config + compatibility hash, model revision, compute parameters,
  total/processed objects, processed ids (`processed_ids.jsonl`), last batch,
  checkpoint path, status and timestamps;
* all state and result files are written to a temporary file, `fsync`ed,
  validated, and atomically `os.replace`d; the previous good copy is kept as
  `.bak`; a corrupt primary is recovered from the backup automatically;
* the manifest is updated **only after** the corresponding results are on disk;
* JSONL result stores are append-only and de-duplicated by a stable key
  (`experiment + layer + story`, or experiment-specific keys), so a rerun never
  duplicates completed work;
* SIGINT/SIGTERM finish the current safe unit (forward pass/batch), save the
  partial checkpoint and mark the stage `interrupted`; a second signal forces
  exit;
* `--fresh` archives old manifests and partial results instead of deleting
  them.

## 6. Output files

```
results/
├── 00_audit/              audit_summary.json, invalid_records.json, ...
├── 01_activations/        emotion_names.json, story_*.npy,
│                          partial/shardN/group_XXX.npz
├── 04_corpora_activations/ neutral.npz, goemotions_*.npz, *.npy
├── 02_vectors/            emotion_vectors.npz, meta.json, layer_stats.json
├── 03_debias/             vectors_debiased.npz, pca_info.json, comparison.json
├── 04_validation/         summary.json, metrics_*.json, top_texts_*.json
├── 05_geometry/           summary.json, per-layer PCA/cosine/cluster files
├── 06_logit_lens/         top_tokens.json, summary.json, tables.md
├── 08_steering/           generations.jsonl, matrix_summary.json, ...
├── 09_preferences/        preferences.json, elo_ru.csv, steering.csv
├── 10_blackmail/          generations.jsonl, summary.json, ...
├── 11_reward_hacking/     generations.jsonl, summary.json, ...
├── 12_sycophancy/         generations.jsonl, summary.json, ...
└── checkpoints/<stage>/   state.json, state.json.bak, processed_ids.jsonl
```

Every stage also writes `_stage_complete.json` after a successful run and a
`run_meta.json`/`*_meta.json` with the resolved config, seed, model revision,
environment and input files.

Tensor layouts are documented in [`docs/INTERFACES.md`](docs/INTERFACES.md).

## 7. Tests

```bash
python -m pytest tests/ -q
```

The CPU suite covers:

* `tests/test_core.py` — residual hooks vs a manual reference on a tiny Qwen3
  model, steering-hook math, vector construction, PCA debiasing;
* `tests/test_checkpoint.py` — atomic save/backup recovery, config-mismatch
  rejection, idempotent processed ids, JSONL de-duplication, streaming JSONL
  validation, **simulated interruption + resume of the real streaming extractor
  on a tiny model**, CLI list/dry-run;
* `tests/test_analysis.py`, `test_materials.py`, `test_evaluation.py`,
  `test_corpus.py` — analysis modules and behavioural-experiment dry runs.

No full extraction or full behavioural experiment is run by the tests.

## 8. Caveats and scope

* The full 205 200-story extraction and the behavioural experiments are
  deliberately **not** executed by the agent; the user runs them with the
  commands above.
* The neutral/validation corpora are prepared separately
  (`scripts/07_prepare_corpora.py`, `data/neutral`, `data/validation`); the
  pipeline does not regenerate them.
* Validation requires a held-out corpus; `data/validation/validation_generated.jsonl`
  may be absent depending on the prepared materials.  Stage 4 handles missing
  corpora individually and reports what it skipped.
* Blackmail is an isolated text simulation — no tools, no side effects; reward
  hacking solutions are graded statically and never executed.
* Steering strength `alpha` is a fraction of the residual-stream L2 norm at the
  steered layer, `h' = h + alpha * ||h|| * v/||v||`, so it is comparable across
  layers/sequences.  `position_mode` supports `all`, `prompt_only` and
  `generated_only` and is correct with the KV cache.

## 9. Russian quick start

See [`README.ru.md`](README.ru.md) for a concise Russian guide.

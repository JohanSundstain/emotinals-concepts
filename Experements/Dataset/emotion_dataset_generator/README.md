# Emotion Dataset Generator

Python tool that generates a dataset of emotional short stories by calling a
local OpenAI-compatible LLM API. It reproduces the dataset structure of
["Emotion Concepts and their Function in a Large Language Model"](https://arxiv.org/abs/2604.07729)
(Anthropic, 2026): 171 emotion concepts x 100 plot topics x 12 stories.

The LLM is used **only** to write story text. To minimize token usage, a single
API request asks for several independent stories for one emotion/topic pair
(default `stories_per_request: 12`), so the full dataset needs ~17,100 requests
instead of 205,200.

## Requirements

- Python 3.8+ (standard library + `pyyaml`, `requests`)
- A running OpenAI-compatible server (e.g. vLLM)

```bash
pip install -r requirements.txt
```

## Quick start

```bash
# 1. Verify the API and auto-detect the model id
python main.py --check-api

# 2. Run the MVP (12 emotions x 30 topics x 5 stories = 1,800 stories)
python main.py --mode mvp

# 3. Full generation (171 x 100 x 12 = 205,200 stories)
python main.py --mode full

# Resume after an interruption (resume is automatic; this flag is optional)
python main.py --mode full --resume
```

> Note: full mode reuses the same `output_directory`. Running it after an MVP
> run keeps the MVP stories and tops them up to 12 per combination (and adds the
> remaining emotions/topics). For a clean full dataset, set `output_directory`
> to a fresh folder (e.g. `data_full`) or delete `data/` first.

Useful extras:

```bash
python main.py --report            # print statistics
python main.py --sample 10         # random sample for manual review
python main.py --mode mvp --limit 1  # smoke-test a single combination
```

## Configuration

Everything is set in `config.yaml` (no source edits needed):

| key | meaning |
| --- | --- |
| `base_url` | OpenAI-compatible base URL (e.g. `http://host:8000/v1`) |
| `model` | model id; leave empty to auto-detect from `/models` |
| `temperature`, `top_p`, `max_tokens` | sampling parameters |
| `stories_per_request` | stories requested per API call |
| `timeout`, `max_retries`, `retry_delay`, `concurrency` | reliability knobs |
| `progress_bar_mode` | `lgbt` progress-bar flag mode: `rainbow`, `ita`, `rus`, `usa`, `white`, ... |
| `output_directory` | output folder (JSONL files) |
| `mode` | `mvp` or `full` |
| `mvp` / `full` | mode-specific sizes (emotions, topics, stories/combination) |
| `validation` | cheap local checks thresholds |

## Data files

- `emotions.json` — 171 emotion concepts from the paper (appendix 6.4), each with
  the English label and Russian word forms used only for the "direct mention" check.
- `topics.json` — 100 plot topics from the paper (appendix 6.5).

## Output

- `data/stories.jsonl` — one accepted story per line.
- `data/rejected.jsonl` — rejected stories with a `rejection_reason`.
- `data/progress.json` — checkpoint / statistics for resume.

Each record stores `id`, `emotion`, `topic`, `story`, `model`,
`generation_parameters`, `status`, `generated_at`, `request_id`, `attempt`, and
(for rejected records) `rejection_reason`.

## Reliability

- Retries on network errors and invalid JSON (re-requesting only missing stories).
- Empty/short/long stories, exact duplicates, and direct emotion mentions are
  rejected by cheap local checks (no second LLM is used for validation).
- Results are appended and flushed after every story and checkpointed after every
  combination, so an interrupted run resumes without losing data.

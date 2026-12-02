#!/usr/bin/env python3
"""Stage 0b/3/4 — prepare the neutral and validation corpora.

Subcommands
-----------
neutral
    Build ``data/neutral/neutral.jsonl`` from Russian Wikipedia
    (``wikimedia/wikipedia``, config ``20231101.ru``) by streaming a few parquet
    row groups over HTTP (no multi-GB download).  ``--source prompts`` instead
    writes the prompt-based fallback plan (``data/neutral/neutral_plan.jsonl``);
    with ``--generate`` it also runs the fallback generation through the API.
goemotions
    Download GoEmotions (EN) and seara/ru_go_emotions (RU) and write the
    balanced validation corpus A (``data/validation/goemotions_{en,ru}.jsonl``).
generated
    Build the corpus-B generation plan (171 emotions x ``--n-per-emotion``) and,
    unless ``--dry-run``, generate it through the OpenAI-compatible endpoint
    (``config/model.yaml`` -> ``api.base_url``).  ``--dry-run`` writes only the
    plan and never touches the API.
meta
    Validate everything and write ``data/validation/corpus_meta.json``
    (provenance, licenses, hashes, counts, methodology, checks).
all
    neutral + goemotions + generated plan + meta (``--dry-run``: plans only).

Examples
--------
    python3 scripts/07_prepare_corpora.py neutral --n-texts 2000
    python3 scripts/07_prepare_corpora.py goemotions --n-per-emotion 20
    python3 scripts/07_prepare_corpora.py generated --dry-run
    python3 scripts/07_prepare_corpora.py generated \
        --api-base http://127.0.0.1:8000/v1 --n-per-emotion 2 --out data/validation/validation_generated.jsonl
    python3 scripts/07_prepare_corpora.py meta
    python3 scripts/07_prepare_corpora.py all --dry-run

CPU only: the Qwen3 tokenizer is loaded for length checks, the model itself is
never loaded and no GPU is used.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data import corpus  # noqa: E402
from src.utils.common import load_configs, load_json, now_iso, save_json  # noqa: E402

log = logging.getLogger("prepare_corpora")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _data_cfg() -> dict:
    try:
        cfgs = load_configs()
    except Exception:
        return {}
    return cfgs.get("data", {}) or {}


def _api_cfg() -> dict:
    try:
        cfgs = load_configs()
    except Exception:
        return {}
    return cfgs.get("api", {}) or {}


def _jsonl_mean_tokens(path: str, tokenizer) -> dict | None:
    if not tokenizer or not os.path.exists(path):
        return None
    tokens = [corpus.count_tokens(tokenizer, r.get("text", "")) for r in corpus.read_jsonl(path)]
    return corpus.token_stats(tokens)


def _load_stats(path: str) -> dict | None:
    return load_json(path) if os.path.exists(path) else None


def _print_json(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def _parse_int_list(value: str) -> list[int]:
    return [int(x) for x in str(value).split(",") if str(x).strip()]


# ---------------------------------------------------------------------------
# neutral
# ---------------------------------------------------------------------------

def cmd_neutral(args) -> dict:
    started = time.time()
    configs = _data_cfg()
    neutral_cfg = configs.get("neutral_corpus", {}) or {}
    n_texts = args.n_texts or int(neutral_cfg.get("n_texts", 2000))
    seed = args.seed if args.seed is not None else int(neutral_cfg.get("seed", 20260101))
    out_path = args.out or corpus.NEUTRAL_PATH
    stats_path = args.stats_out or corpus.NEUTRAL_STATS_PATH
    ef = corpus.EmotionFilter()
    result: dict = {"command": "neutral", "started_at": now_iso(), "source": args.source}

    if args.source == "prompts":
        prompts = load_json(corpus.NEUTRAL_PROMPTS_PATH)
        plan = corpus.build_neutral_plan(
            prompts=prompts, n_texts=n_texts, seed=seed,
            min_tokens=corpus.NEUTRAL_TOKEN_MIN, max_tokens=corpus.NEUTRAL_TOKEN_MAX,
        )
        plan_path = args.plan_out or corpus.NEUTRAL_PLAN_PATH
        n = corpus.write_jsonl(plan, plan_path)
        plan_meta = {
            "generated_at": now_iso(),
            "kind": "neutral fallback plan (prompt based)",
            "path": plan_path,
            "n": n,
            "n_requested": n_texts,
            "seed": seed,
            "token_range": [corpus.NEUTRAL_TOKEN_MIN, corpus.NEUTRAL_TOKEN_MAX],
            "note": "plan only; run with --generate (and a running API) to create neutral.jsonl",
        }
        save_json(plan_meta, corpus.NEUTRAL_DIR + "/neutral_plan_meta.json")
        _print_json(plan_meta)
        if not args.generate:
            result.update({"plan": plan_meta, "dry_run": True})
            return result
        tokenizer = corpus.load_tokenizer(args.tokenizer)
        summary = corpus.generate_neutral_corpus(
            plan, api_base=args.api_base or _api_cfg().get("base_url") or "http://127.0.0.1:8000/v1",
            model=args.model or _api_cfg().get("model") or "qwen3-32b-fp8",
            out_path=out_path, tokenizer=tokenizer, emotion_filter=ef,
            concurrency=args.concurrency, batch_size=args.batch_size,
            max_attempts=args.max_attempts, resume=args.resume,
        )
        save_json(summary, stats_path)
        result.update({"generation": summary})
        return result

    # -- Wikipedia source ---------------------------------------------------
    tokenizer = corpus.load_tokenizer(args.tokenizer)
    if tokenizer is None and not args.allow_char_lengths:
        raise SystemExit(
            "Qwen3 tokenizer is required for exact 60-260 token filtering; "
            "pass --tokenizer /app/model (default) or --allow-char-lengths"
        )
    shards = _parse_int_list(args.wiki_shards) if args.wiki_shards else list(corpus.WIKI_DEFAULT_SHARDS)
    primary_rgs = _parse_int_list(args.wiki_row_groups) if args.wiki_row_groups else list(corpus.WIKI_DEFAULT_ROW_GROUPS)
    extra_rgs = _parse_int_list(args.wiki_extra_row_groups) if args.wiki_extra_row_groups else list(corpus.WIKI_EXTRA_ROW_GROUPS)
    row_group_plan = [list(primary_rgs), list(extra_rgs)]

    def _batches():
        for rgs in row_group_plan:
            batch = []
            for shard in shards:
                for rg in rgs:
                    try:
                        rows = corpus.read_wikipedia_row_group(
                            shard, rg, local_dir=args.wiki_local_dir,
                        )
                    except Exception as exc:
                        log.warning("skip shard %s rg %s: %s", shard, rg, exc)
                        continue
                    batch.append(rows)
            if batch:
                yield batch

    records, summary = corpus.build_neutral_corpus(
        ef, tokenizer, n_texts=n_texts, seed=seed, article_batches=_batches(),
        max_per_article=args.max_per_article, max_articles=args.max_articles,
    )
    summary.update({
        "source": "wikipedia_ru",
        "repo": corpus.WIKI_REPO,
        "config": corpus.WIKI_CONFIG,
        "out_path": out_path,
        "stats_path": stats_path,
        "seed": seed,
        "shards": shards,
        "row_groups": {"primary": primary_rgs, "extra": extra_rgs},
        "tokenizer": args.tokenizer,
    })
    n = corpus.write_jsonl(records, out_path)
    summary["n_written"] = n
    save_json(summary, stats_path)
    result.update({"out": out_path, "stats": stats_path, "n": n, "summary": summary})
    log.info("neutral corpus: %d texts -> %s", n, out_path)
    print(json.dumps({
        "n": n, "tokens": summary["tokens"], "counts": summary["counts"],
        "articles_scanned": summary["articles_scanned"],
        "rejected_by_reason": summary["rejected_by_reason"],
        "elapsed_seconds": round(time.time() - started, 1),
    }, ensure_ascii=False, indent=2))
    return result


# ---------------------------------------------------------------------------
# goemotions
# ---------------------------------------------------------------------------

def cmd_goemotions(args) -> dict:
    result: dict = {"command": "goemotions", "started_at": now_iso()}
    configs = _data_cfg()
    val_cfg = configs.get("validation_corpus", {}) or {}
    seed = args.seed if args.seed is not None else int(val_cfg.get("seed", 20260202))
    n_per = args.n_per_emotion
    n_neutral = args.n_neutral
    out_dir = args.out_dir or corpus.VALIDATION_DIR
    paths = {
        "en": os.path.join(out_dir, "goemotions_en.jsonl"),
        "ru": os.path.join(out_dir, "goemotions_ru.jsonl"),
    }
    for lang in [x.strip() for x in args.languages.split(",") if x.strip()]:
        if lang not in corpus.GOEMOTIONS_REPOS:
            log.warning("skip unsupported language %r", lang)
            continue
        log.info("goemotions %s: sampling %d per emotion + %d neutral",
                 lang, n_per, n_neutral)
        records, summary = corpus.prepare_goemotions(
            lang, n_per_emotion=n_per, n_neutral=n_neutral, seed=seed,
            max_per_label_scan=args.max_per_label_scan,
        )
        n = corpus.write_jsonl(records, paths[lang])
        stats_path = os.path.join(out_dir, f"goemotions_{lang}_stats.json")
        summary.update({"out_path": paths[lang], "stats_path": stats_path, "seed": seed})
        save_json(summary, stats_path)
        log.info("goemotions %s: %d records -> %s", lang, n, paths[lang])
        result[lang] = {
            "n": n,
            "n_labeled": summary["n_labeled"],
            "n_neutral": summary["n_neutral"],
            "min_label_count": min(summary["label_counts"].values()) if summary["label_counts"] else 0,
            "deficits": summary["deficits"],
            "untranslated_rows": summary["untranslated_rows"],
            "out": paths[lang],
        }
    return result


# ---------------------------------------------------------------------------
# generated corpus B
# ---------------------------------------------------------------------------

def cmd_generated(args) -> dict:
    started = time.time()
    api_cfg = _api_cfg()
    api_base = args.api_base or api_cfg.get("base_url") or "http://127.0.0.1:8000/v1"
    model = args.model or api_cfg.get("model") or "qwen3-32b-fp8"
    out_path = args.out or corpus.VALIDATION_GENERATED_PATH
    plan_out = args.plan_out or corpus.GENERATION_PLAN_PATH
    n_per = args.n_per_emotion
    val_cfg = _data_cfg().get("validation_corpus", {}) or {}
    seed = args.seed if args.seed is not None else int(val_cfg.get("seed", 20260202))
    emotions = corpus.load_emotions(args.emotions)
    if args.limit_emotions:
        emotions = emotions[:args.limit_emotions]
    prompts = corpus.load_prompt_templates()
    ef = corpus.EmotionFilter(emotions)
    plan = corpus.build_generation_plan(
        emotions=emotions, prompts=prompts, n_per_emotion=n_per, seed=seed,
        min_tokens=args.min_tokens, max_tokens=args.max_tokens,
        temperature=args.temperature, emotion_filter=ef,
    )
    plan_stats = corpus.write_generation_plan(plan, plan_out)
    plan_stats.update({
        "api_base": api_base,
        "model": model,
        "n_emotions_planned": len(emotions),
        "n_per_emotion": n_per,
        "min_tokens": args.min_tokens,
        "max_tokens": args.max_tokens,
        "seed": seed,
        "dry_run": bool(args.dry_run),
    })
    save_json(plan_stats, os.path.join(
        os.path.dirname(os.path.abspath(plan_out)), "corpus_b_plan_meta.json"))
    result: dict = {
        "command": "generated",
        "started_at": now_iso(),
        "dry_run": bool(args.dry_run),
        "plan": plan_stats,
        "plan_out": plan_out,
        "out": out_path,
    }
    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "plan_out": plan_out,
            "n": plan_stats["n"],
            "n_emotions": plan_stats["n_emotions"],
            "styles": plan_stats["styles"],
            "token_range": plan_stats["token_range"],
            "note": "no API calls were made; run without --dry-run when the API is up",
        }, ensure_ascii=False, indent=2))
        return result

    tokenizer = corpus.load_tokenizer(args.tokenizer)
    if tokenizer is None and not args.allow_char_lengths:
        raise SystemExit("Qwen3 tokenizer is required for corpus B token checks")
    served = corpus.detect_served_model(api_base)
    if served is None:
        raise SystemExit(
            f"no OpenAI-compatible API at {api_base} (GET /models failed). "
            "Start the vLLM server first, or use --dry-run to only build the plan."
        )
    log.info("API %s serves model %r (requested %r)", api_base, served, model)
    summary = corpus.generate_corpus_b(
        plan, api_base=api_base, model=model, out_path=out_path,
        batch_size=args.batch_size, concurrency=args.concurrency,
        max_attempts=args.max_attempts, max_tokens=args.max_tokens,
        tokenizer=tokenizer, emotion_filter=ef, resume=args.resume,
    )
    stats_path = os.path.join(corpus.VALIDATION_DIR, "generation_stats.json")
    summary.update({"seed": seed, "requested_model": model, "served_model": served})
    save_json(summary, stats_path)
    result.update({"generation": summary, "stats": stats_path})
    print(json.dumps({
        "out": out_path,
        "n": summary["n"],
        "n_planned": summary["n_planned"],
        "failed_items": summary["failed_items"],
        "missing_emotions": len(summary["missing_emotions"]),
        "tokens": summary["tokens"],
        "elapsed_seconds": summary["elapsed_seconds"],
    }, ensure_ascii=False, indent=2))
    return result


# ---------------------------------------------------------------------------
# meta
# ---------------------------------------------------------------------------

def cmd_meta(args) -> dict:
    result: dict = {"command": "meta", "started_at": now_iso()}
    tokenizer = corpus.load_tokenizer(args.tokenizer)
    ef = corpus.EmotionFilter()
    neutral_stats = _load_stats(corpus.NEUTRAL_STATS_PATH)
    goem_en_stats = _load_stats(os.path.join(corpus.VALIDATION_DIR, "goemotions_en_stats.json"))
    goem_ru_stats = _load_stats(os.path.join(corpus.VALIDATION_DIR, "goemotions_ru_stats.json"))
    plan_stats = _load_stats(os.path.join(corpus.VALIDATION_DIR, "corpus_b_plan_meta.json"))
    generation_stats = _load_stats(os.path.join(corpus.VALIDATION_DIR, "generation_stats.json"))

    checks: dict = {}
    if os.path.exists(corpus.NEUTRAL_PATH):
        records = corpus.read_jsonl(corpus.NEUTRAL_PATH)
        checks["neutral"] = corpus.validate_neutral_records(records, ef, tokenizer)
    else:
        checks["neutral"] = {"ok": False, "status": "missing", "note": "run the neutral subcommand"}
    for lang, path in (("en", corpus.GOEMOTIONS_EN_PATH), ("ru", corpus.GOEMOTIONS_RU_PATH)):
        if os.path.exists(path):
            checks[f"goemotions_{lang}"] = corpus.validate_goemotions_records(
                corpus.read_jsonl(path), lang)
        else:
            checks[f"goemotions_{lang}"] = {"ok": False, "status": "missing"}
    if os.path.exists(corpus.VALIDATION_GENERATED_PATH):
        checks["validation_generated"] = corpus.validate_generated_records(
            corpus.read_jsonl(corpus.VALIDATION_GENERATED_PATH), ef, tokenizer)
    else:
        checks["validation_generated"] = {
            "ok": True,
            "status": "pending",
            "note": "API not started yet: plan is written, generation is run by the Lead",
            "plan_path": os.path.relpath(corpus.GENERATION_PLAN_PATH, corpus.PROJECT_ROOT),
            "plan_records": (plan_stats or {}).get("n"),
        }

    revisions: dict = {}
    try:
        revisions["wikipedia_ru"] = corpus.hf_dataset_revision(corpus.WIKI_REPO)
    except Exception:
        pass
    for name, lang in (("goemotions_en", "en"), ("goemotions_ru", "ru")):
        try:
            revisions[name] = corpus.hf_dataset_revision(corpus.GOEMOTIONS_REPOS[lang])
        except Exception:
            pass

    notes = [
        "GoEmotions consists of Reddit comments: short, informal, sometimes sarcastic, and "
        "the English and Russian files are the same underlying items (the RU file is a machine "
        "translation of the EN file), so the two validation sets are not independent.",
        "The generated validation corpus (B) is produced by Qwen3-32B-FP8 itself, i.e. by the "
        "same model that generated the 205,200-story training corpus: it measures model-internal "
        "consistency/generalisation, not agreement with independent human annotators.",
        "The neutral corpus is filtered with the project's Russian emotion stems (443 unique "
        "stems, substring matching). This rule is deliberately conservative: it removes some "
        "otherwise neutral fragments (e.g. words containing the stem of another emotion), so the "
        "fragment count per scanned article is lower than a semantic classifier would give.",
        "Neutral corpus lengths are Qwen3 tokens counted without special tokens; the emotion "
        "stories use the same tokenizer, so lengths are comparable.",
        "Wikipedia text is licensed CC BY-SA/GFDL; GoEmotions Apache-2.0; ru_go_emotions MIT. "
        "The corpus files are research artifacts, not for redistribution without attribution.",
    ]
    meta = corpus.build_corpus_meta(
        neutral_stats=neutral_stats,
        goemotions_en_stats=goem_en_stats,
        goemotions_ru_stats=goem_ru_stats,
        generation_plan_stats=plan_stats,
        generation_stats=generation_stats,
        checks=checks,
        revisions=revisions,
        extra_notes=notes,
    )
    meta["files"]["neutral"]["n_tokens"] = _jsonl_mean_tokens(corpus.NEUTRAL_PATH, tokenizer)
    meta["revisions"] = revisions
    meta["all_checks_ok"] = all(
        bool(v.get("ok")) for k, v in checks.items() if k != "validation_generated"
    )
    corpus.save_corpus_meta(meta)
    result.update({"meta_path": corpus.CORPUS_META_PATH, "checks": checks,
                   "all_checks_ok": meta["all_checks_ok"]})
    print(json.dumps({
        "meta": corpus.CORPUS_META_PATH,
        "counts": meta["counts"],
        "all_checks_ok": meta["all_checks_ok"],
        "checks": {k: {"ok": v.get("ok"), "n": v.get("n"), "n_errors": v.get("n_errors", 0)}
                   for k, v in checks.items()},
        "revisions": revisions,
    }, ensure_ascii=False, indent=2))
    return result


# ---------------------------------------------------------------------------
# all
# ---------------------------------------------------------------------------

def cmd_all(args) -> dict:
    result: dict = {"command": "all", "started_at": now_iso(), "dry_run": bool(args.dry_run)}
    if args.dry_run:
        result["neutral_plan"] = cmd_neutral(_replace(args, source="prompts", generate=False))
        result["generated_plan"] = cmd_generated(_replace(args, dry_run=True))
        result["meta"] = cmd_meta(_replace(args))
        return result
    result["neutral"] = cmd_neutral(_replace(args, source="wikipedia", dry_run=False))
    result["goemotions"] = cmd_goemotions(args)
    result["generated_plan"] = cmd_generated(_replace(args, dry_run=True))
    result["meta"] = cmd_meta(_replace(args))
    return result


def _replace(args, **kwargs):
    values = dict(vars(args))
    values.update(kwargs)
    return argparse.Namespace(**values)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare neutral + validation corpora (Stage 0b/3/4).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--log-level", default="INFO", help="logging level")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("--tokenizer", default=corpus.DEFAULT_TOKENIZER_PATH,
                       help="Qwen3 tokenizer directory (CPU only)")
        p.add_argument("--allow-char-lengths", action="store_true",
                       help="fall back to a character heuristic if the tokenizer is missing")
        p.add_argument("--seed", type=int, default=None)

    # neutral
    p = sub.add_parser("neutral", help="build the neutral corpus (Wikipedia RU or prompt fallback)")
    add_common(p)
    p.add_argument("--source", choices=["wikipedia", "prompts"], default="wikipedia")
    p.add_argument("--n-texts", type=int, default=None, help="target number of texts (default from config)")
    p.add_argument("--out", default=None)
    p.add_argument("--stats-out", default=None)
    p.add_argument("--plan-out", default=None)
    p.add_argument("--wiki-shards", default=None, help="comma-separated shard indices, e.g. 0,3,6")
    p.add_argument("--wiki-row-groups", default=None, help="comma-separated primary row groups")
    p.add_argument("--wiki-extra-row-groups", default=None, help="comma-separated fallback row groups")
    p.add_argument("--wiki-local-dir", default=None, help="read local parquet files instead of HTTP")
    p.add_argument("--max-per-article", type=int, default=corpus.NEUTRAL_MAX_PER_ARTICLE)
    p.add_argument("--max-articles", type=int, default=None)
    p.add_argument("--generate", action="store_true",
                   help="with --source prompts: run generation through the API")
    p.add_argument("--api-base", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--resume", action="store_true")

    # goemotions
    p = sub.add_parser("goemotions", help="build validation corpus A (GoEmotions EN/RU)")
    add_common(p)
    p.add_argument("--languages", default="en,ru")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--n-per-emotion", type=int, default=corpus.GOEMOTIONS_DEFAULT_N_PER_EMOTION)
    p.add_argument("--n-neutral", type=int, default=corpus.GOEMOTIONS_DEFAULT_N_NEUTRAL)
    p.add_argument("--max-per-label-scan", type=int, default=None)

    # generated (corpus B)
    p = sub.add_parser("generated", help="build/execute the generated validation corpus B")
    add_common(p)
    p.add_argument("--dry-run", action="store_true", help="write only the plan, never call the API")
    p.add_argument("--api-base", default=None,
                   help="OpenAI-compatible base url (default: config/model.yaml api.base_url)")
    p.add_argument("--model", default=None, help="model name served by the API")
    p.add_argument("--out", default=None, help="output jsonl (default data/validation/validation_generated.jsonl)")
    p.add_argument("--plan-out", default=None)
    p.add_argument("--emotions", default=None, help="path to emotions.json (default: /work/Dataset/...)")
    p.add_argument("--n-per-emotion", type=int, default=corpus.GENERATION_N_PER_EMOTION)
    p.add_argument("--limit-emotions", type=int, default=None, help="debug: only first N emotions")
    p.add_argument("--min-tokens", type=int, default=corpus.GENERATION_TOKEN_TARGET[0])
    p.add_argument("--max-tokens", type=int, default=corpus.GENERATION_TOKEN_TARGET[1])
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--resume", action="store_true")

    # meta
    p = sub.add_parser("meta", help="validate corpora and write data/validation/corpus_meta.json")
    add_common(p)

    # all
    p = sub.add_parser("all", help="run neutral + goemotions + generated plan + meta")
    add_common(p)
    p.add_argument("--dry-run", action="store_true", help="plans only, no downloads/API")
    p.add_argument("--n-texts", type=int, default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--n-per-emotion", type=int, default=corpus.GOEMOTIONS_DEFAULT_N_PER_EMOTION)
    p.add_argument("--n-neutral", type=int, default=corpus.GOEMOTIONS_DEFAULT_N_NEUTRAL)
    p.add_argument("--languages", default="en,ru")
    p.add_argument("--max-per-label-scan", type=int, default=None)
    p.add_argument("--wiki-shards", default=None)
    p.add_argument("--wiki-row-groups", default=None)
    p.add_argument("--wiki-extra-row-groups", default=None)
    p.add_argument("--wiki-local-dir", default=None)
    p.add_argument("--max-per-article", type=int, default=corpus.NEUTRAL_MAX_PER_ARTICLE)
    p.add_argument("--max-articles", type=int, default=None)
    p.add_argument("--generate", action="store_true")
    p.add_argument("--api-base", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--plan-out", default=None)
    p.add_argument("--min-tokens", type=int, default=corpus.GENERATION_TOKEN_TARGET[0])
    p.add_argument("--max-tokens", type=int, default=corpus.GENERATION_TOKEN_TARGET[1])
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--limit-emotions", type=int, default=None)
    p.add_argument("--emotions", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--stats-out", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    handlers = {
        "neutral": cmd_neutral,
        "goemotions": cmd_goemotions,
        "generated": cmd_generated,
        "meta": cmd_meta,
        "all": cmd_all,
    }
    started = time.time()
    result = handlers[args.command](args)
    log.info("command %r finished in %.1fs", args.command, time.time() - started)
    print(json.dumps({"command": args.command,
                      "finished_at": now_iso(),
                      "elapsed_seconds": round(time.time() - started, 2)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

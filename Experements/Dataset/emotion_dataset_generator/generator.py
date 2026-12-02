"""LLM client and story generator.

Uses the local OpenAI-compatible API only to produce text. It batches several
stories into a single request (one request per emotion/topic combination in the
common case) and re-requests only missing stories when a response is short or
malformed.
"""

import json
import logging
import re
import time

import requests

log = logging.getLogger("generator")

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$")
_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_ARRAY_RE = re.compile(r"\[.*\]", re.S)


def detect_model(base_url, timeout=30):
    """Return the first model id advertised by GET {base_url}/models."""
    url = base_url.rstrip("/") + "/models"
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    models = [m["id"] for m in data.get("data", []) if m.get("id")]
    if not models:
        raise RuntimeError("No models found at %s" % url)
    return models[0]


class APIError(Exception):
    pass


def parse_stories(content):
    """Parse a model reply into a list of non-empty story strings."""
    text = (content or "").strip()
    text = _THINK_RE.sub("", text)
    text = _FENCE_RE.sub("", text).strip()
    data = None
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        m = _ARRAY_RE.search(text)
        if m:
            try:
                data = json.loads(m.group(0))
            except (ValueError, TypeError):
                data = None
    if isinstance(data, dict):
        data = data.get("stories")
    if isinstance(data, list):
        out = [x.strip() for x in data if isinstance(x, str) and x.strip()]
        if out:
            return out
    # Fallback: the model returned a single story as plain text (no JSON).
    if (text and "{" not in text and "}" not in text
            and "[" not in text and "]" not in text and len(text) >= 40):
        return [text]
    return []


class Client:
    """Thin OpenAI-compatible chat client with network-level retries."""

    def __init__(self, cfg, model, stats, stats_lock):
        self.base_url = cfg["base_url"].rstrip("/")
        self.model = model
        self.temperature = cfg["temperature"]
        self.top_p = cfg["top_p"]
        self.max_tokens = cfg["max_tokens"]
        self.timeout = cfg["timeout"]
        self.max_retries = cfg["max_retries"]
        self.retry_delay = cfg.get("retry_delay", 2.0)
        self.stats = stats
        self.stats_lock = stats_lock
        self.session = requests.Session()

    def chat(self, messages):
        url = self.base_url + "/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            # Qwen3 served by vLLM emits <think> reasoning by default; disable it
            # so the reply is plain JSON.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        last = None
        for attempt in range(1, self.max_retries + 1):
            try:
                with self.stats_lock:
                    self.stats["requests"] += 1
                r = self.session.post(url, json=payload, timeout=self.timeout)
                if r.status_code >= 400:
                    raise APIError("HTTP %s: %s" % (r.status_code, r.text[:300]))
                data = r.json()
                content = data["choices"][0]["message"].get("content") or ""
                return content, data.get("id")
            except (requests.RequestException, APIError, KeyError, ValueError) as e:
                last = e
                with self.stats_lock:
                    self.stats["api_errors"] += 1
                    if attempt > 1:
                        self.stats["retries"] += 1
                log.warning("API attempt %d failed: %s", attempt, e)
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay * (2 ** (attempt - 1)))
        raise RuntimeError("chat_completion failed after %d attempts: %s"
                           % (self.max_retries, last))


class StoryGenerator:
    """Turns (emotion, topic) into `n` distinct stories, retrying as needed."""

    def __init__(self, cfg, model, stats, stats_lock):
        self.client = Client(cfg, model, stats, stats_lock)
        self.stories_per_request = cfg["stories_per_request"]
        self.max_retries = cfg["max_retries"]
        self.stats = stats
        self.stats_lock = stats_lock

    def _prompt(self, emotion, topic, n, prior):
        system = {
            "role": "system",
            "content": ("You are a creative writing assistant. You write short "
                        "emotional stories in Russian. Reply with valid JSON only."),
        }
        user = (
            "Write %d distinct short stories about different characters "
            "experiencing the target emotion.\n\n"
            "Target emotion: %s\n"
            "Scenario: %s\n\n"
            "Requirements:\n"
            "- Write each story in Russian.\n"
            "- Each story is a single paragraph of roughly 80-200 words.\n"
            "- Convey the emotion implicitly through the character's thoughts, "
            "actions, reactions and circumstances.\n"
            "- Never name the target emotion directly, and avoid its obvious "
            "Russian synonyms and word forms.\n"
            "- Each story must be independent and self-contained, with varied "
            "characters, settings and narrative structures.\n"
            "- Avoid repetitive templates and repeated openings.\n\n"
            'Return ONLY a valid JSON object with a single "stories" array '
            "containing exactly %d strings, and nothing else."
        ) % (n, emotion, topic, n)
        if prior:
            user += "\n\nDo not repeat any of these earlier story openings:\n"
            user += "\n".join("- " + p[:100] for p in prior)
        return [system, {"role": "user", "content": user}]

    def generate(self, emotion, topic, n, prior_texts=()):
        """Ask the model for `n` stories in a single request.

        Returns a list of (story, request_id) tuples (length <= n). Parsing,
        in-batch de-duplication and the "request only the missing stories"
        topping-up is handled by the caller (the orchestrator in main.py).
        """
        batch_n = min(self.stories_per_request, n)
        messages = self._prompt(emotion, topic, batch_n, list(prior_texts))
        content, rid = self.client.chat(messages)
        out = []
        seen = set()
        for s in parse_stories(content):
            key = s.strip().lower()
            if key in seen:
                continue
            seen.add(key)
            out.append((s, rid))
        return out[:n]

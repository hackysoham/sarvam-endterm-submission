from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
log = logging.getLogger(__name__)

DEFAULT_GEN_MODEL = "deepseek-v4.1-flash"
DEFAULT_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
# OpenCode Go asks non-OpenCode clients to identify themselves and send a stable
# session id so requests route and cache correctly.
OPENCODE_USER_AGENT = "bill-cipher-data-pipeline/1.0"
OPENCODE_SESSION = "bill-cipher-part-a"
DEFAULT_RPM = 38
DEFAULT_MAX_TOKENS = 8192
DEFAULT_TEMPERATURE = 1
# Seconds before a hung request is abandoned (the SDK default is 600).
REQUEST_TIMEOUT = 120.0


class ResponseArchive:
    """Append-only JSONL archive of every successful LLM response.

    Keyed by a hash of the full request plus the caller's attempt number, so a rerun
    replays exactly the same answers (including retries after a rejected answer):
    translations become reproducible and a resume never pays for a call twice.
    LLM_ARCHIVE sets the path; LLM_ARCHIVE=off disables it.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        env = os.getenv("LLM_ARCHIVE", "")
        self.enabled = env.lower() != "off"
        self.path = Path(path or env or "outputs/llm_archive.jsonl")
        self._lock = threading.Lock()
        self._data: dict[str, str] | None = None

    @staticmethod
    def key(model: str, system: str, user: str, max_tokens: int, temperature: float, attempt: int) -> str:
        blob = json.dumps([model, system, user, max_tokens, temperature, attempt], ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _load(self) -> dict[str, str]:
        if self._data is None:
            self._data = {}
            if self.enabled and self.path.exists():
                for line in self.path.read_text(encoding="utf-8").splitlines():
                    try:
                        rec = json.loads(line)
                        self._data[rec["key"]] = rec["response"]
                    except Exception:
                        continue  # torn last line after a crash
        return self._data

    def get(self, key: str) -> str | None:
        if not self.enabled:
            return None
        with self._lock:
            return self._load().get(key)

    def put(self, key: str, model: str, response: str) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._load()[key] = response
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "model": model, "time": time.time(),
                                    "response": response}, ensure_ascii=False) + "\n")


ARCHIVE = ResponseArchive()


class RateLimiter:
    """Thread-safe rate limiter based on requests-per-minute (RPM)."""

    def __init__(self, rpm: int = DEFAULT_RPM) -> None:
        self.interval = 60.0 / max(1, rpm)
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self.interval
        if slot > now:
            time.sleep(slot - now)


class TruncatedError(Exception):
    pass


def get_llm_client(
    api_key: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
) -> OpenAI | None:
    """Create an OpenAI-compatible client for OpenCode Go (default) or a custom endpoint."""
    if os.getenv("BILL_CIPHER_DISABLE_LLM", "").lower() in ("1", "true", "yes"):
        log.info("BILL_CIPHER_DISABLE_LLM is set: hard kill-switch active, skipping LLM client instantiation.")
        return None

    key = api_key or os.getenv("OPENCODE_API_KEY") or os.getenv("NVIDIA_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        log.warning("No OPENCODE_API_KEY, NVIDIA_API_KEY or OPENAI_API_KEY is set. LLM calls will fallback.")
        return None
    # Retries happen in call_llm, under the rate limiter; SDK retries would bypass it.
    return OpenAI(
        base_url=base_url,
        api_key=key,
        max_retries=0,
        timeout=REQUEST_TIMEOUT,
        default_headers={
            "User-Agent": OPENCODE_USER_AGENT,
            "x-opencode-session": OPENCODE_SESSION,
        },
    )


def call_llm(
    client: OpenAI,
    limiter: RateLimiter,
    model: str,
    system: str,
    user: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    retries: int = 4,
    attempt_id: int = 0,
) -> str:
    """Call the LLM with exponential backoff and rate limiting.

    attempt_id is the caller's retry index; together with the request it keys the
    response archive, so archived answers are replayed instead of re-requested.
    """
    key = ResponseArchive.key(model, system, user, max_tokens, DEFAULT_TEMPERATURE, attempt_id)
    cached = ARCHIVE.get(key)
    if cached is not None:
        return cached
    last_err: Exception | None = None
    for attempt in range(retries):
        limiter.wait()
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "max_tokens": max_tokens,
                "temperature": DEFAULT_TEMPERATURE,
            }
            # Legacy fallback: if a Nemotron model is selected, disable its hidden reasoning.
            if "nvidia" in model.lower():
                kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

            resp = client.chat.completions.create(**kwargs)
            choice = resp.choices[0]
            text = (choice.message.content or "").strip()
            if choice.finish_reason == "length":
                raise TruncatedError("Hit max_tokens limit in LLM generation")
            if choice.finish_reason != "stop" or not text:
                raise RuntimeError(f"Bad completion finish_reason: {choice.finish_reason}")
            ARCHIVE.put(key, model, text)
            return text
        except TruncatedError:
            raise
        except Exception as e:
            last_err = e
            backoff = min(2 ** attempt, 20)
            log.warning("LLM attempt %d/%d failed: %s. Retrying in %ds...", attempt + 1, retries, e, backoff)
            time.sleep(backoff)

    raise RuntimeError(f"LLM call failed after {retries} attempts: {last_err}")


def parse_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object found")
    return json.loads(text[start:end + 1])

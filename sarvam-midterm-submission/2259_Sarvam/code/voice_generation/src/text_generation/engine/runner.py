"""Thread-safe batch generation runner with multi-tier fallback, multi-key rotation, and rate-limit backoff."""
from __future__ import annotations

import json
import os
import re
import string
from functools import lru_cache
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ..audit.dedup import get_text_hash
from ..audit.guard import audit_text
from ..numbers.engine import HINDI_0_TO_99, hindi_num2words
from ..specs.archetypes import generate_edge_case_spec
from ..specs.prompts import SYSTEM_PROMPT, build_prompt

# Spec fields reported as ground-truth key spans (when they appear verbatim in the text), in order.
_KEY_FIELDS = (
    "pnr_num", "train_no", "otp_num", "account_num", "pincode", "uan_num",
    "meter_num", "case_num", "amount", "final_amount", "trap_amount",
    "trap_time", "final_time", "trap_code", "final_code",
    "name", "name2", "amount2", "pnr_num2", "otp_num2",
    "date_str", "time_str", "day", "city", "dest_city", "repair_cue",
)

# Words that, right before a key, mean the key is only part of a bigger number in the text
# ("पौने पाँच लाख" contains "पाँच लाख"; "छत्तीस लाख" contains "तीस लाख").
_NUMBER_PREFIXES = frozenset(HINDI_0_TO_99) | {"सौ", "हज़ार", "लाख", "करोड़", "पौने", "सवा", "साढ़े", "डेढ़", "ढाई", "दशमलव"}


@lru_cache(maxsize=4096)
def _key_pattern(value: str) -> "re.Pattern[str]":
    # Whole words only: not glued to other Devanagari letters on either side
    return re.compile(rf"(?<![\u0900-\u097F]){re.escape(value)}(?![\u0900-\u097F])")


def _spoken_as_key(value: str, text: str) -> bool:
    """value is said as its own phrase in text (not inside a longer word or a bigger number)."""
    words = value.split()
    starts_with_number = bool(words) and words[0] in _NUMBER_PREFIXES
    for m in _key_pattern(value).finditer(text):
        if not starts_with_number:
            return True
        # "पाँच सौ रुपये" inside "बाईस हज़ार पाँच सौ रुपये" is part of a bigger number
        before = text[:m.start()].split()
        if not before or before[-1].strip(",।?!") not in _NUMBER_PREFIXES:
            return True
    return False


class KeyPool:
    """Manages an OpenAI-compatible client pool with automatic key rotation and rate-limit backoff."""

    def __init__(self, api_keys: list[str], base_url: str = "https://openrouter.ai/api/v1"):
        from openai import OpenAI
        self.api_keys = [k.strip() for k in api_keys if k.strip()]
        self.base_url = base_url
        self.current_idx = 0
        self.lock = threading.Lock()
        self.clients = [OpenAI(base_url=base_url, api_key=k) for k in self.api_keys]

    def get_client(self) -> Any:
        with self.lock:
            if not self.clients:
                return None
            return self.clients[self.current_idx]

    def rotate_or_backoff(self, err_msg: str, failed_client: Any = None) -> None:
        """Rotates to next key if multiple exist, or pauses with countdown if all keys are rate-limited.

        failed_client: the client that hit the limit. If another thread already rotated away from it,
        nothing happens (two simultaneous 429s used to rotate twice, back onto the limited key).
        """
        with self.lock:
            if failed_client is not None and self.clients and self.clients[self.current_idx] is not failed_client:
                return
            if len(self.clients) > 1:
                prev = self.current_idx
                self.current_idx = (self.current_idx + 1) % len(self.clients)
                sys.stdout.write(f"\n[Key Rotation] Key #{prev + 1} hit rate limit. Switched to Key #{self.current_idx + 1} of {len(self.clients)}.\n")
                sys.stdout.flush()

                # If we just cycled back to the start, pause briefly for free tier per-minute quotas to reset
                if self.current_idx == 0:
                    sys.stdout.write(
                        f"\n>>> [Notice] All {len(self.clients)} keys have been rotated through! Pausing 15s for free quotas to reset...\n"
                        f">>> (If you want to add Key #{len(self.clients) + 1} & #{len(self.clients) + 2}, press Ctrl+C, add them to your command, and re-run to resume instantly!)\n\n"
                    )
                    sys.stdout.flush()
                    time.sleep(15)
                return

        # Single key rate-limit backoff
        sys.stdout.write("\n[OpenRouter Free Limit] Key #1 rate-limited. Pausing 15s to reset quota... (Press Ctrl+C to add more accounts anytime)\n")
        sys.stdout.flush()
        time.sleep(15)


def generate_single_sample(
    idx: int,
    key_pool: Any = None,
    seen_hashes: set[str] | None = None,
    hash_lock: threading.Lock | None = None,
    model: str = "qwen/qwen-2.5-72b-instruct",
    strict_llm: bool = False,
    client: Any = None,
    tier: str = "standard",
) -> dict[str, Any]:
    """Generate and audit a single synthetic Hindi sentence with thread-safe deduplication.

    Args:
        tier: Duration tier — "standard" (10-30s, 28-68 words) or "long" (30-50s, 60-120 words).
    """
    if seen_hashes is None:
        seen_hashes = set()
    if hash_lock is None:
        hash_lock = threading.Lock()

    pool = key_pool if isinstance(key_pool, KeyPool) else None
    fixed_client = None if pool is not None else (key_pool if key_pool is not None else client)

    max_retries = 25 if strict_llm else 10
    spec = None
    text = ""
    is_llm = False

    for attempt in range(max_retries):
        spec = generate_edge_case_spec(tier=tier)
        user_prompt = build_prompt(spec)

        # Ask the pool on every attempt so a key rotation also applies to in-flight samples.
        target_client = pool.get_client() if pool is not None else fixed_client
        if target_client is not None:
            try:
                resp = target_client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.6,
                    max_tokens=300
                )
                cand = resp.choices[0].message.content.strip().strip('"\'')
                passed, reason = audit_text(cand, tier=tier)
                if passed:
                    thash = get_text_hash(cand)
                    with hash_lock:
                        if thash not in seen_hashes:
                            seen_hashes.add(thash)
                            text = cand
                            is_llm = True
                            break
            except Exception as e:
                err_str = str(e)
                err_lower = err_str.lower()
                sys.stdout.write(f"\n[API Error] {err_str[:120]}...\n")
                sys.stdout.flush()

                if "404" in err_lower or "unavailable" in err_lower:
                    sys.stdout.write(f"[Fatal] Model '{model}' is not available on OpenRouter! Please check model slug.\n")
                    sys.stdout.flush()
                    if strict_llm:
                        raise RuntimeError(f"Model '{model}' is unavailable on provider: {err_str}")

                if "401" in err_lower or "unauthorized" in err_lower:
                    sys.stdout.write("[Fatal] Invalid API key! Please verify your OpenRouter key.\n")
                    sys.stdout.flush()
                    if strict_llm:
                        raise RuntimeError(f"Authentication failed: {err_str}")

                if pool is not None and ("429" in err_lower or "rate limit" in err_lower or "quota" in err_lower):
                    key_pool.rotate_or_backoff(err_lower, failed_client=target_client)

                if strict_llm:
                    time.sleep(2)
                    continue

        if not strict_llm:
            # If LLM failed or collided, verify and use audited fallback
            fb = spec["fallback"]
            passed_fb, _ = audit_text(fb, tier=tier)
            if passed_fb:
                fb_hash = get_text_hash(fb)
                with hash_lock:
                    if fb_hash not in seen_hashes:
                        seen_hashes.add(fb_hash)
                        text = fb
                        is_llm = False
                        break
    else:
        if strict_llm:
            raise RuntimeError(f"Strict LLM mode enabled: Failed to generate audited LLM sample after {max_retries} attempts.")
        # Deterministic unique spoken token in pure Devanagari words to guarantee 0 collisions.
        # The suffix adds up to ~7 words, so re-draw the spec until the result still passes the audit.
        for _ in range(50):
            text = f"{spec['fallback'].rstrip('।?!')}। संदर्भ क्रमांक {hindi_num2words(idx)}।"
            if audit_text(text, tier=tier)[0]:
                break
            spec = generate_edge_case_spec(tier=tier)
        with hash_lock:
            seen_hashes.add(get_text_hash(text))
        is_llm = False

    # Entity key spans for the downstream Whisper QA audit: spoken verbatim, as whole words, and for
    # template text only fields the template actually used (an unused field can still occur by chance
    # inside other words, e.g. amount2 "तीस लाख रुपये" inside "छत्तीस लाख रुपये").
    used = spec.get("template_fields") if not is_llm else None
    keys = [spec["org"]] if _spoken_as_key(spec["org"], text) else []
    for k in _KEY_FIELDS:
        if k in spec and (used is None or k in used) and spec[k] not in keys and _spoken_as_key(spec[k], text):
            keys.append(spec[k])

    return {
        "id": f"SYNTH_{idx:06d}",
        "text": text,
        "category": spec["domain"],
        "edge_case": spec["edge_type"],
        "tier": tier,
        "keys": keys,
        "corpus": f"llm:{model}" if is_llm else "fallback:curated-rules"
    }


def generate_corpus(
    output_path: str | Path,
    num_samples: int = 11500,
    max_workers: int = 4,
    api_key: str | list[str] | None = None,
    base_url: str = "https://openrouter.ai/api/v1",
    model: str = "qwen/qwen-2.5-72b-instruct",
    strict_llm: bool = False,
) -> Path:
    """Generate complete synthetic text corpus with automatic resume and key rotation."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    key_pool = None
    if api_key:
        keys_list = [k.strip() for k in (api_key.split(",") if isinstance(api_key, str) else api_key) if k.strip()]
        try:
            key_pool = KeyPool(keys_list, base_url=base_url)
            print(f"Loaded {len(keys_list)} API key(s) into rotation pool for model '{model}'.")
            if strict_llm:
                print("Strict LLM Mode: ENABLED (100% of sentences will be generated by Qwen; fallbacks disabled).")
        except ImportError:
            if strict_llm:
                raise RuntimeError("Strict LLM mode needs the 'openai' package: pip install openai")
            print("Notice: 'openai' package not installed, running in pure audited fallback mode.")

    seen_hashes: set[str] = set()
    hash_lock = threading.Lock()
    existing_count = 0
    llm_count = 0
    fallback_count = 0
    done_idx: set[int] = set()

    # Auto-resume: Load already generated records and their hashes to prevent duplicates
    if out_p.exists():
        with open(out_p, "r", encoding="utf-8") as f_in:
            for line in f_in:
                line = line.strip()
                if line:
                    try:
                        data = json.loads(line)
                        if "text" in data:
                            seen_hashes.add(get_text_hash(data["text"]))
                        rid = str(data.get("id", ""))
                        if rid.startswith("SYNTH_") and rid[6:].isdigit():
                            done_idx.add(int(rid[6:]))
                        if data.get("corpus", "").startswith("llm:"):
                            llm_count += 1
                        else:
                            fallback_count += 1
                        existing_count += 1
                    except Exception:
                        pass
        if existing_count > 0:
            print(f"Resuming generation: Found {existing_count} existing records in {out_p} ({len(seen_hashes)} unique hashes loaded).")
            print(f"Previous Stats: {llm_count} LLM-synthesized ({llm_count/existing_count*100:.1f}%), {fallback_count} fallbacks.")

    if existing_count >= num_samples:
        print(f"Target of {num_samples} records already reached ({existing_count} present in {out_p}). Nothing to generate.")
        return out_p

    remaining = num_samples - existing_count
    print(f"Generating {remaining} remaining records ({existing_count}/{num_samples} completed) to {out_p}...")
    completed = existing_count
    # Parallel workers finish out of order, so an interrupted run leaves gaps in the ids: fill the
    # gaps first instead of assuming ids 1..existing_count exist (which duplicated some ids).
    todo: list[int] = []
    i = 1
    while len(todo) < remaining:
        if i not in done_idx:
            todo.append(i)
        i += 1

    # A crash mid-write leaves a torn last line (already skipped above): cut it off so the next
    # record starts on a clean line instead of being glued onto the fragment.
    if out_p.exists() and out_p.stat().st_size:
        data = out_p.read_bytes()
        if not data.endswith(b"\n"):
            with open(out_p, "r+b") as fb:
                fb.truncate(data.rfind(b"\n") + 1)

    report_interval = 10 if num_samples > 100 else 1

    # Write in append mode
    with open(out_p, "a", encoding="utf-8") as f_out:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    generate_single_sample,
                    idx,
                    key_pool,
                    seen_hashes,
                    hash_lock,
                    model,
                    strict_llm,
                    None,
                    "standard" if (idx % 5 < 3) else "long",
                )
                for idx in todo
            ]
            try:
                for fut in as_completed(futures):
                    rec = fut.result()
                    f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f_out.flush()
                    completed += 1
                    if rec.get("corpus", "").startswith("llm:"):
                        llm_count += 1
                    else:
                        fallback_count += 1

                    if completed % report_interval == 0 or completed == num_samples:
                        llm_pct = (llm_count / completed) * 100 if completed > 0 else 0
                        print(f"Progress: {completed}/{num_samples} ({completed / num_samples * 100:.1f}%) | Qwen: {llm_count} ({llm_pct:.1f}%) | Fallback: {fallback_count}")
            except BaseException:
                # Fatal API error (strict mode 404/401) or Ctrl+C: don't run the thousands of queued calls
                executor.shutdown(wait=False, cancel_futures=True)
                raise

    print(f"\nSuccessfully finalized {completed} records into {out_p} (Qwen LLM: {llm_count}, Fallback: {fallback_count})")
    return out_p

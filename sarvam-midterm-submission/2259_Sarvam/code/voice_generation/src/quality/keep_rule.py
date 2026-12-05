"""The keep / reject rule for a generated clip."""
from __future__ import annotations

import math
import re
from typing import Any

# Numbers, amounts and negations: a missed key containing one of these is never forgiven.
# Words must stand alone (not inside another Devanagari word), so "मतलब" does not count as "मत".
_CRITICAL_WORDS = (
    "नहीं|नही|मत|बिना|शून्य|एक|दो|तीन|चार|पाँच|पांच|छह|सात|आठ|नौ|दस|"
    "हज़ार|हजार|लाख|करोड़|करोड|सौ|रुपये|रुपए|प्रतिशत|दशमलव"
)
_CRITICAL_KEY = re.compile(rf"[0-9]|(?<![ऀ-ॿ])(?:{_CRITICAL_WORDS})(?![ऀ-ॿ])")


def _is_nan(x: Any) -> bool:
    try:
        return math.isnan(float(x))
    except (TypeError, ValueError):
        return True


def decide(
    check: dict[str, Any],
    cer_limit: float = 0.20,
    cer_limit_no_keys: float = 0.25,
    cer_max_all_keys: float = 0.35,
) -> tuple[bool, str]:
    """Keep a clip if every key span is found and CER is healthy.

    Enforces strict quality guards:
    1. Sentences without key spans: accepted if CER <= cer_limit_no_keys (default 0.25).
    2. All key spans found: accepted ONLY if CER <= cer_max_all_keys (default 0.35) to reject garbled / hallucinated audio.
    3. Missing key spans: strictly REJECTED if any missed key is critical (numbers, amounts, negations).
       Only non-critical keys (names/entities) may be forgiven if overall CER <= cer_limit (default 0.20).
    """
    cer = check.get("cer")
    if cer is None or _is_nan(cer):  # also catches numpy NaN, not only Python float
        return False, "CER is undefined or NaN (transcription or scoring error)"
    cer = float(cer)

    keys_total = check.get("keys_total") or 0
    if keys_total == 0:
        ok = cer <= cer_limit_no_keys
        return ok, f"no key spans; CER {cer:.2f} {'<=' if ok else '>'} {cer_limit_no_keys}"

    if check.get("all_keys"):
        if cer > cer_max_all_keys:
            return False, f"all keys found but CER {cer:.2f} > {cer_max_all_keys} (garbled/hallucination)"
        return True, "all key spans found"

    missed_keys = [str(k) for k in (check.get("missed") or [])]
    missed = ", ".join(missed_keys)
    if any(_CRITICAL_KEY.search(k) for k in missed_keys):
        return False, f"critical key span missed ({missed}); CER {cer:.2f}"

    if cer <= cer_limit:
        return True, f"non-critical key missing ({missed}) but CER {cer:.2f} <= {cer_limit} (spelling)"

    return False, f"key span missing ({missed}) and CER {cer:.2f} > {cer_limit}"

"""Map the punctuated English ``text`` onto MFA word times (v2 final dataset).

MFA aligned a normalised rendering of the text (lowercase, no punctuation, numbers spelled out),
so ``english.words`` does not always line up 1:1 with ``text.split()``:

    text  "struck at 7:09 a.m. local"      MFA  struck at seven oh nine a m local
    text  "do-it-yourself shows"            MFA  do it yourself shows

The trainer needs one timed span per whitespace word of the target text, so each text word gets
the MFA words it became: start of the first, end of the last. This is a monotonic dynamic
program over (text word, MFA word) where a text word consumes 1..K consecutive MFA words:

* exact match after normalisation (lowercase, alphanumerics only, & -> and, % -> percent): cost 0
* a word with digits ("7:09", "25", "1990s"): cost 0 when a num2words reading matches exactly,
  otherwise a flat cost, so the exactly-matching neighbours decide how many MFA words it takes
* anything else: a string-similarity cost (should be rare; counted)

Punctuation-only text tokens ("-", "--", "...") are first glued to a neighbour word, so every
text word has letters or digits. Nothing here changes any time: spans are MFA's own times.
A row whose mapping needs many dissimilar matches is reported as a drop, never guessed.
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any, Sequence

MAX_SPAN = 14                 # one text word may cover at most this many MFA words ("1,234,567")
NUMBER_COST = 1.0
FUZZY_DROP_RATIO = 0.1        # drop the row if more than this share of words are fuzzy matches
FUZZY_MAX_COST = 1.5          # ... or any single fuzzy match is this bad
_SYMBOLS = {"&": " and ", "%": " percent ", "+": " plus ", "@": " at "}
_OPENERS = ("(", "[", "{", "“", "‘", "\"", "'", "₹", "$", "#")

try:   # optional: exact checks for numbers; the mapping works without it
    from num2words import num2words as _num2words
except ImportError:   # pragma: no cover
    _num2words = None


def key(word: str) -> str:
    # accents off ("São" -> "sao", "Křižík" -> "krizik"): MFA's dictionary words are plain ASCII
    w = unicodedata.normalize("NFKD", word.lower().replace("’", "'"))
    w = "".join(ch for ch in w if not unicodedata.combining(ch))
    for sym, rep in _SYMBOLS.items():
        w = w.replace(sym, rep)
    return re.sub(r"[^0-9a-zÀ-ɏ]", "", w)


def _has_content(token: str) -> bool:
    return bool(key(token))


def glue_punct(tokens: Sequence[str]) -> list[str]:
    """Attach punctuation-only tokens to a neighbour (closing -> previous, opening -> next)."""
    out: list[str] = []
    pending = ""
    for tok in tokens:
        if _has_content(tok):
            out.append(pending + tok)
            pending = ""
        elif out and not tok.startswith(_OPENERS):
            out[-1] += tok
        else:
            pending += tok
    if pending:
        if out:
            out[-1] += pending
        else:
            return list(tokens)
    return out


def _number_readings(token: str) -> set[str]:
    if _num2words is None:
        return set()
    readings: set[str] = set()
    core = token.lower().replace(",", "")
    # a single number with optional symbols around it: "25", "$5", "3.5%", "21st", "(1990)"
    match = re.fullmatch(r"[^0-9a-z]*([0-9]+(?:\.[0-9]+)?)(st|nd|rd|th)?([^0-9a-z]*)", core)
    if match:
        number, suffix, _ = match.groups()
        value: float | int = float(number) if "." in number else int(number)
        forms = [{"to": "ordinal"}] if suffix else [{}, {"to": "year"}]
        extra = key(core.replace(number, " ").replace(suffix or "", " "))   # "$" -> dollar etc.
        for kwargs in forms:
            if isinstance(value, float) and kwargs:
                continue
            try:
                spoken = key(_num2words(value, **kwargs))
            except (ValueError, OverflowError, NotImplementedError):
                continue
            readings.update({spoken, spoken + extra, extra + spoken})
    # mixed tokens: each digit run read as a number, letters kept ("Z6" -> zsix, "1MG" -> onemg,
    # "8pm" -> eightpm, "Book2" -> booktwo, "3D" -> threed)
    try:
        mixed = re.sub(r"[0-9]+", lambda d: " " + _num2words(int(d.group())) + " ", core)
        readings.add(key(mixed))
    except (ValueError, OverflowError, NotImplementedError):
        pass
    digits = re.sub(r"[^0-9]", "", core)
    if digits:
        names = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
        readings.add("".join(names[int(d)] for d in digits))
    return readings


def _cost(token: str, tkey: str, wkey: str, readings: set[str] | None) -> tuple[float, str]:
    if tkey == wkey:
        return 0.0, "exact"
    if any(ch.isdigit() for ch in token):
        if readings and wkey in readings:
            return 0.0, "number"
        # letters around the digits must still be there ("1990s" -> ...ninety s / nineties)
        return NUMBER_COST, "number"
    ratio = SequenceMatcher(None, tkey, wkey, autojunk=False).ratio()
    return 3.0 * (1.0 - ratio), "fuzzy"


def map_text_to_mfa(text: str, mfa_words: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Return {"status": "ok", "words": [{"word", "start", "end"}...], "stats": {...}} or a drop.

    ``mfa_words``: [{"word", "start", "end"}] in time order (english.words)."""
    tokens = glue_punct(text.split())
    words = [w for w in mfa_words if key(str(w["word"]))]
    n, m = len(tokens), len(words)
    if n == 0 or m == 0:
        return {"status": "drop_empty"}
    if n > m:
        return {"status": "drop_more_text_words_than_mfa", "n_text": n, "n_mfa": m}
    tkeys = [key(t) for t in tokens]
    wkeys = [key(str(w["word"])) for w in words]
    readings = [(_number_readings(t) if any(c.isdigit() for c in t) else None) for t in tokens]
    inf = float("inf")
    band = abs(m - n) + MAX_SPAN + 4
    dp = [[inf] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, str, float] | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(1, n + 1):
        centre = i * m / n
        lo = max(i, int(centre) - band)
        hi = min(m - (n - i), int(centre) + band)
        for j in range(lo, hi + 1):
            best, arg = inf, None
            concat = ""
            for k in range(1, min(MAX_SPAN, j - (i - 1)) + 1):
                concat = wkeys[j - k] + concat
                prev = dp[i - 1][j - k]
                if prev == inf:
                    continue
                c, kind = _cost(tokens[i - 1], tkeys[i - 1], concat, readings[i - 1])
                total = prev + c + 1e-3 * (k - 1)        # tie-break: prefer shorter spans
                if total < best:
                    best, arg = total, (k, kind, c)
            dp[i][j], back[i][j] = best, arg
    if dp[n][m] == inf:
        return {"status": "drop_no_alignment", "n_text": n, "n_mfa": m}
    spans, j = [], m
    kinds = {"exact": 0, "number": 0, "fuzzy": 0}
    worst = 0.0
    for i in range(n, 0, -1):
        k, kind, c = back[i][j]  # type: ignore[misc]
        spans.append((j - k, j - 1))
        kinds[kind] += 1
        if kind == "fuzzy":
            worst = max(worst, c)
        j -= k
    spans.reverse()
    stats = {"n_text": n, "n_mfa": m, **kinds, "worst_fuzzy_cost": round(worst, 3),
             "one_to_one": n == m and kinds["exact"] == n}
    if kinds["fuzzy"] > FUZZY_DROP_RATIO * n or worst > FUZZY_MAX_COST:
        return {"status": "drop_text_mfa_mismatch", "stats": stats}
    out = [{"word": tokens[i], "start": float(words[a]["start"]), "end": float(words[b]["end"])}
           for i, (a, b) in enumerate(spans)]
    return {"status": "ok", "words": out, "text": " ".join(tokens), "stats": stats}

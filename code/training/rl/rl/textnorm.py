"""English text normalisation shared by rewards and dev evals.

canonicalize_numbers is copied verbatim from the eval pipeline (evaluation/run_eval.py) so number
forms match the official metrics: 25,000 = 25k = twenty-five thousand; lakh / crore expand.
norm() = fast_suite.norm (lowercase, punctuation stripped) applied after number canonicalisation;
decimal points between digits are kept.
"""
from __future__ import annotations

import re

# ---- copied from evaluation/run_eval.py (number canonicaliser) ----
_ONES = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate(
    "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
_SCALES = {"hundred": 100, "thousand": 10**3, "lakh": 10**5, "lakhs": 10**5, "lac": 10**5,
           "lacs": 10**5, "crore": 10**7, "crores": 10**7, "million": 10**6, "millions": 10**6,
           "billion": 10**9, "billions": 10**9}
_REPEAT = {"double": 2, "triple": 3}
_TOKEN_RE = re.compile(r"\d[\d,]*(?:\.\d+)?[kK]?(?![A-Za-z])|[A-Za-z]+|\s+|.", re.S)
_DIGIT_GROUPING = re.compile(r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?")


def _fmt(v):
    if isinstance(v, float) and not v.is_integer():
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return str(int(v))


def _digit_token_value(tok):
    t = tok
    mult = 1
    if t[-1] in "kK":
        mult, t = 1000, t[:-1]
    if "," in t:
        if not _DIGIT_GROUPING.fullmatch(t):
            return None
        t = t.replace(",", "")
    try:
        v = float(t) if "." in t else int(t)
    except ValueError:
        return None
    return v * mult


def _kind(w):
    if w in _REPEAT: return "repeat"
    if w in _ONES:
        v = _ONES[w]
        return "zero" if v == 0 else ("ones" if v < 10 else "teen")
    if w in _TENS: return "tens"
    if w == "hundred": return "hundred"
    if w in _SCALES: return "scale"
    return None


_CAN_FOLLOW = {
    "ones": {"hundred", "scale"},
    "teen": {"hundred", "scale"},
    "tens": {"ones", "hundred", "scale"},
    "hundred": {"ones", "teen", "tens", "scale"},
    "scale": {"ones", "teen", "tens", "scale"},
    "zero": set(),
}


def _group_value(words):
    total, current, last_scale = 0, 0, None
    for w in words:
        k = _kind(w)
        if k in ("ones", "teen", "zero"):
            current += _ONES[w]
        elif k == "tens":
            current += _TENS[w]
        elif k == "hundred":
            current = (current or 1) * 100
        elif k == "scale":
            s = _SCALES[w]
            if current == 0 and total > 0 and (last_scale is None or s > last_scale):
                total *= s
            else:
                total += (current or 1) * s
            current, last_scale = 0, s
    return total + current


def _parse_words(words):
    groups, cur, prev = [], [], None
    i = 0
    while i < len(words):
        w = words[i]
        k = _kind(w)
        if k == "repeat":
            if i + 1 < len(words) and _kind(words[i + 1]) in ("ones", "zero"):
                if cur: groups.append(cur); cur = []
                groups.append(("rep", str(_ONES[words[i + 1]]) * _REPEAT[w]))
                prev, i = None, i + 2
                continue
            break
        if cur and (prev is None or k not in _CAN_FOLLOW.get(prev, set())):
            groups.append(cur); cur = []
        cur.append(w); prev = k
        i += 1
    if cur:
        groups.append(cur)
    parts = [g[1] if isinstance(g, tuple) else _group_value(g) for g in groups]
    if len(parts) == 1 and not isinstance(groups[0], tuple):
        return parts[0]
    return "".join(p if isinstance(p, str) else str(p) for p in parts)


def canonicalize_numbers(text, convert_small=True):
    toks = _TOKEN_RE.findall(text or "")
    out, i, n = [], 0, len(toks)
    while i < n:
        t = toks[i]
        tl = t.lower()
        if t[0].isdigit():
            v = _digit_token_value(t)
            if v is None:
                out.append(t); i += 1; continue
            j = i + 1
            while j + 1 < n and toks[j].isspace() and toks[j + 1].lower() in _SCALES:
                v = v * _SCALES[toks[j + 1].lower()]
                j += 2
            out.append(_fmt(v if not isinstance(v, float) else float(v))); i = j
            continue
        if _kind(tl) is not None:
            words, j, last_word_j = [], i, i
            while j < n:
                tj = toks[j].lower()
                if _kind(tj) is not None:
                    words.append(tj); last_word_j = j; j += 1
                elif toks[j].isspace() or toks[j] == "-":
                    j += 1
                elif tj == "and" and words and _kind(words[-1]) in ("hundred", "scale") \
                        and j + 2 < n and _kind(toks[j + 2].lower()) in ("ones", "teen", "tens"):
                    j += 1
                else:
                    break
            if words and words[0] in _REPEAT and len(words) == 1:
                out.append(t); i += 1; continue
            if len(words) == 1 and not convert_small and _kind(words[0]) in ("ones", "zero"):
                out.append(t); i += 1; continue
            val = _parse_words(words)
            out.append(val if isinstance(val, str) else _fmt(val))
            i = last_word_j + 1
            continue
        out.append(t); i += 1
    return "".join(out)
# ---- end of copy ----


_KEEP_DECIMAL = re.compile(r"(?<=\d)\.(?=\d)")


def norm(text: str) -> str:
    """Eval-style normalisation: numbers canonical, lowercase, punctuation -> space (decimals kept)."""
    s = re.sub(r"</?s>", " ", text or "")
    s = canonicalize_numbers(s, convert_small=True).lower()
    s = _KEEP_DECIMAL.sub("‧", s)            # protect 2.5
    s = re.sub(r"[^\w\s'‧]", " ", s).replace("‧", ".")
    return re.sub(r"\s+", " ", s).strip()


def norm_words(text: str) -> list[str]:
    return norm(text).split()


# English negation cues (eval I3 word list) with the reward exclusions.
NEG_WORDS = {"not", "no", "never", "none", "nothing", "nobody", "neither", "nor", "without",
             "cannot", "nowhere"}


def english_negations(words: list[str]) -> int:
    """Count negation tokens in already-normalised words.

    Exclusions: '... or not' tags, 'no' used as 'number' (followed by a digit), and the set phrase
    'not set' (a label/name, e.g. 'status not set')."""
    n = 0
    for i, w in enumerate(words):
        prev = words[i - 1] if i > 0 else ""
        nxt = words[i + 1] if i + 1 < len(words) else ""
        if w.endswith("n't") or w in ("can't", "won't", "cannot"):
            n += 1
            continue
        if w not in NEG_WORDS:
            continue
        if w == "not" and prev == "or":
            continue
        if w == "not" and nxt == "set":
            continue
        if w == "no" and nxt[:1].isdigit():
            continue
        n += 1
    return n


def number_values(text: str, convert_small: bool = False) -> list[str]:
    """Canonical digit strings for every number expression in text."""
    s = canonicalize_numbers(text or "", convert_small=convert_small)
    return [m.group().rstrip(".") for m in re.finditer(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])", s)]

"""
scripts/step2_clean.py
──────────────────────
Step 2: Clean each raw transcript, deduplicate overlapping auto-caption lines,
strip timestamps / audio tags / sponsor phrases, and optionally restore
sentence-boundary punctuation (।  .  ?  !).

Writes cleaned files to transcripts/<domain>/<video_id>_clean.txt
"""

import re
import os
from pathlib import Path
from tqdm import tqdm

from utils.config_loader import load_config
from utils.text_utils import is_devanagari_text

ROOT = Path(__file__).parent.parent
TRANSCRIPTS_DIR = ROOT / "transcripts"

import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ─── Boilerplate phrases to strip ───────────────────────────────────────────
BOILERPLATE_PATTERNS = [
    # Latin transliterated boilerplate
    r"(?i)like (and|karein|karo) subscribe",
    r"(?i)channel ko subscribe",
    r"(?i)bell icon (dabayein|press karein|daba)",
    r"(?i)(comment|comments) (section|mein|karein)",
    r"(?i)notification (bell|on) karein",
    r"(?i)is video ko share karein",
    r"(?i)aaj ka topic hai",
    r"(?i)(sponsored by|today.s sponsor)",
    r"(?i)link (in|in the) (description|bio)",
    # Devanagari boilerplate
    r"चैनल को सब्सक्राइब\s*(करें|करो|कीजिए)?\s*(और|तथा)?\s*(लाइक\s*(करें|करो|कीजिए)?)?",
    r"लाइक\s*(करें|करो|कीजिए)?\s*(और|तथा)?\s*सब्सक्राइब\s*(करें|करो|कीजिए)?",
    r"सब्सक्राइब\s*(करें|करो|कीजिए)?\s*(और|तथा)?\s*लाइक\s*(करें|करो|कीजिए)?",
    r"बेल आइकन\s*(दबाएं|दबाइए|दबाओ)?",
    r"कमेंट\s*(करके|सेक्शन में|में)?\s*बताएं",
    r"शेयर\s*(करें|करो|कीजिए)",
    r"डिस्क्रिप्शन में लिंक",
]

# ─── Core Cleaner ────────────────────────────────────────────────────────────

def clean_transcript(raw_text: str) -> str:
    lines = raw_text.splitlines()
    cleaned_lines: list[str] = []
    prev_line = ""

    for line in lines:
        line = line.strip()

        # Skip VTT headers and styling cues
        if line.startswith("WEBVTT") or line.startswith("Kind:") or line.startswith("Language:"):
            continue

        # Remove VTT/SRT timestamps: 00:14, 1:23:45, 00:01:23.456 --> 00:01:26.789
        line = re.sub(r"\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:\s*-->\s*\S+)?", "", line)
        # Remove VTT alignment parameters: align:start position:0%
        line = re.sub(r"align:\S+|position:\S+", "", line)
        # Remove audio / caption tags: [Music], [संगीत], (Applause), <c> etc.
        line = re.sub(r"\[.*?\]|\(.*?\)|<[^>]+>", "", line)
        # Collapse whitespace
        line = re.sub(r"\s+", " ", line).strip()

        if not line:
            continue

        # Deduplicate consecutive overlapping auto-caption lines
        # (YouTube auto-subs often re-emit 70–80% of the previous line)
        if _overlap_ratio(line, prev_line) > 0.6:
            # Keep the longer of the two
            if len(line) > len(prev_line):
                if cleaned_lines:
                    cleaned_lines[-1] = line
                prev_line = line
            continue

        cleaned_lines.append(line)
        prev_line = line

    text = " ".join(cleaned_lines)

    # Strip boilerplate
    for pattern in BOILERPLATE_PATTERNS:
        text = re.sub(pattern, "", text)

    return re.sub(r"\s+", " ", text).strip()


def _overlap_ratio(a: str, b: str) -> float:
    """Return the fraction of words in `a` that also appear consecutively in `b`."""
    if not a or not b:
        return 0.0
    words_a = a.split()
    words_b = set(b.split())
    shared = sum(1 for w in words_a if w in words_b)
    return shared / max(len(words_a), 1)


# ─── Punctuation Restoration ──────────────────────────────────────────────────

def restore_punctuation_regex(text: str) -> str:
    """
    Heuristic Hindi punctuation restoration.
    Works on the common case where sentences end with 'है', 'हैं', 'था', 'हुआ', etc.
    Not perfect but free and fast.
    """
    # Common Hindi sentence-ending words → insert ।
    sentence_enders = r"(है|हैं|था|थी|थे|हुआ|हुई|हुए|होगा|होगी|होंगे|करें|करो|दिया|दी|दे|मिला|मिली|जाएगा|आया|आई|गया|गई|बताया|बताई|रहा|रही|रहे|चाहिए)\b"
    text = re.sub(sentence_enders + r"(?!\s*[।.?!])", r"\1।", text)

    # Question words → ? if not already punctuated
    question_starters = r"(क्या|कैसे|कहाँ|कब|कौन|क्यों|किसने|किसको|कितना|कितनी)"
    text = re.sub(r"(?<=[।.!?])\s+" + question_starters, lambda m: " " + m.group(0).strip(), text)

    return text


def restore_punctuation_api(texts: list[str], cfg: dict) -> list[str]:
    """
    Use an LLM API to restore punctuation in batches.
    Sends `cfg['llm_batch_size']` sentences per API call.
    """
    provider = cfg.get("llm_provider", "gemini")
    model = cfg.get("llm_model", "gemini-1.5-flash")
    api_key = cfg.get("llm_api_key", "")
    batch_size = cfg.get("llm_batch_size", 20)

    if not api_key:
        print("  ✗ punctuation_mode=api but llm_api_key is empty. Set TTS_API_KEY env var.")
        return texts

    results: list[str] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        prompt = (
            "Restore Hindi sentence punctuation (।, ?, !) in the following text. "
            "Return only the punctuated text, no explanations:\n\n" + " ".join(batch)
        )
        try:
            if provider == "gemini":
                import google.generativeai as genai
                genai.configure(api_key=api_key)
                m = genai.GenerativeModel(model)
                response = m.generate_content(prompt)
                results.append(response.text.strip())
            elif provider == "openai":
                from openai import OpenAI
                client = OpenAI(api_key=api_key)
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}]
                )
                results.append(response.choices[0].message.content.strip())
        except Exception as e:
            print(f"  ✗ API call failed: {e}. Falling back to raw text for this batch.")
            results.append(" ".join(batch))

    return results


# ─── Main Runner ─────────────────────────────────────────────────────────────

def run(domain: str | None = None):
    cfg = load_config()
    punct_mode = cfg.get("punctuation_mode", "regex")

    domains = [domain] if domain else [d.name for d in TRANSCRIPTS_DIR.iterdir() if d.is_dir()]

    for dom in domains:
        dom_dir = TRANSCRIPTS_DIR / dom
        if not dom_dir.exists():
            continue

        raw_files = [f for f in dom_dir.glob("*.txt") if not f.stem.endswith("_clean")]
        if not raw_files:
            print(f"  [skip] {dom}: no raw transcripts found")
            continue

        print(f"\n  Cleaning domain: {dom}  ({len(raw_files)} files)")

        target = cfg.get("language", "hi").split("-")[0]
        for raw_file in tqdm(raw_files, desc=f"    {dom}", unit="file"):
            out_path = dom_dir / f"{raw_file.stem}_clean.txt"
            raw_text = raw_file.read_text(encoding="utf-8")

            # If targeting Hindi, skip any legacy raw files that are in English
            if target == "hi" and not is_devanagari_text(raw_text):
                continue

            if out_path.exists():
                existing = out_path.read_text(encoding="utf-8", errors="ignore")
                if target == "hi" and not is_devanagari_text(existing):
                    pass  # Old file was in English, re-clean!
                else:
                    continue

            cleaned = clean_transcript(raw_text)

            if punct_mode == "regex":
                cleaned = restore_punctuation_regex(cleaned)
            elif punct_mode == "api":
                cleaned = restore_punctuation_api([cleaned], cfg)[0]
            # punct_mode == "none": leave as-is (manual captions already have ।)

            out_path.write_text(cleaned, encoding="utf-8")

        print(f"  [OK] {dom}: cleaned {len(raw_files)} files")


if __name__ == "__main__":
    run()

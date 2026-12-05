"""
scripts/step3_pack.py
─────────────────────
Step 3: Splits cleaned text into sentences, then packs consecutive sentences
from the same video into clips of 22–120 words (≈10–60 seconds in Hindi).

Reads  : transcripts/<domain>/<video_id>_clean.txt
Writes : output/packed_clips.jsonl  (intermediate; used by steps 4 & 5)
"""

import re
import json
import random
import sys
from pathlib import Path
from tqdm import tqdm

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from utils.config_loader import load_config
from utils.text_utils import is_devanagari_text

ROOT = Path(__file__).parent.parent
TRANSCRIPTS_DIR = ROOT / "transcripts"
OUTPUT_DIR = ROOT / "output"


# ─── Sentence splitter ───────────────────────────────────────────────────────

def split_long_clause(clause: str, min_words: int, max_words: int) -> list[str]:
    """Ensures no sentence exceeds max_words, even in 2+ hour long videos with sparse punctuation."""
    words = clause.split()
    if len(words) <= max_words:
        return [clause] if len(words) >= min_words else []

    # 1. Try splitting on commas or Hindi connectives
    connectives = r"(?<=[,،;])\s+|\s+(?:और|तथा|एवं|लेकिन|किंतु|परंतु|मगर|क्योंकि|इसलिए|ताकि|जिससे|कि|तो|या|अथवा|जब|तब)\s+"
    sub_parts = re.split(connectives, clause)
    if len(sub_parts) > 1:
        res = []
        for sp in sub_parts:
            sp = sp.strip()
            if sp:
                res.extend(split_long_clause(sp, min_words, max_words))
        if res:
            return res

    # 2. Hard safety fallback for continuous speech stream: slice at ~30 words on word boundary
    res = []
    chunk_size = 30
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i : i + chunk_size]).strip()
        if len(chunk.split()) >= min_words:
            res.append(chunk)
        elif res:
            res[-1] += " " + chunk
    return res


def split_sentences(text: str, min_words: int, max_words: int) -> list[str]:
    """
    Splits text on Hindi Purna Viram (।), period (.), question mark (?), exclamation (!).
    Sentences between min_words and max_words are kept.
    Run-on sentences / long clauses (> max_words) from 1-2 hour videos are safely sub-split.
    Guarantees that every sentence ends with proper punctuation.
    """
    raw_parts = re.split(r"(?<=[।.?!])\s+", text)
    valid: list[str] = []

    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        valid.extend(split_long_clause(part, min_words, max_words))

    # Guarantee sentence-final punctuation (required by Mr-Meeseks / PS rules)
    punctuated = []
    for s in valid:
        s = s.strip()
        if s and s[-1] not in {"।", ".", "?", "!"}:
            s += "।"
        punctuated.append(s)

    return punctuated


# ─── Intro & Outro Stripping ──────────────────────────────────────────────────

INTRO_PATTERNS = [
    r"(?i)^(नमस्कार|नमस्ते|हेलो|हाय|हे)\b",
    r"स्वागत है आपका",
    r"आज के इस (वीडियो|एपिसोड|सेशन) में",
    r"(?i)^(welcome|welcome back|hello everyone|hey guys|hi guys)",
    r"(?i)in this video (we will|we are going to|today we)",
    r"(?i)(chaliye|chalo) shuru karte hain",
    r"चैनल (पर|में) आपका स्वागत",
    r"आज हम बात करेंगे",
]

OUTRO_PATTERNS = [
    r"(वीडियो देखने के लिए|हमारे साथ जुड़ने के लिए)?\s*(बहुत-बहुत)?\s*(धन्यवाद|शुक्रिया)\b",
    r"मिलते हैं (अगले|अगली) (वीडियो|एपिसोड|भाग|क्लास) में",
    r"तब तक के लिए (अलविदा|जय हिंद|वंदे मातरम|अपना ख्याल रखें)",
    r"(?i)(thanks for watching|see you in the next video|take care|bye bye)",
    r"(लाइक|शेयर|सब्सक्राइब)\s*(करें|कीजिए|करना न भूलें)",
    r"कमेंट (करके|बॉक्स में|सेक्शन में)\s*(जरूर)?\s*बताएं",
    r"(?i)(don't forget to like|subscribe to my channel)",
    r"अगली वीडियो में मिलते हैं",
]

def strip_intro_outro_sentences(sentences: list[str], strip_intro: bool = True, strip_outro: bool = True) -> list[str]:
    """Strips leading intro greetings and trailing outro sign-offs from a video's sentence stream."""
    if len(sentences) <= 2:
        return sentences

    cleaned = list(sentences)
    if strip_intro:
        for _ in range(min(2, len(cleaned) - 1)):
            if any(re.search(p, cleaned[0]) for p in INTRO_PATTERNS):
                cleaned.pop(0)
            else:
                break

    if strip_outro:
        for _ in range(min(2, len(cleaned) - 1)):
            if any(re.search(p, cleaned[-1]) for p in OUTRO_PATTERNS):
                cleaned.pop(-1)
            else:
                break

    return cleaned if cleaned else sentences


# ─── Clip packer ─────────────────────────────────────────────────────────────

def pick_target_words(bins: list) -> int:
    """Sample a target word count from the configured duration distribution."""
    r, acc = random.random(), 0.0
    for lo, hi, prob in bins:
        acc += prob
        if r <= acc:
            return random.randint(lo, hi)
    return bins[-1][1]  # fallback to max of last bin


def pack_sentences(sentences: list[str], lo_w: int, hi_w: int, bins: list) -> list[str]:
    """
    Greedily packs consecutive sentences into clips.
    Rules:
      - Never split mid-sentence.
      - Never mix sentences from different videos.
      - Each clip stays within [lo_w, hi_w] words.
      - Target length is sampled from the distribution for variety.
    """
    clips: list[str] = []
    buffer: list[str] = []
    target = pick_target_words(bins)

    for s in sentences:
        curr_words = sum(len(x.split()) for x in buffer)
        s_words = len(s.split())

        # Adding this sentence would exceed the absolute maximum
        if buffer and (curr_words + s_words > hi_w):
            if curr_words >= lo_w:
                clips.append(" ".join(buffer))
                buffer = [s]
                target = pick_target_words(bins)
            else:
                # Buffer is too short to emit alone — absorb and flush
                buffer.append(s)
                clips.append(" ".join(buffer))
                buffer = []
                target = pick_target_words(bins)
            continue

        buffer.append(s)
        curr_words += s_words

        # Reached or exceeded sampled target — flush
        if curr_words >= target:
            clips.append(" ".join(buffer))
            buffer = []
            target = pick_target_words(bins)

    # Flush any remaining sentences if they meet the floor
    if buffer:
        remaining_words = sum(len(x.split()) for x in buffer)
        if remaining_words >= lo_w:
            clips.append(" ".join(buffer))
        elif clips:
            # Append short tail to previous clip if it won't overflow
            prev_wc = len(clips[-1].split())
            if prev_wc + remaining_words <= hi_w:
                clips[-1] += " " + " ".join(buffer)
            # else drop it (too short for a standalone clip)

    # Strict guarantee: only return clips strictly inside [lo_w, hi_w]
    valid_clips = [c for c in clips if lo_w <= len(c.split()) <= hi_w]
    return valid_clips


# ─── Main Runner ─────────────────────────────────────────────────────────────

def run(domain: str | None = None):
    cfg = load_config()
    random.seed(cfg.get("random_seed", 42))

    lo_w: int = cfg["clip_min_words"]
    hi_w: int = cfg["clip_max_words"]
    sent_min: int = cfg["sentence_min_words"]
    sent_max: int = cfg["sentence_max_words"]
    bins: list = [tuple(b) for b in cfg["clip_bins"]]
    wps: float = cfg["words_per_sec"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "packed_clips.jsonl"

    # If appending for a single domain, load existing rows
    existing_rows: list[dict] = []
    if domain and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            existing_rows = [json.loads(line) for line in f if line.strip()]
        # Drop existing rows for this domain so we can rebuild them
        existing_rows = [r for r in existing_rows if r["domain"] != domain]

    domains = [domain] if domain else [d.name for d in TRANSCRIPTS_DIR.iterdir() if d.is_dir()]

    seen_sentences: set[str] = set()
    new_rows: list[dict] = []

    for dom in domains:
        dom_dir = TRANSCRIPTS_DIR / dom
        if not dom_dir.exists():
            continue

        clean_files = sorted(dom_dir.glob("*_clean.txt"))
        if not clean_files:
            print(f"  [skip] {dom}: no cleaned transcripts — run step 2 first")
            continue

        print(f"\n  Packing domain: {dom}  ({len(clean_files)} files)")
        dom_clips = 0

        for cfile in tqdm(clean_files, desc=f"    {dom}", unit="file"):
            video_id = cfile.stem.replace("_clean", "")
            text = cfile.read_text(encoding="utf-8")
            target = cfg.get("language", "hi").split("-")[0]
            if target == "hi" and not is_devanagari_text(text):
                continue

            # Load video metadata if available
            meta_file = dom_dir / f"{video_id}.meta.json"
            meta = {}
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:
                    pass

            channel = meta.get("channel", "")
            title = meta.get("title", "")
            url = meta.get("url", f"https://www.youtube.com/watch?v={video_id}")

            sentences = split_sentences(text, sent_min, sent_max)
            # Strip video-level intro greetings and outro sign-offs
            if cfg.get("strip_intro_phrases", True) or cfg.get("strip_outro_phrases", True):
                sentences = strip_intro_outro_sentences(
                    sentences,
                    strip_intro=cfg.get("strip_intro_phrases", True),
                    strip_outro=cfg.get("strip_outro_phrases", True),
                )

            # Cross-video deduplication
            deduped = []
            for s in sentences:
                if s not in seen_sentences:
                    seen_sentences.add(s)
                    deduped.append(s)

            clips = pack_sentences(deduped, lo_w, hi_w, bins)
            for idx, clip in enumerate(clips):
                wc = len(clip.split())
                new_rows.append({
                    "id": f"{dom}_{video_id}_{idx:04d}",
                    "domain": dom,
                    "video_id": video_id,
                    "channel": channel,
                    "title": title,
                    "url": url,
                    "word_count": wc,
                    "est_duration_sec": round(wc / wps, 1),
                    "text": clip,
                })
                dom_clips += 1

        total_hours = sum(r["est_duration_sec"] for r in new_rows if r["domain"] == dom) / 3600
        print(f"  [OK] {dom}: {dom_clips} clips  (~{total_hours:.2f} hrs estimated)")

    all_rows = existing_rows + new_rows
    random.shuffle(all_rows)

    with open(out_path, "w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    total_hrs = sum(r["est_duration_sec"] for r in all_rows) / 3600
    print(f"\n  -- Packed corpus saved -> {out_path}")
    print(f"     Total clips : {len(all_rows)}")
    print(f"     Total hours : {total_hrs:.1f} hrs (estimated at {wps} w/s)")


if __name__ == "__main__":
    run()

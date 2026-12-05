"""
scripts/step1_download.py
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
Step 1: Reads playlist URLs from playlists/<domain>.txt files,
downloads transcripts using youtube-transcript-api (preferred)
or yt-dlp as fallback, and saves each video as:
  transcripts/<domain>/<video_id>.txt       â€” raw transcript text
  transcripts/<domain>/<video_id>.meta.json â€” {title, channel, url, video_id}
"""

import os
import json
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
PLAYLISTS_DIR = ROOT / "playlists"
TRANSCRIPTS_DIR = ROOT / "transcripts"


def get_playlist_entries(playlist_url: str) -> list[dict]:
    """
    Extract video IDs, titles, and channel names from a YouTube playlist or video URL.
    Returns list of {id, title, channel, url}.
    """
    import subprocess
    try:
        result = subprocess.run(
            ["yt-dlp", "--flat-playlist", "-J", playlist_url],
            capture_output=True, text=True, encoding="utf-8"
        )
    except FileNotFoundError:
        print(f"    [X] yt-dlp executable not found. Please install: pip install yt-dlp")
        return []

    if result.returncode != 0:
        print(f"    [X] yt-dlp failed for {playlist_url}: {result.stderr[:200]}")
        return []

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        print(f"    [X] Failed to parse yt-dlp output for {playlist_url}")
        return []

    entries = []
    # If single video, yt-dlp returns top-level object
    raw_entries = data.get("entries")
    if raw_entries is None and data.get("id"):
        raw_entries = [data]

    for entry in (raw_entries or []):
        vid_id = entry.get("id")
        if not vid_id:
            continue
        entries.append({
            "video_id": vid_id,
            "title": entry.get("title", ""),
            "channel": entry.get("channel", entry.get("uploader", "")),
            "url": f"https://www.youtube.com/watch?v={vid_id}",
            "playlist_url": playlist_url,
        })
    return entries


def fetch_transcript_api(video_id: str, language: str, trim_intro_sec: float = 0.0, trim_outro_sec: float = 0.0) -> str | None:
    """Try youtube-transcript-api first, requesting Devanagari Hindi or translating to hi."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        target = language.split("-")[0] if language else "hi"
        lang_prefs = [target, "hi", "hi-Latn"] if target == "hi" else [target]

        ytt = YouTubeTranscriptApi()
        raw_items = None

        # 1. Direct fetch with prioritized language list
        try:
            raw_items = ytt.fetch(video_id, languages=lang_prefs)
        except Exception:
            # 2. Try listing all transcripts to find a Hindi track or translate to Hindi
            try:
                tl = ytt.list(video_id)
                for t in tl:
                    if t.language_code == target or t.language_code.startswith("hi"):
                        raw_items = t.fetch()
                        break
                else:
                    if target == "hi":
                        for t in tl:
                            if t.is_translatable:
                                raw_items = t.translate("hi").fetch()
                                break
            except Exception:
                raw_items = None

        if not raw_items:
            return None

        # Normalize items into list of (start, duration, text)
        snippets = []
        for item in raw_items:
            t = getattr(item, "text", None) or (item.get("text") if isinstance(item, dict) else str(item))
            s = getattr(item, "start", 0.0) if hasattr(item, "start") else (item.get("start", 0.0) if isinstance(item, dict) else 0.0)
            d = getattr(item, "duration", 0.0) if hasattr(item, "duration") else (item.get("duration", 0.0) if isinstance(item, dict) else 0.0)
            if t:
                snippets.append((float(s), float(d), str(t)))

        if not snippets:
            return None

        total_duration = max(s + d for s, d, _ in snippets)

        # Only trim timestamps if video is sufficiently long (longer than intro + outro + 30s)
        if total_duration > (trim_intro_sec + trim_outro_sec + 30):
            intro_cutoff = trim_intro_sec
            outro_cutoff = total_duration - trim_outro_sec
            filtered = [t for s, _, t in snippets if intro_cutoff <= s <= outro_cutoff]
            if filtered:
                result_text = " ".join(filtered)
            else:
                result_text = " ".join([t for _, _, t in snippets])
        else:
            result_text = " ".join([t for _, _, t in snippets])

        # Validate script: if target is Hindi, ensure it's in Devanagari script
        if target == "hi" and not is_devanagari_text(result_text):
            return None

        return result_text
    except Exception:
        return None


def fetch_transcript_ytdlp(video_id: str, language: str = "hi", trim_intro_sec: float = 0.0, trim_outro_sec: float = 0.0) -> str | None:
    """Fallback: use yt-dlp to download subtitle/auto-caption as .vtt prioritizing Hindi Devanagari."""
    import subprocess, tempfile, re as re2

    target = language.split("-")[0] if language else "hi"
    if target == "hi":
        sub_langs = "hi,hi-orig,hi-Latn,hi-*,hi.*"
    else:
        sub_langs = f"{target},{target}-*,{target}.*"

    with tempfile.TemporaryDirectory() as tmpdir:
        url = f"https://www.youtube.com/watch?v={video_id}"
        result = subprocess.run(
            ["yt-dlp", "--write-sub", "--write-auto-sub",
             "--sub-langs", sub_langs,
             "--skip-download", "--sub-format", "vtt",
             "-o", os.path.join(tmpdir, "%(id)s.%(ext)s"), url],
            capture_output=True, text=True, encoding="utf-8"
        )
        vtt_files = list(Path(tmpdir).glob("*.vtt"))
        if not vtt_files:
            return None

        # Prioritize clean non-orig vtt (e.g., .hi.vtt over .hi-orig.vtt)
        # Because .hi.vtt has clean sentence-level cues without word karaoke tags
        selected_file = None
        for vf in vtt_files:
            if vf.name == f"{video_id}.{target}.vtt" or vf.name.endswith(f".{target}.vtt"):
                selected_file = vf
                break
        if not selected_file:
            for vf in vtt_files:
                if target in vf.name and "orig" not in vf.name:
                    selected_file = vf
                    break
        if not selected_file:
            for vf in vtt_files:
                if target in vf.name:
                    selected_file = vf
                    break
        if not selected_file:
            selected_file = vtt_files[0]

        raw = selected_file.read_text(encoding="utf-8")
        lines = raw.splitlines()

        # Parse cues with timestamps: 00:01:23.456 --> 00:01:26.789
        cue_time_pattern = re2.compile(r"(\d{2}):(\d{2}):(\d{2})(?:\.\d+)?\s*-->\s*(\d{2}):(\d{2}):(\d{2})")
        parsed_cues = []
        current_start_sec = 0.0

        for line in lines:
            line = line.strip()
            if not line or line.startswith("WEBVTT") or line.startswith("Kind:") or line.startswith("Language:"):
                continue
            m = cue_time_pattern.search(line)
            if m:
                h, mi, s = int(m.group(1)), int(m.group(2)), int(m.group(3))
                current_start_sec = h * 3600 + mi * 60 + s
                continue
            clean_line = re2.sub(r"<[^>]+>", "", line).strip()
            if clean_line:
                parsed_cues.append((current_start_sec, clean_line))

        if not parsed_cues:
            return None

        total_duration = max(c[0] for c in parsed_cues)
        if total_duration > (trim_intro_sec + trim_outro_sec + 30):
            intro_cutoff = trim_intro_sec
            outro_cutoff = total_duration - trim_outro_sec
            text_lines = [c[1] for c in parsed_cues if intro_cutoff <= c[0] <= outro_cutoff]
            if not text_lines:
                text_lines = [c[1] for c in parsed_cues]
        else:
            text_lines = [c[1] for c in parsed_cues]

        # Deduplicate consecutive lines
        deduped = []
        prev = ""
        for tl in text_lines:
            if tl != prev:
                deduped.append(tl)
                prev = tl
        
        result_text = " ".join(deduped)

        # Validate script: if target is Hindi, ensure it's in Devanagari script
        if target == "hi" and not is_devanagari_text(result_text):
            return None

        return result_text


def fetch_video_meta(video_id: str) -> dict:
    """Fetch title and channel for a video if not already known from playlist."""
    import subprocess
    result = subprocess.run(
        ["yt-dlp", "--skip-download", "--print", "%(title)s\t%(channel)s", f"https://www.youtube.com/watch?v={video_id}"],
        capture_output=True, text=True, encoding="utf-8"
    )
    if result.returncode == 0 and "\t" in result.stdout:
        parts = result.stdout.strip().split("\t", 1)
        return {"title": parts[0], "channel": parts[1] if len(parts) > 1 else ""}
    return {"title": "", "channel": ""}


def run(domain: str | None = None):
    cfg = load_config()
    language = cfg.get("language", "hi").split("-")[0]  # "hi-en" â†’ "hi"

    playlist_files = [PLAYLISTS_DIR / f"{domain}.txt"] if domain else sorted(PLAYLISTS_DIR.glob("*.txt"))

    if not playlist_files:
        print("  [X] No playlist files found in playlists/. Create <domain>.txt files with YouTube playlist URLs.")
        return

    trim_intro = float(cfg.get("trim_intro_sec", 15.0))
    trim_outro = float(cfg.get("trim_outro_sec", 20.0))

    for pfile in playlist_files:
        dom = pfile.stem
        out_dir = TRANSCRIPTS_DIR / dom
        out_dir.mkdir(parents=True, exist_ok=True)

        urls = [
            u.strip() for u in pfile.read_text(encoding="utf-8").splitlines()
            if u.strip() and not u.strip().startswith("#")
        ]
        if not urls:
            print(f"  [skip] {dom}: no URLs in {pfile.name}")
            continue

        print(f"\n  Domain: {dom}  ({len(urls)} playlist(s))")

        all_entries: list[dict] = []
        for url in urls:
            entries = get_playlist_entries(url)
            print(f"    â†³ {url[:70]}  â†’ {len(entries)} videos")
            all_entries.extend(entries)

        # Deduplicate by video_id
        seen_ids: set[str] = set()
        unique_entries: list[dict] = []
        for e in all_entries:
            if e["video_id"] not in seen_ids:
                seen_ids.add(e["video_id"])
                unique_entries.append(e)

        success = 0
        for entry in tqdm(unique_entries, desc=f"    Fetching {dom}", unit="video"):
            vid_id = entry["video_id"]
            txt_path = out_dir / f"{vid_id}.txt"
            meta_path = out_dir / f"{vid_id}.meta.json"

            # Save metadata (title, channel, url) alongside transcript
            if not meta_path.exists():
                meta = {
                    "video_id": vid_id,
                    "title": entry.get("title", ""),
                    "channel": entry.get("channel", ""),
                    "url": entry.get("url", f"https://www.youtube.com/watch?v={vid_id}"),
                    "playlist_url": entry.get("playlist_url", ""),
                    "domain": dom,
                }
                # If title/channel missing (e.g. from manual URL entry), fetch them
                if not meta["title"]:
                    fetched = fetch_video_meta(vid_id)
                    meta.update(fetched)
                meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

            if txt_path.exists():
                existing_text = txt_path.read_text(encoding="utf-8", errors="ignore")
                target = language.split("-")[0] if language else "hi"
                if target == "hi" and not is_devanagari_text(existing_text):
                    pass  # Old file was in English, re-download in Devanagari!
                else:
                    success += 1
                    continue

            transcript = fetch_transcript_api(vid_id, language, trim_intro_sec=trim_intro, trim_outro_sec=trim_outro)
            if not transcript:
                transcript = fetch_transcript_ytdlp(vid_id, language=language, trim_intro_sec=trim_intro, trim_outro_sec=trim_outro)

            if transcript:
                txt_path.write_text(transcript, encoding="utf-8")
                # Remove obsolete cleaned transcript if any so Step 2 regenerates cleanly
                clean_path = out_dir / f"{vid_id}_clean.txt"
                if clean_path.exists():
                    try:
                        clean_path.unlink()
                    except Exception:
                        pass
                success += 1
            else:
                title_preview = entry.get("title", "")[:50]
                print(f"\n    [X] No Devanagari Hindi transcript found for {vid_id} ({title_preview}) - skipped")

        print(f"  [OK] {dom}: {success}/{len(unique_entries)} transcripts saved")


if __name__ == "__main__":
    run()


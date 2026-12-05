"""Problem Statement Section 5.2 manifest dataclasses, JSONL I/O, and rule validator."""
from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import soundfile as sf
from .text.rules import text_issues


@dataclass
class SourceInfo:
    corpus: str
    source_file: str
    start: float = 0.0
    end: float = 0.0
    synthetic: bool = True
    model: str = ""
    voice: str = ""


@dataclass
class SentenceRecord:
    hi_text: str
    hi_start: float | None = None
    hi_end: float | None = None
    en_text: str = ""
    en_alt: list[str] = field(default_factory=list)


@dataclass
class WordRecord:
    w: str
    start: float
    end: float


@dataclass
class ManifestRecord:
    id: str
    audio: str
    duration: float
    speaker_id: str
    source: SourceInfo
    sentences: list[SentenceRecord]
    hi_words: list[WordRecord] = field(default_factory=list)
    translation_method: str = ""
    pipeline: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if not self.pipeline:
            d.pop("pipeline", None)
        return d


def write_jsonl(path: str | Path, records: list[dict[str, Any]] | list[ManifestRecord], append: bool = False) -> None:
    """Write records to JSONL in UTF-8 without escaping non-ASCII Devanagari."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    if append and p.exists() and p.stat().st_size:
        # A crash mid-append leaves a torn (newline-less) last line: cut it off, so the new record
        # isn't glued onto it and no corrupt line ends up in the middle of the file.
        data = p.read_bytes()
        if not data.endswith(b"\n"):
            with open(p, "r+b") as fb:
                fb.truncate(data.rfind(b"\n") + 1)
    with open(p, mode, encoding="utf-8") as f:
        for r in records:
            data = r.to_dict() if isinstance(r, ManifestRecord) else r
            f.write(json.dumps(data, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dictionaries."""
    p = Path(path)
    if not p.exists():
        return []
    with open(p, "r", encoding="utf-8-sig") as f:
        lines = f.read().splitlines()
    out: list[dict[str, Any]] = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            # A crash mid-append leaves a torn last line; drop it so resume keeps working.
            if i == len(lines) - 1:
                warnings.warn(f"{p}: dropping truncated last line")
                break
            raise
    return out


def build_record(
    rec_id: str,
    audio_rel: str,
    duration: float,
    speaker_id: str,
    hi_text: str,
    corpus: str,
    source_file: str,
    model: str,
    voice: str,
    en_text: str = "",
    en_alt: list[str] | None = None,
    translation_method: str = "",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct one manifest record conforming to PS 5.2 schema."""
    rec: dict[str, Any] = {
        "id": rec_id,
        "audio": audio_rel,
        "duration": round(float(duration), 3),
        "speaker_id": speaker_id,
        "source": {
            "corpus": corpus,
            "source_file": source_file,
            "start": 0.0,
            "end": round(float(duration), 3),
            "synthetic": True,
            "model": model,
            "voice": voice,
        },
        "sentences": [
            {
                "hi_text": hi_text,
                "hi_start": None,
                "hi_end": None,
                "en_text": en_text,
                "en_alt": list(en_alt or []),
            }
        ],
        "hi_words": [],
        "translation_method": translation_method,
    }
    if extra:
        rec["pipeline"] = extra
    return rec


def validate_record(
    rec: dict[str, Any],
    audio_root: str | Path = ".",
    stage: str = "synth",
    sample_rate: int = 24000,
    max_sec: float = 60.0,
    min_sec: float | None = None,
) -> list[str]:
    """Validate a single record against PS rules.
    
    stage='synth': alignment and translation fields may be empty.
    stage='final': alignment timestamps, word alignments, and en_text are required.
    """
    issues: list[str] = []
    rid = rec.get("id", "?")

    def bad(msg: str) -> None:
        issues.append(f"{rid}: {msg}")

    for k in ("id", "audio", "duration", "speaker_id", "source", "sentences", "hi_words", "translation_method"):
        if k not in rec:
            bad(f"missing field '{k}'")
    if issues:
        return issues

    src = rec["source"]
    for k in ("corpus", "source_file", "start", "end", "synthetic"):
        if k not in src or src[k] in (None, ""):
            if not (k in ("start", "synthetic") and src.get(k) in (0, 0.0, False)):
                bad(f"source.{k} is empty")
    if src.get("synthetic"):
        for k in ("model", "voice"):
            if not src.get(k):
                bad(f"synthetic record needs source.{k}")

    audio_root_p = Path(audio_root)
    ap = audio_root_p / rec["audio"]
    if not ap.exists():
        bad(f"audio file not found: {ap}")
    else:
        info = sf.info(str(ap))
        if info.channels != 1:
            bad(f"audio must be mono, has {info.channels} channels")
        if info.samplerate != sample_rate:
            bad(f"audio must be {sample_rate} Hz, is {info.samplerate}")
        if info.subtype != "PCM_16":
            bad(f"audio must be 16-bit PCM, is {info.subtype}")
        dur = info.frames / info.samplerate
        if abs(dur - rec["duration"]) > 0.05:
            bad(f"duration field {rec['duration']} differs from the file ({dur:.3f}s)")
        if min_sec is not None and dur < min_sec:
            bad(f"clip is {dur:.2f}s, minimum required is {min_sec:.1f}s")
        if dur > max_sec:
            bad(f"clip is {dur:.1f}s, limit is {max_sec}s")

    if not rec["sentences"]:
        bad("no sentences")
    last_sent_end = 0.0
    for s in rec["sentences"]:
        for msg in text_issues(s.get("hi_text", "")):
            bad(msg)
        if stage == "final":
            h_s = s.get("hi_start")
            h_e = s.get("hi_end")
            if h_s is None or h_e is None:
                bad("sentence timing missing (run the alignment stage)")
            else:
                if h_s < 0 or h_e < h_s:
                    bad(f"sentence timing invalid: [{h_s}, {h_e}]")
                elif h_s < last_sent_end - 0.05:
                    bad(f"sentence starts at {h_s} before previous sentence ended at {last_sent_end}")
                if rec.get("duration") and h_e > rec["duration"] + 0.05:
                    bad(f"sentence ends at {h_e} after clip duration {rec['duration']}")
                last_sent_end = h_e
            if not s.get("en_text", "").strip():
                bad("en_text missing (run the translation stage)")

    last_start, last_end = -1.0, 0.0
    for w in rec["hi_words"]:
        w_start, w_end = w.get("start", 0.0), w.get("end", 0.0)
        if w_start < 0 or w_end < w_start or w_start < last_start - 1e-6:
            bad(f"word times not ordered or negative at '{w.get('w')}'")
            break
        if w_start < last_end - 0.05:
            bad(f"word '{w.get('w')}' overlaps the previous word by more than 50 ms")
            break
        if rec["duration"] and w_end > rec["duration"] + 0.05:
            bad(f"word '{w.get('w')}' ends after the clip")
            break
        last_start, last_end = w_start, w_end

    if stage == "final" and not rec["hi_words"]:
        bad("hi_words missing (run the alignment stage)")

    return issues


def validate_manifest(
    path: str | Path,
    audio_root: str | Path = ".",
    stage: str = "synth",
    min_sec: float | None = None,
    max_sec: float = 60.0,
    **kw: Any,
) -> dict[str, Any]:
    """Validate entire manifest JSONL, checking IDs, duration bounds, and audio format."""
    recs = read_jsonl(path)
    issues: list[str] = []
    seen: set[str] = set()
    for r in recs:
        rid = r.get("id")
        if rid in seen:
            issues.append(f"{rid}: duplicate id")
        if rid:
            seen.add(rid)
        issues += validate_record(r, audio_root, stage, min_sec=min_sec, max_sec=max_sec, **kw)
    hours = sum(float(r.get("duration", 0.0)) for r in recs) / 3600.0
    if hours > 200.0:
        issues.append(f"total hours {hours:.2f} exceeds 200.0h competition ceiling")
    return {"records": len(recs), "hours": round(hours, 4), "issues": issues}

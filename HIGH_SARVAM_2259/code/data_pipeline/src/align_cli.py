"""Standalone Hindi forced aligner: 24 kHz wav + transcript -> word timings.

This is the entrypoint the organisers use at the mid-term: they hand it one
audio clip and its transcript and expect word-level timings back. It runs the
Vakyansh Wav2Vec2 CTC aligner only -- no ASR, no translation, no LLM, no
network call at inference time -- so it also satisfies the "open tools or
models only, no closed APIs for alignment" rule.

Transcript handling is shared with the dataset pipeline (`src/transcripts.py`),
so the timings produced here are the same `hi_words` the manifest ships.

Usage
-----
Single clip (JSONL on stdout):

    sarvam-align --audio clip.wav --text "मैं कल बैंक जाऊँगा।"

A directory of clips with matching transcripts:

    sarvam-align --audio clips/ --transcripts transcripts/ --out aligned.jsonl
    sarvam-align --audio clips/ --transcripts manifest.jsonl --out aligned.jsonl

Explicit rows (audio + text per line, relative to the JSONL):

    sarvam-align --jsonl pairs.jsonl --out aligned.jsonl --strict
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

log = logging.getLogger("sarvam-align")

TEXT_KEYS = ("text", "transcript", "hi_text")


def _load_aligner(args):
    import torch

    from src.aligner.vakyansh import VakyanshAligner

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    aligner = VakyanshAligner(model_id=args.model_id) if args.model_id else VakyanshAligner()
    aligner.load(device)
    log.info("aligner ready on %s (%s)", device, args.model_id or "default Vakyansh checkpoint")
    return aligner


def _text_from_row(row: dict) -> str:
    text = next((row[k] for k in TEXT_KEYS if isinstance(row.get(k), str)), None)
    if text is None and row.get("sentences"):
        text = " ".join(s.get("hi_text", "") for s in row["sentences"])
    return (text or "").strip()


def _pairs_from_jsonl(path: Path, limit: int) -> list[dict]:
    base = path.resolve().parent
    pairs = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            audio = Path(str(row.get("audio") or row.get("wav") or ""))
            if not audio.is_absolute():
                audio = base / audio
            pairs.append({"id": row.get("id") or audio.stem, "audio": audio, "text": _text_from_row(row)})
            if limit and len(pairs) >= limit:
                break
    return pairs


def _pairs_from_args(args) -> list[dict]:
    from src.transcripts import load_transcripts

    if args.jsonl:
        return _pairs_from_jsonl(args.jsonl, args.limit)

    wavs = sorted(args.audio.rglob("*.wav")) if args.audio.is_dir() else [args.audio]
    if args.limit:
        wavs = wavs[: args.limit]

    if args.transcripts:
        texts = load_transcripts(args.transcripts)
        return [
            {"id": wav.stem, "audio": wav, "text": texts.get(wav.stem, "")}
            for wav in wavs
        ]

    text = args.transcript or args.text or ""
    if args.transcript_file:
        text = args.transcript_file.read_text(encoding="utf-8")
    if len(wavs) != 1:
        raise SystemExit("--audio <dir> needs --transcripts (or use --jsonl)")
    if not text.strip():
        raise SystemExit("--audio needs --text / --transcript / --transcript-file")
    return [{"id": args.id or wavs[0].stem, "audio": wavs[0], "text": text}]


def align_pair(aligner, audio_path: Path, text: str) -> dict:
    """Align one clip. Returns a §5.2-shaped record with ``hi_words``."""
    from src.preprocessing import get_duration
    from src.schema import Transcript
    from src.transcripts import given_transcript_inputs

    duration = get_duration(audio_path)
    _, bare = given_transcript_inputs(text)
    if not bare.text.split():
        raise ValueError(f"empty transcript for {audio_path}")

    alignment = aligner.align(audio_path, Transcript(text=text.strip()))

    words = []
    for span in alignment.words:
        start = min(max(0.0, float(span.start)), duration)
        end = min(max(start, float(span.end)), duration)
        words.append({"w": span.word, "start": round(start, 2), "end": round(end, 2)})

    fallback = bool(getattr(aligner, "last_align_used_fallback", False))

    return {
        "id": audio_path.stem,
        "audio": str(audio_path),
        "duration": round(duration, 2),
        "hi_words": words,
        "n_words": len(words),
        "align_fallback": fallback,
        "align_status": alignment.status,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sarvam-align",
        description="Hindi forced word alignment from 24 kHz wav + transcript "
                    "(Vakyansh CTC; open model only, no ASR and no LLM).",
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--audio", type=Path, help="a WAV file or a directory of WAVs")
    src.add_argument("--jsonl", type=Path, help="JSONL rows with audio + text per line")
    parser.add_argument("--text", "--transcript", dest="text", help="transcript for a single --audio file")
    parser.add_argument("--transcript-file", type=Path, help="transcript file for a single --audio file")
    parser.add_argument("--transcripts", type=Path,
                        help="directory of <stem>.txt or a JSONL manifest, for --audio <dir>")
    parser.add_argument("--id", default=None, help="record id echoed into the output")
    parser.add_argument("--out", type=Path, default=None, help="output JSONL (default: stdout)")
    parser.add_argument("--limit", type=int, default=0, help="align at most N clips")
    parser.add_argument("--device", default=None, help="cpu or cuda (default: auto)")
    parser.add_argument("--model-id", default=None, help="Vakyansh model id or local directory")
    parser.add_argument("--strict", action="store_true",
                        help="exit non-zero if any clip used the uniform fallback timeline")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    pairs = _pairs_from_args(args)
    if not pairs:
        parser.error("no input rows found")

    aligner = _load_aligner(args)
    out_fh = open(args.out, "w", encoding="utf-8") if args.out else sys.stdout

    failures = 0
    fallbacks = 0
    try:
        for pair in pairs:
            if not pair["text"]:
                failures += 1
                log.error("%s: no transcript; skipped", pair["audio"])
                out_fh.write(json.dumps(
                    {"id": pair["id"], "audio": str(pair["audio"]), "error": "no transcript"},
                    ensure_ascii=False,
                ) + "\n")
                continue
            try:
                record = align_pair(aligner, pair["audio"], pair["text"])
                record["id"] = pair["id"]
                if record["align_fallback"]:
                    fallbacks += 1
                    log.warning("%s: uniform fallback timeline", pair["audio"])
                out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_fh.flush()
            except Exception as exc:  # keep batch runs alive, report at the end
                failures += 1
                log.error("%s: %s", pair["audio"], exc)
                out_fh.write(json.dumps(
                    {"id": pair["id"], "audio": str(pair["audio"]), "error": str(exc)},
                    ensure_ascii=False,
                ) + "\n")
    finally:
        if out_fh is not sys.stdout:
            out_fh.close()

    if failures:
        log.error("%d of %d clips failed", failures, len(pairs))
        return 1
    if args.strict and fallbacks:
        log.error("%d of %d clips used the uniform fallback", fallbacks, len(pairs))
        return 1
    log.info("aligned %d clip(s)%s", len(pairs), f", {fallbacks} fallback(s)" if fallbacks else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

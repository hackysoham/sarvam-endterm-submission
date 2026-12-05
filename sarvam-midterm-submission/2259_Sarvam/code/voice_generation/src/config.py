"""Configuration loader and typed dataclasses."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import warnings
from typing import Any
import yaml


@dataclass
class TextSourceConfig:
    name: str = "file"
    path: str = "data/sentences.jsonl"


@dataclass
class TTSConfig:
    name: str = "omnivoice"
    model: str = "k2-fsa/OmniVoice"
    device: str | None = None


@dataclass
class ASRConfig:
    name: str = "whisper"
    model: str = "openai/whisper-large-v3"
    language: str = "hindi"
    device: str | None = None


@dataclass
class Config:
    """Full pipeline configuration matching config.yaml specification."""

    text_source: TextSourceConfig = field(default_factory=TextSourceConfig)
    bank: str = "data/bank/bank.csv"
    tts: TTSConfig = field(default_factory=TTSConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)

    max_attempts: int = 4
    seed_base: int = 0
    cer_limit: float = 0.20
    cer_limit_no_keys: float = 0.25
    fuzzy: int = 75

    trim_speech_db: float = -22.0
    trim_margin_ms: int = 80
    rate_ratio_bounds: tuple[float, float] = (0.5, 1.8)
    min_speaker_similarity: float | None = None
    digit_chunk: int = 0

    gap_ms: int = 350
    session_sec: tuple[float, float] = (10.0, 30.0)
    max_hours: float = 200.0

    sample_rate: int = 24000
    save_rejected: bool = False  # same as config.yaml: rejected WAVs are up to ~2.9 MB each
    corpus_name: str = "synthetic-llm"
    max_clip_sec: float = 60.0


_TOP_KEYS = {f for f in Config.__dataclass_fields__}


def _num(data: dict[str, Any], key: str, default: Any, cast: type) -> Any:
    """Typed value; an empty YAML value (`key:`) means the default."""
    v = data.get(key)
    if v is None:
        return default
    try:
        return cast(v)
    except (TypeError, ValueError) as e:
        raise ValueError(f"config '{key}': expected {cast.__name__}, got {v!r}") from e


def _bool(data: dict[str, Any], key: str, default: bool) -> bool:
    v = data.get(key)
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"config '{key}': expected true/false, got {v!r}")


def _pair(data: dict[str, Any], key: str, default: tuple[float, float]) -> tuple[float, float]:
    v = data.get(key)
    if v is None:
        return default
    if isinstance(v, str):
        v = [x for x in v.replace("[", "").replace("]", "").split(",") if x.strip()]
    try:
        lo, hi = (float(x) for x in v)
    except (TypeError, ValueError) as e:
        raise ValueError(f"config '{key}': expected two numbers like [10, 30], got {v!r}") from e
    return lo, hi


def _section(data: dict[str, Any], key: str) -> Any:
    v = data.get(key)
    return {} if v is None else v  # `tts:` with nothing under it used to become the model 'None'


def load_config(path: str | Path = "config.yaml") -> Config:
    """Load configuration from a YAML file into a typed Config dataclass.

    Values are type-checked (a quoted "false" is false, "0.8" is 0.8); empty values fall back to
    defaults; unknown keys and a missing file produce a warning instead of being silently ignored.
    """
    p = Path(path)
    if not p.exists():
        warnings.warn(f"config file {p} not found; using built-in defaults")
        return Config()

    with open(p, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{p}: top level must be a mapping of settings, got {type(data).__name__}")
    unknown = sorted(set(data) - _TOP_KEYS)
    if unknown:
        warnings.warn(f"{p}: unknown config keys ignored: {', '.join(map(str, unknown))}")

    ts_data = _section(data, "text_source")
    if isinstance(ts_data, dict):
        text_source = TextSourceConfig(
            name=ts_data.get("name") or "file",
            path=ts_data.get("path") or "data/sentences.jsonl",
        )
    else:
        text_source = TextSourceConfig(path=str(ts_data))

    tts_data = _section(data, "tts")
    if isinstance(tts_data, dict):
        tts = TTSConfig(
            name=tts_data.get("name") or "omnivoice",
            model=tts_data.get("model") or "k2-fsa/OmniVoice",
            device=tts_data.get("device"),
        )
    else:
        tts = TTSConfig(model=str(tts_data))

    asr_data = _section(data, "asr")
    if isinstance(asr_data, dict):
        asr = ASRConfig(
            name=asr_data.get("name") or "whisper",
            model=asr_data.get("model") or "openai/whisper-large-v3",
            language=asr_data.get("language") or "hindi",
            device=asr_data.get("device"),
        )
    else:
        asr = ASRConfig(model=str(asr_data))

    return Config(
        text_source=text_source,
        bank=str(data.get("bank") or "data/bank/bank.csv"),
        tts=tts,
        asr=asr,
        max_attempts=_num(data, "max_attempts", 4, int),
        seed_base=_num(data, "seed_base", 0, int),
        cer_limit=_num(data, "cer_limit", 0.20, float),
        cer_limit_no_keys=_num(data, "cer_limit_no_keys", 0.25, float),
        fuzzy=_num(data, "fuzzy", 75, int),
        trim_speech_db=_num(data, "trim_speech_db", -22.0, float),
        trim_margin_ms=_num(data, "trim_margin_ms", 80, int),
        rate_ratio_bounds=_pair(data, "rate_ratio_bounds", (0.5, 1.8)),
        min_speaker_similarity=_num(data, "min_speaker_similarity", None, float),
        digit_chunk=_num(data, "digit_chunk", 0, int),
        gap_ms=_num(data, "gap_ms", 350, int),
        session_sec=_pair(data, "session_sec", (10.0, 30.0)),
        max_hours=_num(data, "max_hours", 200.0, float),
        sample_rate=_num(data, "sample_rate", 24000, int),
        save_rejected=_bool(data, "save_rejected", False),
        corpus_name=str(data.get("corpus_name") or "synthetic-llm"),
        max_clip_sec=_num(data, "max_clip_sec", 60.0, float),
    )

"""Environment and credential loading without exposing secret values."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values


@dataclass(frozen=True)
class Tokens:
    text: str
    audio: str

    def __repr__(self) -> str:
        return "Tokens(text=<hidden>, audio=<hidden>)"


def find_env_file(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Environment file not found: {path}")
        return path
    candidates = [Path.cwd(), *Path.cwd().parents]
    for directory in candidates[:4]:
        candidate = directory / ".env"
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "No .env found. Pass --env-file or create one from .env.example."
    )


def load_tokens(path: str | Path) -> Tokens:
    values = dotenv_values(str(path))
    token_text = (values.get("HF_TOKEN1") or "").strip()
    token_audio = (values.get("HF_TOKEN2") or "").strip()
    if not token_text or not token_audio:
        raise ValueError(
            f"{path} must define HF_TOKEN1 (text read) and HF_TOKEN2 (audio write)."
        )
    return Tokens(text=token_text, audio=token_audio)


def env_value(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value.strip() if value and value.strip() else default

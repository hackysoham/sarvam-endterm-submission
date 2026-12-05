"""Reference dataclass, bank CSV reading and writing."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

BANK_COLUMNS = [
    "id",
    "speaker",
    "file",
    "text",
    "text_source",
    "language",
    "gender",
    "native_language",
    "state",
    "district",
    "source",
    "consent",
    "duration",
    "notes",
]


@dataclass
class Reference:
    """A single reference voice clip for TTS cloning."""

    id: str
    file: str
    text: str
    speaker: str = ""
    text_source: str = "manual"  # manual | auto | dataset
    language: str = "hi"
    gender: str = ""
    native_language: str = ""
    state: str = ""
    district: str = ""
    source: str = ""
    consent: str = ""
    duration: float = 0.0
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.speaker:
            self.speaker = self.id.split("_")[0]

    @property
    def wav(self) -> str:
        """Alias for file path to maintain compatibility with existing tests."""
        return self.file


def _resolve(file_path: str, bank_dir: Path) -> str:
    """Locate a bank clip. The bank's own folder is searched before the current directory, so a
    stale file elsewhere can't shadow it; paths written relative to another folder (e.g.
    'data/bank/wavs/x.wav', written by an older build-bank) are found by their tail under the bank folder."""
    # Normalize backslashes to forward slashes for cross-platform POSIX (Linux/Colab) compatibility
    normalized = str(file_path).replace("\\", "/")
    p = Path(normalized)
    if p.is_absolute() and p.exists():
        return str(p)
    if not p.is_absolute():
        for base in (bank_dir, bank_dir.parent, Path.cwd()):
            candidate = base / p
            if candidate.exists():
                return str(candidate)
    parts = p.parts
    for k in range(1, len(parts)):
        candidate = bank_dir.joinpath(*parts[k:])
        if candidate.exists():
            return str(candidate)
    return str(p)


def _portable(file_path: str, bank_dir: Path) -> str:
    """Path to store in bank.csv: relative to the CSV's folder with forward slashes when the clip
    lives under it (so the bank works from any cwd and on Linux/Colab), else unchanged."""
    try:
        return Path(file_path).resolve().relative_to(bank_dir.resolve()).as_posix()
    except (ValueError, OSError):
        return str(file_path)


def load_bank(bank_path: str | Path) -> list[Reference]:
    """Load a reference bank CSV, supporting modern and legacy formats."""
    bank_path = Path(bank_path)
    if not bank_path.exists():
        raise FileNotFoundError(f"Reference bank CSV not found: {bank_path}")
    refs: list[Reference] = []
    with open(bank_path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        seen_ids: set[str] = set()
        for line_no, row in enumerate(reader, 2):
            raw_file = (row.get("file") or row.get("wav") or "").strip()
            if not raw_file:
                raise ValueError(f"{bank_path}:{line_no}: empty 'file' column")
            resolved_file = _resolve(raw_file, bank_path.parent)
            rid = row.get("id") or Path(raw_file.replace("\\", "/")).stem
            if rid in seen_ids:
                raise ValueError(f"{bank_path}:{line_no}: duplicate reference id '{rid}'")
            seen_ids.add(rid)
            raw_dur = (row.get("duration") or "").strip()
            try:
                duration = float(raw_dur) if raw_dur else 0.0
            except ValueError:
                raise ValueError(f"{bank_path}:{line_no}: duration must be seconds as a number, got {raw_dur!r}") from None
            speaker = row.get("speaker") or row.get("speaker_id") or rid.split("_")[0]
            refs.append(
                Reference(
                    id=rid,
                    speaker=speaker,
                    file=resolved_file,
                    text=row.get("text", "").strip(),
                    text_source=row.get("text_source", "dataset") or "dataset",
                    language=row.get("language") or "hi",
                    gender=row.get("gender", "") or "",
                    native_language=row.get("native_language", "") or "",
                    state=row.get("state", "") or "",
                    district=row.get("district", "") or "",
                    source=row.get("source", "") or "",
                    consent=row.get("consent", "") or "",
                    duration=duration,
                    notes=row.get("notes", "") or "",
                    extra={"raw_file": raw_file},
                )
            )
    if not refs:
        raise ValueError(f"Reference bank {bank_path} is empty")
    return refs


def save_bank(bank_path: str | Path, refs: list[Reference]) -> None:
    """Save a list of references to bank CSV."""
    bank_path = Path(bank_path)
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for ref in refs:
        # Keep the path exactly as it was written in the CSV when unchanged; otherwise store it portably
        raw = (ref.extra or {}).get("raw_file")
        if raw and _resolve(raw, bank_path.parent) == ref.file:
            file_col = raw
        else:
            file_col = _portable(ref.file, bank_path.parent)
        rows.append({
            "id": ref.id,
            "speaker": ref.speaker,
            "file": file_col,
            "text": ref.text,
            "text_source": ref.text_source,
            "language": ref.language,
            "gender": ref.gender,
            "native_language": ref.native_language,
            "state": ref.state,
            "district": ref.district,
            "source": ref.source,
            "consent": ref.consent,
            "duration": ref.duration,
            "notes": ref.notes,
        })
    with open(bank_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BANK_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def append_to_bank(bank_path: str | Path, ref: Reference) -> None:
    """Append or replace a reference by id in bank CSV."""
    bank_path = Path(bank_path)
    existing: list[Reference] = []
    if bank_path.exists():
        try:
            existing = load_bank(bank_path)
        except ValueError:
            existing = []
    # Replace if id already exists
    replaced = False
    for i, item in enumerate(existing):
        if item.id == ref.id:
            existing[i] = ref
            replaced = True
            break
    if not replaced:
        existing.append(ref)
    save_bank(bank_path, existing)

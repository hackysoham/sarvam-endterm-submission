"""Shared fixtures and fake models for fast unit tests without network downloads."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from meeseks.voices.bank import Reference
from meeseks.text.sources.base import Sentence


class FakeSynth:
    """Stands in for OmniVoice: generates a synthetic sine tone and logs calls."""
    name = "fake"
    model_name = "sine"

    def __init__(self):
        self.calls: list[dict] = []
        self.precached: list[str] = []

    def precache_prompts(self, refs) -> int:
        for r in refs:
            self.precached.append(getattr(r, "id", str(r)))
        return len(self.precached)

    def synthesize(self, text: str, ref_wav: str, ref_text: str, seed: int = 0) -> np.ndarray:
        self.calls.append({"text": text, "ref": ref_wav, "seed": seed})
        t = np.arange(int(24000 * 1.5)) / 24000
        return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    def info(self) -> dict:
        return {"model": "sine"}


class FakeASR:
    """Stands in for Whisper: echoes intended text unless programmed to garble."""
    name = "fake"
    model_name = "echo"

    def __init__(self, synth: FakeSynth, garble_first: tuple = (), always_garble: tuple = ()):
        self.synth = synth
        self.garble_first = set(garble_first)
        self.always_garble = set(always_garble)
        self.seen: dict[str, int] = {}

    def transcribe(self, y: np.ndarray, sr: int = 24000) -> str:
        text = self.synth.calls[-1]["text"]
        n = self.seen[text] = self.seen.get(text, 0) + 1
        if text in self.always_garble or (text in self.garble_first and n == 1):
            return "कुछ और बात"
        return text

    def transcribe_batch(self, ys: list[np.ndarray], sr: int = 24000, batch_size: int = 8) -> list[str]:
        return [self.transcribe(y, sr=sr) for y in ys]


@pytest.fixture
def synth() -> FakeSynth:
    return FakeSynth()


@pytest.fixture
def refs(tmp_path: Path) -> list[Reference]:
    out: list[Reference] = []
    import soundfile as sf
    dummy_wav = tmp_path / "dummy.wav"
    sf.write(str(dummy_wav), np.zeros(24000 * 5, dtype=np.float32), 24000, subtype="PCM_16")

    meta = [
        ("lah001", "Marathi", "F", "Maharashtra"),
        ("lah002", "Bengali", "M", "West Bengal"),
        ("lah003", "Tamil", "F", "Tamil Nadu"),
        ("lah004", "Marathi", "M", "Maharashtra"),
    ]
    for i, (spk, lang, g, st) in enumerate(meta):
        out.append(
            Reference(
                id=f"{spk}_1",
                speaker=spk,
                file=str(dummy_wav),
                text="यह संदर्भ वाक्य है।",
                native_language=lang,
                gender=g,
                state=st,
                consent="CC-BY-4.0",
                duration=5.0,
            )
        )
    return out


@pytest.fixture
def sentences() -> list[Sentence]:
    return [
        Sentence(
            id="S1",
            text="मैंने पाँच लाख नहीं, तीन लाख रुपये जमा किए।",
            keys=["पाँच लाख", "तीन लाख", "नहीं"],
            category="amount",
            corpus="test",
        ),
        Sentence(
            id="S2",
            text="मेरा नंबर नौ आठ सात छह पाँच चार तीन दो एक शून्य है।",
            keys=["9876543210"],
            category="digits",
            corpus="test",
        ),
        Sentence(
            id="S3",
            text="कल की मीटिंग में प्रोजेक्ट की डेडलाइन पर बात होगी।",
            keys=["मीटिंग|meeting", "प्रोजेक्ट|project"],
            category="codemix",
            corpus="test",
        ),
        Sentence(
            id="S4",
            text="यह एक साधारण वाक्य है।",
            keys=[],
            category="plain",
            corpus="test",
        ),
    ]

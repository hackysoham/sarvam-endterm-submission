"""Unit tests for reference voices, bank I/O, Lahaja builder, and assignment."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import soundfile as sf

from meeseks.config import Config
from meeseks.voices.assign import assign_voices
from meeseks.voices.bank import Reference, append_to_bank, load_bank, save_bank
from meeseks.voices.build import (
    build_bank_from_dataset,
    clean_transcript,
    qualifies_for_bank,
    select_lahaja_bank,
)
from meeseks.voices.prepare import prepare_reference


class AutoASR:
    def transcribe(self, y: np.ndarray, sr: int = 24000) -> str:
        return "यह एक नमूना वाक्य है।"


def test_reference_dataclass():
    ref = Reference(id="lah001_1", file="ref.wav", text="परीक्षण")
    assert ref.speaker == "lah001"
    assert ref.wav == "ref.wav"


def test_bank_round_trip(tmp_path: Path):
    bank_csv = tmp_path / "bank.csv"
    ref = Reference(
        id="spk_01",
        speaker="spk",
        file="audio.wav",
        text="परीक्षण वाक्य।",
        gender="F",
        native_language="Hindi",
        state="Delhi",
        consent="CC-BY-4.0",
        duration=5.5,
    )
    save_bank(bank_csv, [ref])
    loaded = load_bank(bank_csv)
    assert len(loaded) == 1
    assert loaded[0].id == "spk_01"
    assert loaded[0].speaker == "spk"
    assert loaded[0].consent == "CC-BY-4.0"

    # Append / update
    ref2 = Reference(id="spk_02", speaker="spk2", file="audio2.wav", text="दूसरा वाक्य।", consent="CC-BY-4.0")
    append_to_bank(bank_csv, ref2)
    assert len(load_bank(bank_csv)) == 2


def test_legacy_lahaja_bank_format_loads(tmp_path: Path):
    (tmp_path / "ref").mkdir()
    sf.write(str(tmp_path / "ref" / "spk01.wav"), np.zeros(24000, dtype="float32"), 24000)
    csvp = tmp_path / "ref" / "refs.csv"
    csvp.write_text(
        "file,text,speaker_id,gender,age,native_language,state,district,duration,est_snr_db\n"
        "ref/spk01.wav,नमस्ते दोस्तों,111,Female,18-30,Marathi,Maharashtra,Yavatmal,6.2,20\n",
        encoding="utf-8",
    )
    loaded = load_bank(csvp)
    assert loaded[0].id == "spk01" and loaded[0].native_language == "Marathi"
    assert loaded[0].wav.endswith("spk01.wav")


def test_prepare_reference(tmp_path: Path):
    cfg = Config()
    src_wav = tmp_path / "sample.wav"
    t = np.arange(24000 * 5) / 24000
    y = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    sf.write(str(src_wav), y, 24000, subtype="PCM_16")

    # Missing consent should fail
    with pytest.raises(ValueError, match="Consent is required"):
        prepare_reference(src_wav, tmp_path / "refs", "ref1", "नमस्ते।", cfg, consent="")

    # Auto transcript
    ref = prepare_reference(src_wav, tmp_path / "refs", "ref2", "", cfg, asr=AutoASR(), consent="self")
    assert ref.text_source == "auto"
    assert "auto-generated" in ref.notes

    # Too short audio
    short_wav = tmp_path / "short.wav"
    t_short = np.arange(24000 * 1) / 24000
    y_short = (0.3 * np.sin(2 * np.pi * 220 * t_short)).astype(np.float32)
    sf.write(str(short_wav), y_short, 24000, subtype="PCM_16")
    with pytest.raises(ValueError, match="needs at least"):
        prepare_reference(short_wav, tmp_path / "refs", "ref3", "कुछ शब्द", cfg, consent="self")


def test_lahaja_qualification_and_selection():
    # Transcript cleaning
    assert clean_transcript("यह [noise] एक [laughter] बात है") == "यह एक बात है"

    # Qualification checks
    good_row = {
        "scenario": "extempore",
        "duration": 6.5,
        "verbatim": "यह एक सही बात है [laughter]",
        "text": "यह एक सही बात है",
        "sp_id": "sp1",
        "gender": "Female",
        "native_state": "Maharashtra",
    }
    ok, text = qualifies_for_bank(good_row)
    assert ok is True
    assert text == "यह एक सही बात है"

    # Bad rows: not extempore, digits, Latin letters
    assert qualifies_for_bank({**good_row, "scenario": "read"})[0] is False
    assert qualifies_for_bank({**good_row, "duration": 3.0})[0] is False
    assert qualifies_for_bank({**good_row, "verbatim": "खाते में 100 रुपये"})[0] is False
    assert qualifies_for_bank({**good_row, "verbatim": "OTP code"})[0] is False

    # Selection over mock dataset
    records = []
    states = ["Bihar", "Maharashtra", "Uttar Pradesh"]
    for i in range(12):
        spk = f"spk_{i:03d}"
        g = "Female" if i % 2 == 0 else "Male"
        st = states[i % 3]
        records.append({
            "scenario": "extempore",
            "duration": 7.0,
            "verbatim": f"यह वक्ता का वाक्य है।",
            "text": f"यह वक्ता का वाक्य है।",
            "sp_id": spk,
            "gender": g,
            "native_state": st,
            "native_language": "Hindi",
        })

    selected = select_lahaja_bank(records, target_speakers=6, clips_per_speaker=1)
    assert len(selected) == 6
    chosen_spks = {item["sp_id"] for item in selected}
    assert len(chosen_spks) == 6


def test_assignment_is_deterministic_balanced_and_unique(sentences, refs):
    a = assign_voices(sentences * 3, refs, per_sentence=2, seed=1)
    b = assign_voices(sentences * 3, refs, per_sentence=2, seed=1)
    assert [(s.id, v.id) for s, v in a] == [(s.id, v.id) for s, v in b]
    for i in range(0, len(a), 2):
        assert a[i][1].id != a[i + 1][1].id
    langs = [v.native_language for _, v in assign_voices(sentences * 6, refs, balance_by="native_language", seed=1)]
    assert {langs.count(l) for l in ("Bengali", "Tamil")} == {langs.count("Bengali")}

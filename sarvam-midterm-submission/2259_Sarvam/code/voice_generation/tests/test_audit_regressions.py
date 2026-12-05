"""Regression tests for pipeline, generation, voice-bank, config and CLI bugs found in the audit."""
from __future__ import annotations

import json
import random
import threading
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from conftest import FakeASR
from meeseks.audio.checks import check_speaking_rate, trim_silence_and_tails
from meeseks.audio.compose import compose_sessions
from meeseks.cli import main as cli_main
from meeseks.config import Config, load_config
from meeseks.schema import read_jsonl, validate_record, write_jsonl
from meeseks.synth import run_synthesis
from meeseks.text.rules import text_issues
from meeseks.text.sources.file import FileTextSource
from meeseks.text_generation.engine.runner import generate_corpus, generate_single_sample
from meeseks.text_generation.numbers.engine import hindi_num2words
from meeseks.voices.bank import Reference, append_to_bank, load_bank, save_bank
from meeseks.voices.prepare import prepare_reference

SR = 24000


# --- manifests & resume ---------------------------------------------------------------------

def test_read_jsonl_survives_a_torn_last_line_and_append_starts_a_new_line(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text('{"id": "a"}\n{"id": "b', encoding="utf-8")  # crash mid-write
    with pytest.warns(UserWarning):
        assert [r["id"] for r in read_jsonl(p)] == ["a"]
    write_jsonl(p, [{"id": "c"}], append=True)
    # the fragment is cut off, so the file is fully valid again
    assert [r["id"] for r in read_jsonl(p)] == ["a", "c"]
    assert p.read_text(encoding="utf-8") == '{"id": "a"}\n{"id": "c"}\n'


def test_failed_pairs_are_not_regenerated_on_rerun(tmp_path, synth, refs, sentences):
    cfg = Config(max_attempts=2)
    always_bad = [sentences[0].text]
    s1 = run_synthesis(cfg, sentences, refs, synth, FakeASR(synth, always_garble=always_bad), tmp_path, progress=None)
    calls = len(synth.calls)
    s2 = run_synthesis(cfg, sentences, refs, synth, FakeASR(synth, always_garble=always_bad), tmp_path, progress=None)
    assert s1["failed"] == 1 and s2["skipped_failed"] == 1 and len(synth.calls) == calls
    assert len(read_jsonl(tmp_path / "failed.jsonl")) == 1  # no duplicate row
    s3 = run_synthesis(cfg, sentences, refs, synth, FakeASR(synth, always_garble=always_bad), tmp_path,
                       progress=None, retry_failed=True)
    assert s3["attempts"] == 2 and len(read_jsonl(tmp_path / "failed.jsonl")) == 1


def test_attempt_log_is_flushed_when_the_run_crashes(tmp_path, synth, refs, sentences):
    class Boom(FakeASR):
        def transcribe(self, y, sr=24000):
            if len(self.synth.calls) == 3:
                raise KeyboardInterrupt
            return super().transcribe(y, sr)
    with pytest.raises(KeyboardInterrupt):
        run_synthesis(Config(), sentences, refs, synth, Boom(synth), tmp_path, progress=None)
    assert len(read_jsonl(tmp_path / "attempts.jsonl")) == 2  # both completed attempts were saved


def test_limit_zero_means_zero_pairs(tmp_path, synth, refs, sentences):
    assert run_synthesis(Config(), sentences, refs, synth, FakeASR(synth), tmp_path, limit=0, progress=None)["pairs"] == 0


# --- session packing ------------------------------------------------------------------------

def _clips(durs, speaker="sp"):
    return [{"id": f"c{i}", "speaker_id": speaker, "duration": round(d, 3), "hi_text": "वाक्य।",
             "y": np.zeros(int(round(d * SR)), dtype=np.float32), "source": {"voice": f"{speaker}_1"}}
            for i, d in enumerate(durs)]


def test_short_clip_before_long_ones_is_not_left_as_a_runt(tmp_path):
    recs = compose_sessions(_clips([5.0, 28.0, 28.0]), tmp_path, min_sec=10, max_sec=30, hard_max_sec=60)
    assert all(r["duration"] >= 10 for r in recs[:-1])


def test_sessions_never_exceed_hard_max_from_rounding(tmp_path):
    clips = [{"id": f"c{i}", "speaker_id": "s", "duration": round(n / SR, 3), "hi_text": "x।",
              "y": np.zeros(n, dtype=np.float32)} for i, n in enumerate([50 * SR + 11, 5 * SR + 11, int(4.3 * SR) + 11])]
    for r in compose_sessions(clips, tmp_path, min_sec=10, max_sec=30, hard_max_sec=60):
        assert sf.info(str(tmp_path / Path(r["audio"]).name)).frames <= 60 * SR


def test_random_packings_respect_limits_and_timestamps(tmp_path):
    rng = random.Random(0)
    for trial in range(150):
        durs = [rng.uniform(1.0, 25.0) for _ in range(rng.randint(1, 12))]
        recs = compose_sessions(_clips(durs, f"s{trial}"), tmp_path, min_sec=10, max_sec=30, hard_max_sec=60)
        assert sum(len(r["sentences"]) for r in recs) == len(durs)
        for r in recs:
            assert r["duration"] <= 60.0
            ends = [s["hi_end"] for s in r["sentences"]]
            assert ends == sorted(ends) and abs(ends[-1] - r["duration"]) < 0.002


def test_shard_tag_keeps_session_ids_unique(tmp_path):
    a = compose_sessions(_clips([12.0]), tmp_path / "a", id_tag="s1of2")
    b = compose_sessions(_clips([12.0]), tmp_path / "b", id_tag="s2of2")
    assert a[0]["id"] != b[0]["id"]


def test_compose_without_speaker_or_voice_does_not_crash(tmp_path):
    clip = {"id": "x", "duration": 1.0, "hi_text": "x।", "y": np.zeros(SR, dtype=np.float32), "source": {"voice": None}}
    assert compose_sessions([clip], tmp_path)[0]["speaker_id"] == "unknown"


# --- audio checks ---------------------------------------------------------------------------

def test_trim_handles_stereo_int16_and_tiny_max_sec():
    t = np.linspace(0, 2, 2 * SR, endpoint=False)
    speech = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    assert trim_silence_and_tails(np.stack([speech, speech], axis=1)).ndim == 1        # (N, 2)
    assert trim_silence_and_tails(np.stack([speech, speech])).ndim == 1                # (2, N)
    assert trim_silence_and_tails((speech * 32767).astype(np.int16)).dtype.kind == "f"
    assert len(trim_silence_and_tails(speech, max_sec=0.1)) <= int(0.1 * SR) + int(0.15 * SR)


def test_rate_ratio_exactly_at_the_bound_passes():
    ok, ratio, _ = check_speaking_rate("अ" * 20, 2.0, "अ" * 20, 1.0, bounds=(0.5, 1.8))
    assert ratio == pytest.approx(0.5) and ok


# --- text generation ------------------------------------------------------------------------

def test_resume_after_out_of_order_crash_gives_unique_ids(tmp_path):
    random.seed(3)
    out = tmp_path / "s.jsonl"
    generate_corpus(out, num_samples=40, max_workers=4)
    lines = out.read_text(encoding="utf-8").splitlines()
    # keep a non-contiguous subset, as an interrupted parallel run leaves, plus a torn line
    out.write_text("\n".join(lines[::2]) + '\n{"id": "SYNTH_9', encoding="utf-8")
    generate_corpus(out, num_samples=40, max_workers=4)
    recs = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    ids = [r["id"] for r in recs]
    assert len(ids) == 40 and len(set(ids)) == 40


def test_keys_are_whole_phrases_spoken_in_the_text():
    random.seed(7)
    for i in range(3000):
        rec = generate_single_sample(i, tier="standard" if i % 5 < 3 else "long", seen_hashes=set(), hash_lock=threading.Lock())
        for k in rec["keys"]:
            assert k in rec["text"]
        # 'तीस लाख रुपये' only inside 'छत्तीस लाख रुपये' must not be a key
        for k in rec["keys"]:
            assert ("छ" + k) not in rec["text"] or k in rec["text"].replace("छ" + k, "")


def test_hindi_num2words_rejects_negative():
    with pytest.raises(ValueError):
        hindi_num2words(-1)


def test_strict_mode_stops_after_fatal_api_error(tmp_path, monkeypatch):
    calls = {"n": 0}

    class Client:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    calls["n"] += 1
                    raise RuntimeError("Error code: 404 model unavailable")

    import meeseks.text_generation.engine.runner as R

    class Pool(R.KeyPool):
        def __init__(self, *a, **k):
            self.clients, self.current_idx, self.lock = [Client()], 0, threading.Lock()

    monkeypatch.setattr(R, "KeyPool", Pool)
    with pytest.raises(RuntimeError):
        R.generate_corpus(tmp_path / "x.jsonl", num_samples=500, max_workers=2, api_key="k", strict_llm=True)
    assert calls["n"] < 50


# --- voice bank & prep ----------------------------------------------------------------------

def test_bank_prefers_its_own_folder_and_survives_moves(tmp_path, monkeypatch):
    bank = tmp_path / "proj" / "bank"
    (bank / "wavs").mkdir(parents=True)
    sf.write(str(bank / "wavs" / "a_1.wav"), np.zeros(SR, dtype=np.float32), SR)
    save_bank(bank / "bank.csv", [Reference(id="a_1", file=str(bank / "wavs" / "a_1.wav"), text="t")])
    assert "wavs/a_1.wav" in (bank / "bank.csv").read_text(encoding="utf-8")       # portable path
    # a stale copy in the current directory must not win
    (tmp_path / "wavs").mkdir()
    (tmp_path / "wavs" / "a_1.wav").write_bytes(b"STALE")
    monkeypatch.chdir(tmp_path)
    assert Path(load_bank(bank / "bank.csv")[0].file).read_bytes() != b"STALE"
    # appending keeps the existing row's path as written
    append_to_bank(bank / "bank.csv", Reference(id="b_1", file=str(bank / "wavs" / "a_1.wav"), text="t"))
    assert (bank / "bank.csv").read_text(encoding="utf-8").count("wavs/a_1.wav") == 2


def test_bank_rejects_bad_rows_with_line_numbers(tmp_path):
    p = tmp_path / "b.csv"
    p.write_text("id,file,text,duration\na_1,x.wav,t,8.3s\n", encoding="utf-8")
    with pytest.raises(ValueError, match="b.csv:2"):
        load_bank(p)
    p.write_text("id,file,text\na_1,x.wav,t\na_1,y.wav,t\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_bank(p)


def test_prepare_reference_accepts_speaker_and_extra_metadata(tmp_path):
    wav = tmp_path / "rec.wav"
    t = np.linspace(0, 6, 6 * SR, endpoint=False)
    sf.write(str(wav), (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), SR)
    ref = prepare_reference(wav, tmp_path / "out", "x_1", "नमस्ते।", consent="yes", trim=False, loudnorm=False,
                            speaker="SPK", notes="hi", age="30")
    assert ref.speaker == "SPK" and "hi" in ref.notes and ref.extra["age"] == "30"


# --- config ---------------------------------------------------------------------------------

def test_config_parses_types_and_empty_sections(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text('tts:\nasr:\nsave_rejected: "false"\nmin_speaker_similarity: "0.8"\nsession_sec: "10,30"\nmax_attempts:\n',
                 encoding="utf-8")
    c = load_config(p)
    assert c.tts.model == "k2-fsa/OmniVoice" and c.asr.model == "openai/whisper-large-v3"
    assert c.save_rejected is False and c.min_speaker_similarity == 0.8
    assert c.session_sec == (10.0, 30.0) and c.max_attempts == 4


def test_config_warns_on_unknown_keys_and_missing_file(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("max_attempt: 9\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="max_attempt"):
        load_config(p)
    with pytest.warns(UserWarning, match="not found"):
        assert load_config(tmp_path / "nope.yaml").save_rejected is False


# --- loaders, rules, CLI --------------------------------------------------------------------

def test_jsonl_and_csv_loaders_tolerate_odd_keys(tmp_path):
    j = tmp_path / "s.jsonl"
    j.write_text('{"id":"a","text":"क।","keys":null}\n{"id":"b","text":null,"keys":[1234,["x"]]}\n', encoding="utf-8")
    a, b = FileTextSource(j).sentences()
    assert a.keys == [] and b.text == "" and b.keys == ["1234", "x"]
    c = tmp_path / "s.csv"
    c.write_text('id,text,keys\n1,क।,"1,50,000 रुपये, राम"\n2,ख।\n', encoding="utf-8")
    r1, r2 = FileTextSource(c).sentences()
    assert r1.keys == ["1,50,000 रुपये", "राम"] and r2.keys == []


def test_fullwidth_latin_is_caught():
    assert any("Latin" in i for i in text_issues("नमस्ते Ｉ है।"))


def test_cli_help_and_validate_exit_codes(tmp_path, capsys):
    for cmd in (["generate-text", "--help"], ["run", "--help"]):
        with pytest.raises(SystemExit) as e:
            cli_main(cmd)
        assert e.value.code == 0
    assert cli_main(["validate", "--manifest", str(tmp_path / "missing.jsonl")]) == 1
    (tmp_path / "empty.jsonl").write_text("", encoding="utf-8")
    assert cli_main(["validate", "--manifest", str(tmp_path / "empty.jsonl")]) == 1

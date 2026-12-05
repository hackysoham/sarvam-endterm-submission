import numpy as np
import soundfile as sf

from src.metrics import clip_metrics, compute_all, timing_metrics, wer_cer


def _record(**kw):
    rec = {
        "id": "c1", "duration": 4.0, "translation_method": "nmt+llm",
        "source": {"corpus": "t", "synthetic": True},
        "sentences": [{"hi_text": "यह एक परीक्षा है।", "en_text": "This is a test.", "en_alt": ["It is a test."]}],
        "hi_words": [{"w": "यह", "start": 0.3, "end": 0.7}, {"w": "एक", "start": 0.8, "end": 1.1},
                     {"w": "परीक्षा", "start": 1.5, "end": 2.2}, {"w": "है", "start": 2.3, "end": 2.6}],
    }
    rec.update(kw)
    return rec


def _wav(tmp_path, amp=0.3):
    t = np.arange(96000) / 24000
    p = tmp_path / "c1.wav"
    sf.write(p, (amp * np.sin(2 * np.pi * 220 * t)).astype("float32"), 24000, subtype="PCM_16")
    return p


def test_wer_cer_exact_and_errors():
    assert wer_cer("यह एक परीक्षा है", "यह एक परीक्षा है।") == (0.0, 0.0)
    wer, _ = wer_cer("यह एक परीक्षा है", "यह परीक्षा है")
    assert wer == 0.25
    assert wer_cer("", "x") == (None, None)


def test_no_reference_gives_null_not_zero(tmp_path):
    m = clip_metrics(_record(), _wav(tmp_path))
    assert m["ref_available"] is False and m["wer"] is None and m["cer"] is None


def test_reference_gives_wer(tmp_path):
    m = clip_metrics(_record(), _wav(tmp_path), reference="यह एक परीक्षा है")
    assert m["wer"] == 0.0


def test_audio_and_timing_values(tmp_path):
    m = clip_metrics(_record(), _wav(tmp_path))
    assert m["sample_rate"] == 24000 and m["channels"] == 1
    assert -14 < m["rms_dbfs"] < -13 and m["clipping_ratio"] == 0
    assert m["n_words"] == 4 and m["n_pauses"] == 1 and m["max_pause_s"] == 0.4
    assert "clipping" not in m["qc_flags"] and "bad_word_times" not in m["qc_flags"]


def test_flags_catch_problems(tmp_path):
    rec = _record(sentences=[{"hi_text": "hello 12", "en_text": "", "en_alt": []}])
    m = clip_metrics(rec, _wav(tmp_path, amp=1.0))
    for flag in ("clipping", "latin_or_digits_in_hi", "no_final_punct", "untranslated"):
        assert flag in m["qc_flags"]


def test_uniform_alignment_detected():
    words = [{"w": "a", "start": i * 0.5, "end": (i + 1) * 0.5} for i in range(8)]
    assert timing_metrics(words, 4.0)["align_uniform"] is True


def test_cache_reuses_rows(tmp_path):
    import json
    (tmp_path / "c1.json").write_text(json.dumps(_record()), encoding="utf-8")
    cache = tmp_path / "cache.json"
    r1 = compute_all(tmp_path, cache_path=cache)
    key = json.loads(cache.read_text())["c1"]["key"]
    r2 = compute_all(tmp_path, cache_path=cache)
    assert r1 == r2 and json.loads(cache.read_text())["c1"]["key"] == key

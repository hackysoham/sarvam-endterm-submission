"""Edge case verification suite validating merged audit fixes."""

import numpy as np
import pytest
import torch

from src.preprocessing import downmix_to_mono, is_silence_or_empty
from src.t2t.translation.indictrans import split_sentences


def test_anti_phase_stereo_downmix_preserves_audio():
    # Signal S: 1000 samples of sine wave
    t = np.linspace(0, 1, 1000)
    S = 0.5 * np.sin(2 * np.pi * 5 * t)
    # Anti-phase stereo: L = S, R = -S
    stereo = np.column_stack([S, -S])

    # Downmix
    mono = downmix_to_mono(stereo)

    # In naive average, (S + (-S))/2 = 0.
    # With phase protection, RMS must be preserved!
    mono_rms = np.sqrt(np.mean(mono ** 2))
    s_rms = np.sqrt(np.mean(S ** 2))
    assert mono_rms > 0.1, f"Signal cancelled out! RMS={mono_rms}"
    assert np.isclose(mono_rms, s_rms, rtol=0.1)


def test_unbalanced_stereo_downmix_no_attenuation():
    # L = S, R = 0 (mic unplugged on R)
    t = np.linspace(0, 1, 1000)
    S = 0.5 * np.sin(2 * np.pi * 5 * t)
    stereo = np.column_stack([S, np.zeros_like(S)])

    mono = downmix_to_mono(stereo)
    mono_rms = np.sqrt(np.mean(mono ** 2))
    s_rms = np.sqrt(np.mean(S ** 2))
    # Must NOT suffer 6 dB attenuation
    assert np.isclose(mono_rms, s_rms, rtol=0.05)


def test_silence_detector_on_digital_silence():
    # 0.5s and 3.0s pure zeros
    zeros_05 = torch.zeros(int(0.5 * 16000))
    zeros_30 = torch.zeros(int(3.0 * 16000))
    assert is_silence_or_empty(zeros_05, sr=16000)
    assert is_silence_or_empty(zeros_30, sr=16000)


def test_silence_detector_on_active_speech():
    # Active signal at -15 dBFS
    t = torch.linspace(0, 1, 16000)
    speech = 0.2 * torch.sin(2 * np.pi * 300 * t)
    assert not is_silence_or_empty(speech, sr=16000)


def test_robust_split_sentences():
    # Test multiple delimiters
    text1 = "क्या?!?! सच में???? हाँ।।"
    assert split_sentences(text1) == ["क्या?!?!", "सच में????", "हाँ।।"]

    # Test abbreviations and decimals
    text2 = "डॉ. कुमार 3.14 संख्या है। दूसरा वाक्य!"
    assert split_sentences(text2) == ["डॉ. कुमार 3.14 संख्या है।", "दूसरा वाक्य!"]

    # Test Sanskrit double danda
    text3 = "प्रथम चरण॥ द्वितीय चरण॥"
    assert split_sentences(text3) == ["प्रथम चरण॥", "द्वितीय चरण॥"]

    # Test empty or single sentence
    assert split_sentences("") == []
    assert split_sentences("एकल वाक्य बिना विराम") == ["एकल वाक्य बिना विराम"]

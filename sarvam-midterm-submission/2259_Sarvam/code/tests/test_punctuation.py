from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.punctuation.base import PunctuationModel
from src.punctuation.cadence import CadencePunctuation
from src.registry import get_punctuation
from src.schema import Alignment, Transcript, WordSpan


def test_cadence_init_parameters():
    model = CadencePunctuation(
        model="Cadence",
        model_path="models/custom_weights",
        batch_size=16,
        d_type="float32",
        cpu=True,
    )
    assert model.model_variant == "Cadence"
    assert model.model_path == "models/custom_weights"
    assert model.batch_size == 16
    assert model.d_type == "float32"
    assert model.cpu is True
    assert model._cadence_model is None


def test_empty_input_returns_empty():
    model = CadencePunctuation()
    assert model.punctuate(text="") == ""
    assert model.punctuate(text="   ") == ""
    assert model.punctuate(transcript=Transcript(text="")) == ""
    assert model.punctuate_batch([]) == []


def test_cadence_punctuate_single_text():
    model = CadencePunctuation()

    mock_raw_model = MagicMock()
    mock_raw_model.punctuate.return_value = ["Hello world, how are you today?"]
    model._cadence_model = mock_raw_model

    result = model.punctuate(text="hello world how are you today")
    assert result == "Hello world, how are you today?"
    mock_raw_model.punctuate.assert_called_once_with(["hello world how are you today"], batch_size=1)


def test_cadence_punctuate_with_transcript_and_alignment():
    model = CadencePunctuation()

    mock_raw_model = MagicMock()
    mock_raw_model.punctuate.return_value = ["यह एक हिंदी वाक्य है।"]
    model._cadence_model = mock_raw_model

    # Via Transcript object
    tr = Transcript(text="यह एक हिंदी वाक्य है")
    res1 = model.punctuate(transcript=tr)
    assert res1 == "यह एक हिंदी वाक्य है।"

    # Via Alignment fallback
    al = Alignment(
        start=0.0,
        end=2.0,
        words=[WordSpan(word="यह", start=0.0, end=0.4), WordSpan(word="वाक्य", start=0.5, end=1.0)],
    )
    mock_raw_model.punctuate.return_value = ["यह वाक्य।"]
    res2 = model.punctuate(alignment=al)
    assert res2 == "यह वाक्य।"


def test_cadence_punctuate_batch():
    model = CadencePunctuation(batch_size=4)

    mock_raw_model = MagicMock()
    mock_raw_model.punctuate.return_value = [
        "Hello world, how are you?",
        "This is another test sentence.",
        "यह एक हिंदी वाक्य है।",
    ]
    model._cadence_model = mock_raw_model

    inputs = [
        "hello world how are you",
        "this is another test sentence",
        "यह एक हिंदी वाक्य है",
    ]
    results = model.punctuate_batch(inputs)
    assert len(results) == 3
    assert results[0] == "Hello world, how are you?"
    assert results[2] == "यह एक हिंदी वाक्य है।"
    mock_raw_model.punctuate.assert_called_once_with(inputs, batch_size=4)


def test_cadence_registry():
    model = get_punctuation("cadence")
    assert isinstance(model, CadencePunctuation)
    assert model.model_variant == "Cadence"

    model_fast = get_punctuation("cadence_fast")
    assert isinstance(model_fast, CadencePunctuation)
    assert model_fast.model_variant == "Cadence-Fast"

    with pytest.raises(KeyError, match="Unknown punctuation model"):
        get_punctuation("unknown_model")


def test_cadence_lazy_load_invocation():
    model = CadencePunctuation(model="Cadence", cpu=True)

    with patch("cadence.PunctuationModel") as mock_cls:
        mock_instance = MagicMock()
        mock_instance.punctuate.return_value = ["Testing."]
        mock_cls.return_value = mock_instance

        res = model.punctuate(text="testing")
        assert res == "Testing."
        mock_cls.assert_called_once()
        assert model._cadence_model is mock_instance

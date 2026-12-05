from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from src.t2t.llm.client import RateLimiter, parse_json
from src.t2t.llm.entity_corrector import EntityCorrector
from src.t2t.llm.generator import (
    LLMCandidateGenerator,
    numbers_preserved,
    passes_basic_checks,
    rank_candidates,
)
from src.t2t.pipeline import T2TPipeline, run_pipeline
from src.t2t.prompt import load_entity_prompt, load_system_prompt
from src.t2t.schema import T2TResult
from src.t2t.translation.indictrans import split_sentences
from src.t2t.scoring.tau import average_lag, normalized_tau
from src.t2t.translation.processor import IndicProcessor


def test_system_prompt_loading() -> None:
    prompt = load_system_prompt()
    assert "simultaneous (streaming) speech translation" in prompt
    assert "RULE 1: FAITHFUL MEANING" in prompt
    assert "RULE 2: FLUENT, GRAMMATICAL ENGLISH" in prompt
    assert "RULE 3: FOLLOW THE HINDI ORDER OF CHUNKS" in prompt


def test_split_sentences() -> None:
    text = "यह पहला वाक्य है। क्या यह दूसरा वाक्य है? हाँ, यह तीसरा है!"
    parts = split_sentences(text)
    assert len(parts) == 3
    assert parts[0] == "यह पहला वाक्य है।"
    assert parts[1] == "क्या यह दूसरा वाक्य है?"
    assert parts[2] == "हाँ, यह तीसरा है!"


def test_indic_processor() -> None:
    ip = IndicProcessor(inference=True)
    batch = ip.preprocess_batch(["नमस्ते दुनिया!"], src_lang="hin_Deva", tgt_lang="eng_Latn")
    assert len(batch) == 1
    assert "hin_Deva" in batch[0]
    assert "eng_Latn" in batch[0]

    out = ip.postprocess_batch(["Hello world !"], lang="eng_Latn")
    assert len(out) == 1
    assert out[0] == "Hello world!"


def test_parse_json() -> None:
    raw = '```json\n{"candidates": ["Cand 1", "Cand 2", "Cand 3"]}\n```'
    parsed = parse_json(raw)
    assert parsed["candidates"] == ["Cand 1", "Cand 2", "Cand 3"]


def test_entity_prompt_loading() -> None:
    prompt = load_entity_prompt()
    assert "corrected_sentence" in prompt
    assert "NMT_ENGLISH" in prompt
    assert "Entity Verification and Correction" in prompt


def test_passes_basic_checks() -> None:
    hi = "मैंने 2,50,000 रुपये जमा किए हैं।"
    valid_cand = "I have deposited 2,50,000 rupees."
    invalid_cand = "I have deposited money."
    en_base = "I have deposited 2,50,000 rupees."

    assert passes_basic_checks(hi, valid_cand, en_base) is True
    assert passes_basic_checks(hi, invalid_cand, en_base) is False


def test_numbers_preserved_whole_number_and_devanagari() -> None:
    assert numbers_preserved("मेरे पास १५ हैं", "I have 15") is True
    assert numbers_preserved("मेरे पास 15 हैं", "I have 150") is False  # no substring match
    assert numbers_preserved("3,45,000 रुपये", "345000 rupees") is True


def test_average_lag_prefers_monotone_order() -> None:
    mono = [(0, 0), (1, 1), (2, 2)]
    rev = [(0, 2), (1, 1), (2, 0)]
    assert average_lag(3, 3, mono)["al_norm"] < average_lag(3, 3, rev)["al_norm"]
    assert normalized_tau(3, 3, mono)["tau_norm"] > normalized_tau(3, 3, rev)["tau_norm"]


def test_normalized_tau_too_few_links() -> None:
    assert normalized_tau(5, 5, [(0, 0)])["tau_norm"] == 0.0


def test_rank_candidates_by_lag_then_tau() -> None:
    hi = "परीक्षण वाक्य"

    def scores(h: str, e: str) -> dict:
        table = {
            "ref": (0.30, 0.5, 1.0),
            "A": (0.20, 0.4, 1.0),   # same lag as B, lower tau
            "B": (0.20, 0.9, 1.0),   # same lag as A, higher tau -> wins the tie
            "C": (0.50, 0.99, 1.0),  # worst lag
            "D": (0.01, 0.99, 0.2),  # best lag but content dropped -> removed
        }
        al, tn, cov = table[e]
        return {"al_norm": al, "tau_norm": tn, "coverage": cov, "tau": 0.0}

    ranked, dropped, ref = rank_candidates(hi, ["A", "B", "C", "D"], "ref", scores)
    assert [r["text"] for r in ranked] == ["B", "A", "C"]
    assert [r["text"] for r in dropped] == ["D"]
    assert ref["al_norm"] == 0.30


def _fake_scores(h: str, e: str) -> dict:
    # shorter string = lower lag; deterministic stand-in for SimAlign scoring
    return {"al_norm": len(e) / 100, "tau_norm": 0.5, "coverage": 1.0, "tau": 0.5}


def test_run_pipeline_output_format() -> None:
    hi = "मैंने 2,50,000 रुपये जमा किए।"
    en = "I deposited 2,50,000 rupees."

    mock_gen = MagicMock(spec=LLMCandidateGenerator)
    mock_gen.generate_candidates.return_value = [
        "In bank, I deposited 2,50,000 rupees.",
        "I deposited 2,50,000 rupees.",
        "2,50,000 rupees I deposited.",
    ]
    mock_scorer = MagicMock()
    mock_scorer.order_scores.side_effect = _fake_scores

    result = run_pipeline(hi, en, "hint", scorer=mock_scorer, generator=mock_gen)

    assert result["en_text"] == en
    assert result["translation_method"] == "nmt+llm"
    assert len(result["en_alt"]) == 3
    assert result["en_alt"][0] == "I deposited 2,50,000 rupees."


def _mock_pipeline(llm1: dict, cands: list[str]) -> T2TPipeline:
    translator = MagicMock()
    translator.translate.return_value = "This is a test translation."
    translator.translate_many.side_effect = lambda texts, batch_size=16: ["This is a test translation."] * len(texts)

    aligner = MagicMock()
    aligner.alignment_hint.return_value = "1. यह → This"

    scorer = MagicMock()
    scorer.order_scores.side_effect = _fake_scores

    gen = MagicMock()
    gen.generate_candidates.return_value = cands
    corrector = MagicMock()
    corrector.correct.return_value = llm1

    return T2TPipeline(
        translator=translator, aligner=aligner, tau_scorer=scorer,
        llm_generator=gen, entity_corrector=corrector,
    )


def test_t2t_pipeline_full_flow() -> None:
    llm1 = {"entities": [], "corrected_sentence": "This is a corrected translation.", "ok": True}
    pipeline = _mock_pipeline(llm1, ["Candidate one is here.", "Cand two.", "Candidate number three is long."])

    res = pipeline.translate("यह एक परीक्षण अनुवाद है।")
    assert isinstance(res, T2TResult)
    assert res.en_text == "This is a corrected translation."   # LLM-1 output
    assert res.nmt_text == "This is a test translation."
    assert res.en_alt[0] == "Cand two."                          # ranked LLM-2 candidates
    assert len(res.en_alt) == 3
    assert res.translation_method == "nmt+llm"
    pipeline.llm_generator.generate_candidates.assert_called_once_with(
        hi_txt="यह एक परीक्षण अनुवाद है।",
        en_txt="This is a corrected translation.",
        alignment_hint="1. यह → This",
    )


def test_t2t_pipeline_offline_fallback() -> None:
    llm1 = {"entities": [], "corrected_sentence": "This is a test translation.", "ok": False}
    pipeline = _mock_pipeline(llm1, [])

    res = pipeline.translate("यह एक परीक्षण अनुवाद है।")
    assert res.en_text == "This is a test translation."
    assert res.en_alt == []
    assert res.translation_method == "nmt"   # no LLM stage contributed


def test_t2t_pipeline_translate_many_order() -> None:
    llm1 = {"entities": [], "corrected_sentence": "Fixed.", "ok": True}
    pipeline = _mock_pipeline(llm1, ["Fixed one."])
    out = pipeline.translate_many(["एक", "", "दो"])
    assert [r.en_text for r in out] == ["Fixed.", "", "Fixed."]
    assert out[1].en_alt == []


def test_entity_corrector_fallback_without_client(monkeypatch) -> None:
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    out = EntityCorrector(api_key=None).correct("नमस्ते", "Hello")
    assert out["ok"] is False
    assert out["corrected_sentence"] == "Hello"


def test_entity_corrector_rejects_bad_answers() -> None:
    assert EntityCorrector._acceptable("मेरे पास 15 हैं", "I have 15", "I have fifteen") is False
    assert EntityCorrector._acceptable("मेरे पास 15 हैं", "I have 15", "I have 15 items") is True
    assert EntityCorrector._acceptable("x", "", "I have 15") is False

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

from src.t2t.alignment.aligner import CrossLingualWordAligner
from src.t2t.base import T2TModel
from src.t2t.llm.entity_corrector import EntityCorrector
from src.t2t.llm.generator import LLMCandidateGenerator, rank_candidates
from src.t2t.schema import TRANSLATION_METHOD, TRANSLATION_METHOD_NMT_ONLY, T2TResult
from src.t2t.scoring.tau import TauScorer
from src.t2t.translation.indictrans import DEFAULT_BATCH_SIZE, IndicTranslator

log = logging.getLogger(__name__)


class IndicTransOnlyT2T(T2TModel):
    """Pure IndicTrans2 NMT GPU translation model.

    Completely disables both Nemotron LLM calls (LLM-1 entity correction and LLM-2 monotonic candidate generation)
    and completely skips CrossLingualWordAligner (SimAlign).
    Loads only IndicTrans2 onto the GPU, achieving high translation throughput and rock-solid memory bounds <=4.4 GB.
    """

    def __init__(
        self,
        translator: IndicTranslator | None = None,
        model_name: str | None = None,
        device: str | None = None,
        mt_batch_size: int = DEFAULT_BATCH_SIZE,
        **kwargs: Any,
    ) -> None:
        self.device = device or "cpu"
        self.translator = translator or IndicTranslator(
            model_name=model_name or "ai4bharat/indictrans2-indic-en-1B",
            device=self.device,
        )
        self.mt_batch_size = mt_batch_size

    def load(self, device: str) -> None:
        """Pre-load ONLY the IndicTrans2 translator on the device. Never loads SimAlign or LLMs."""
        self.device = device
        self.translator.load(device)

    def translate(self, hi_text: str, nmt_en: str | None = None) -> T2TResult:
        if not hi_text or not hi_text.strip():
            return T2TResult(en_text="", en_alt=[], translation_method="indictrans2")
        if nmt_en is None:
            nmt_en = self.translator.translate(hi_text)
        return T2TResult(
            en_text=nmt_en,
            en_alt=[],
            translation_method="indictrans2",
            hi_text=hi_text,
            nmt_text=nmt_en,
        )

    def translate_many(self, hi_texts: list[str]) -> list[T2TResult]:
        results = [T2TResult(en_text="", en_alt=[], translation_method="indictrans2") for _ in hi_texts]
        live = [i for i, t in enumerate(hi_texts) if t and t.strip()]
        if not live:
            return results
        nmt_texts = self.translator.translate_many(
            [hi_texts[i] for i in live], batch_size=self.mt_batch_size,
        )
        for idx, nmt in zip(live, nmt_texts):
            results[idx] = T2TResult(
                en_text=nmt,
                en_alt=[],
                translation_method="indictrans2",
                hi_text=hi_texts[idx],
                nmt_text=nmt,
            )
        return results


class T2TPipeline(T2TModel):
    """Hindi text (Cadence-punctuated) ->
        IndicTrans2 (NMT) -> LLM-1 (entity / semantic correction) ->
        sentence aligner (SimAlign) -> LLM-2 (3 monotonic candidates) ->
        ranking by normalised average lag, then normalised tau.

    Output: en_text = LLM-1 output, en_alt = ranked LLM-2 candidates,
    translation_method = "nmt+llm".
    """

    def __init__(
        self,
        translator: IndicTranslator | None = None,
        aligner: CrossLingualWordAligner | None = None,
        tau_scorer: TauScorer | None = None,
        llm_generator: LLMCandidateGenerator | None = None,
        entity_corrector: EntityCorrector | None = None,
        model_name: str | None = None,
        device: str | None = None,
        mt_batch_size: int = DEFAULT_BATCH_SIZE,
        llm_workers: int = 8,
    ) -> None:
        self.device = device or "cpu"
        self.translator = translator or IndicTranslator(
            model_name=model_name or "ai4bharat/indictrans2-indic-en-1B",
            device=self.device,
        )
        # One SimAlign model, shared by the LLM-2 hint and the candidate scorer.
        self.aligner = aligner or CrossLingualWordAligner(device=self.device)
        self.tau_scorer = tau_scorer or TauScorer(aligner=self.aligner)
        self.llm_generator = llm_generator or LLMCandidateGenerator()
        self.entity_corrector = entity_corrector or EntityCorrector(
            limiter=self.llm_generator.limiter,
            api_key=self.llm_generator.api_key,
            base_url=self.llm_generator.base_url,
            model=self.llm_generator.model,
        )
        self.mt_batch_size = mt_batch_size
        # LLM calls are network-bound; running several at once lets the shared
        # RateLimiter (requests per minute) be the limit instead of call latency.
        self.llm_workers = max(1, llm_workers)

    def load(self, device: str) -> None:
        """Pre-load models onto the specified device."""
        self.device = device
        self.translator.load(device)
        self.aligner.load(device)

    # -- stages ------------------------------------------------------------
    def _correct(self, hi_text: str, nmt_en: str) -> dict:
        """LLM-1 (network, safe to run in threads)."""
        return self.entity_corrector.correct(hi_text, nmt_en)

    def _align(self, hi_text: str, crctd_en: str) -> str:
        """Sentence aligner hint (GPU, main thread only)."""
        return self.aligner.alignment_hint(hi_text, crctd_en)

    def _generate(self, hi_text: str, crctd_en: str, hint: str) -> list[str]:
        """LLM-2 (network, safe to run in threads)."""
        return self.llm_generator.generate_candidates(
            hi_txt=hi_text, en_txt=crctd_en, alignment_hint=hint,
        )

    def _finish(
        self,
        hi_text: str,
        nmt_en: str,
        llm1: dict,
        hint: str,
        raw_cands: list[str],
    ) -> T2TResult:
        """Rank LLM-2 candidates (GPU, main thread only)."""
        crctd_en = llm1["corrected_sentence"]
        ranked, dropped, ref = rank_candidates(
            hi_text, raw_cands, crctd_en, self.tau_scorer.order_scores,
        )
        if dropped:
            log.info("Dropped %d candidate(s) for lost content (coverage check).", len(dropped))
        best = ranked[0] if ranked else None
        # en_text is LLM-1's output only when LLM-1 succeeded; otherwise it is raw NMT
        # and the record must say so (and gets retried on the next run).
        used_llm = bool(llm1.get("ok"))
        return T2TResult(
            en_text=crctd_en,
            en_alt=[r["text"] for r in ranked],
            translation_method=TRANSLATION_METHOD if used_llm else TRANSLATION_METHOD_NMT_ONLY,
            hi_text=hi_text,
            nmt_text=nmt_en,
            entities=llm1.get("entities", []),
            ali_en_txt=hint,
            al_norm=best["al_norm"] if best else ref["al_norm"],
            tau_norm=best["tau_norm"] if best else ref["tau_norm"],
            tau_score=best["tau"] if best else ref["tau"],
        )

    def translate(self, hi_text: str, nmt_en: str | None = None) -> T2TResult:
        """Run the end-to-end T2T pipeline on (punctuated) Hindi text."""
        if not hi_text or not hi_text.strip():
            return T2TResult(en_text="", en_alt=[], translation_method=TRANSLATION_METHOD_NMT_ONLY)

        if nmt_en is None:
            nmt_en = self.translator.translate(hi_text)
        llm1 = self._correct(hi_text, nmt_en)
        hint = self._align(hi_text, llm1["corrected_sentence"])
        raw_cands = self._generate(hi_text, llm1["corrected_sentence"], hint)
        return self._finish(hi_text, nmt_en, llm1, hint, raw_cands)

    def translate_many(self, hi_texts: list[str]) -> list[T2TResult]:
        """Translate many texts: batched IndicTrans2 on the GPU, overlapping LLM calls.

        GPU models (IndicTrans2, SimAlign) run only on the calling thread; worker
        threads only wait on the LLM API. Results come back in input order.
        """
        results = [T2TResult(en_text="", en_alt=[], translation_method=TRANSLATION_METHOD_NMT_ONLY) for _ in hi_texts]
        live = [i for i, t in enumerate(hi_texts) if t and t.strip()]
        if not live:
            return results

        nmt_texts = self.translator.translate_many(
            [hi_texts[i] for i in live], batch_size=self.mt_batch_size,
        )

        with ThreadPoolExecutor(max_workers=self.llm_workers) as pool:
            # LLM-1 for every text goes out at once ...
            llm1_futs = [
                (i, nmt, pool.submit(self._correct, hi_texts[i], nmt))
                for i, nmt in zip(live, nmt_texts)
            ]
            # ... and as each LLM-1 answer arrives: align (main thread), send to LLM-2.
            llm2_futs = []
            for i, nmt, fut in llm1_futs:
                llm1 = fut.result()
                hint = self._align(hi_texts[i], llm1["corrected_sentence"])
                llm2_futs.append((
                    i, nmt, llm1, hint,
                    pool.submit(self._generate, hi_texts[i], llm1["corrected_sentence"], hint),
                ))
            for i, nmt, llm1, hint, fut in llm2_futs:
                results[i] = self._finish(hi_texts[i], nmt, llm1, hint, fut.result())

        return results


def run_pipeline(
    hi_txt: str,
    en_txt: str,
    alignment_hint: str,
    scorer: Optional[TauScorer] = None,
    generator: Optional[LLMCandidateGenerator] = None,
) -> dict:
    """LLM-2 + ranking only, for an already-corrected sentence and its alignment hint.

    Returns {"en_text", "en_alt", "translation_method", "ranked", "dropped_content", "en_scores"}.
    """
    _scorer = scorer or TauScorer()
    _gen = generator or LLMCandidateGenerator()

    raw_cands = _gen.generate_candidates(hi_txt, en_txt, alignment_hint)
    ranked, dropped, ref = rank_candidates(hi_txt, raw_cands, en_txt, _scorer.order_scores)

    return {
        "en_text": en_txt,
        "en_alt": [r["text"] for r in ranked],
        "translation_method": TRANSLATION_METHOD,
        "ranked": ranked,
        "dropped_content": dropped,
        "en_scores": ref,
    }

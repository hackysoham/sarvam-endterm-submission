from __future__ import annotations

import logging
import os
from pathlib import Path
import re
from typing import Any

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.t2t.translation.processor import IndicProcessor

log = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "ai4bharat/indictrans2-indic-en-1B"
SRC_LANG = "hin_Deva"
TGT_LANG = "eng_Latn"
# Sentences per generate() call when batching across clips. Checked identical to
# one-clip-at-a-time output on the 100-clip set; peak VRAM stays well under 5.1 GB.
DEFAULT_BATCH_SIZE = 16

_TIE_WEIGHTS_PATCHED = False
_TOKENIZER_SETATTR_PATCHED = False

COMMON_ABBREVS = {"डॉ", "पं", "प्रो", "मि", "सं", "ले", "कै", "उदा"}


def _replace_deva_sentence_dot(m: re.Match) -> str:
    word = m.group(1)
    if word in COMMON_ABBREVS or len(word) == 1:
        return f"{word}."
    return f"{word}।"


def _enable_legacy_kv_cache(model: Any) -> None:
    """Let IndicTrans2's tuple-based KV cache work with transformers 5.x generate().

    generate() hands the first decoding step an empty Cache object, which the
    model's attention code cannot index. Passing None on that step makes the model
    build its own tuple cache; beam reordering then goes through the model's own
    _reorder_cache. Output is identical to use_cache=False, just without
    re-running the decoder over every previous token at each step.
    """
    from transformers.cache_utils import Cache

    original = model.prepare_inputs_for_generation

    def prepare(*args: Any, past_key_values: Any = None, **kwargs: Any) -> Any:
        if isinstance(past_key_values, Cache) and past_key_values.get_seq_length() == 0:
            past_key_values = None
        return original(*args, past_key_values=past_key_values, **kwargs)

    model.prepare_inputs_for_generation = prepare


def split_sentences(text: str) -> list[str]:
    """Split after sentence terminators (।, ॥, |, ?, ! and . ending Devanagari words)
    while preserving repeated runs and abbreviations, and chunk overly long sentences safely under 200 words.
    """
    text = text.strip()
    if not text:
        return []

    # Safety net: replace sentence-final '.' following Devanagari words with '।' (skipping abbreviations and decimals)
    text = re.sub(r"([\u0900-\u097F]+)\.(?!\d)", _replace_deva_sentence_dot, text)

    parts = re.split(r'([।॥|?!]+(?:\s+|$))', text)
    sentences = []
    current = ''
    for p in parts:
        if not p:
            continue
        if re.fullmatch(r'[।॥|?!]+(?:\s+|$)', p):
            current += p.strip()
            if current.strip() and not all(c in '।॥|?! ' for c in current):
                sentences.append(current.strip())
            current = ''
        else:
            current += p
    if current.strip() and not all(c in '।॥|?! ' for c in current):
        sentences.append(current.strip())

    raw_sents = [s for s in sentences if s] if sentences else [text]

    # Safety chunking: chunk overly long sentences under 200 words (160 words max per chunk)
    # so IndicTrans2 (max_source_positions=256) never silently truncates long clips
    MAX_CHUNK_WORDS = 160
    final_sents: list[str] = []
    for s in raw_sents:
        words = s.split()
        if len(words) <= MAX_CHUNK_WORDS:
            final_sents.append(s)
        else:
            for i in range(0, len(words), MAX_CHUNK_WORDS):
                chunk = " ".join(words[i : i + MAX_CHUNK_WORDS])
                if chunk:
                    final_sents.append(chunk)

    return final_sents


class IndicTranslator:
    """Translates Hindi text to English using IndicTrans2."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        src_lang: str = SRC_LANG,
        tgt_lang: str = TGT_LANG,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = None
        self._model = None
        self._processor: IndicProcessor | None = None

    def load(self, device: str | None = None) -> None:
        if device:
            self.device = device
        if self._model is not None:
            return

        # Ensure compatibility with transformers on custom IndicTrans dynamic modules
        import sys
        import types

        if "transformers.onnx" not in sys.modules:
            dummy_onnx = types.ModuleType("transformers.onnx")
            dummy_onnx.__path__ = []
            dummy_onnx.OnnxConfig = object
            dummy_onnx.OnnxSeq2SeqConfigWithPast = object
            sys.modules["transformers.onnx"] = dummy_onnx
            dummy_utils = types.ModuleType("transformers.onnx.utils")
            dummy_utils.compute_effective_axis_dimension = lambda *a, **k: None
            sys.modules["transformers.onnx.utils"] = dummy_utils
            dummy_onnx.utils = dummy_utils

        global _TOKENIZER_SETATTR_PATCHED, _TIE_WEIGHTS_PATCHED

        if not _TOKENIZER_SETATTR_PATCHED:
            try:
                import transformers.tokenization_utils_base as tub

                old_setattr = tub.PreTrainedTokenizerBase.__setattr__

                def safe_setattr(self_tok: Any, key: str, value: Any) -> Any:
                    if not hasattr(self_tok, "_special_tokens_map"):
                        object.__setattr__(self_tok, "_special_tokens_map", {})
                    return old_setattr(self_tok, key, value)

                tub.PreTrainedTokenizerBase.__setattr__ = safe_setattr
                _TOKENIZER_SETATTR_PATCHED = True
            except Exception:
                pass

        if not _TIE_WEIGHTS_PATCHED:
            try:
                import inspect
                import transformers.modeling_utils as mu

                orig_post_init = mu.PreTrainedModel.post_init

                def safe_post_init(self_m: Any, *args: Any, **kwargs: Any) -> Any:
                    cls = self_m.__class__
                    if hasattr(cls, 'tie_weights'):
                        orig_tw = cls.tie_weights
                        try:
                            sig = inspect.signature(orig_tw)
                            if 'recompute_mapping' not in sig.parameters and not any(
                                p.kind == p.VAR_KEYWORD for p in sig.parameters.values()
                            ):
                                def wrapped_tie_weights(s: Any, *a: Any, **k: Any) -> Any:
                                    try:
                                        return orig_tw(s, *a, **k)
                                    except TypeError:
                                        return orig_tw(s)

                                cls.tie_weights = wrapped_tie_weights
                        except Exception:
                            pass
                    return orig_post_init(self_m, *args, **kwargs)

                mu.PreTrainedModel.post_init = safe_post_init
                _TIE_WEIGHTS_PATCHED = True
            except Exception:
                pass

        model_path = self.model_name
        local_cand = Path(f"models/{self.model_name.split('/')[-1]}")
        if Path(self.model_name).is_dir():
            model_path = str(Path(self.model_name).resolve())
        elif local_cand.is_dir():
            model_path = str(local_cand.resolve())

        log.info("Loading IndicTrans2 (%s) on %s...", model_path, self.device)
        hf_token = os.getenv("HF_TOKEN")

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, token=hf_token
        )
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self._model = AutoModelForSeq2SeqLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=dtype,
            token=hf_token,
        ).to(self.device)
        self._model.eval()

        # Fix transformers 5+ zeroed sinusoidal buffers
        for submod in [self._model.model.encoder, self._model.model.decoder]:
            if hasattr(submod, "embed_positions") and hasattr(submod.embed_positions, "make_weights"):
                ep = submod.embed_positions
                ep.make_weights(ep.weights.shape[0], ep.embedding_dim, ep.padding_idx)
                ep.weights = ep.weights.to(dtype=dtype, device=self.device)

        _enable_legacy_kv_cache(self._model)
        self._processor = IndicProcessor(inference=True)
        log.info("IndicTrans2 loaded successfully.")

    def _ensure_loaded(self) -> None:
        if self._model is None or self._tokenizer is None or self._processor is None:
            self.load()

    def _translate_sentences(self, sentences: list[str]) -> list[str]:
        """Translate one batch of Hindi sentences in a single beam-search call."""
        if self._processor is not None:
            self._processor.clear_entity_maps()

        try:
            batch = self._processor.preprocess_batch(
                sentences, src_lang=self.src_lang, tgt_lang=self.tgt_lang
            )

            if hasattr(self._tokenizer, "_switch_to_input_mode"):
                self._tokenizer._switch_to_input_mode()

            inputs = self._tokenizer(
                batch,
                truncation=True,
                padding="longest",
                return_tensors="pt",
                return_attention_mask=True,
            ).to(self.device)

            with torch.inference_mode():
                generated_tokens = self._model.generate(
                    **inputs,
                    use_cache=True,
                    min_length=0,
                    max_length=256,
                    num_beams=5,
                    num_return_sequences=1,
                )

            if inputs["input_ids"].shape[1] >= 256 or generated_tokens.shape[1] >= 256:
                log.warning("Possible truncation in: %s...", sentences[0][:60])

            if hasattr(self._tokenizer, "_switch_to_target_mode"):
                self._tokenizer._switch_to_target_mode()

            decoded = self._tokenizer.batch_decode(
                generated_tokens,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )

            if hasattr(self._tokenizer, "_switch_to_input_mode"):
                self._tokenizer._switch_to_input_mode()

            return self._processor.postprocess_batch(decoded, lang=self.tgt_lang)
        except Exception:
            if self._processor is not None:
                self._processor.clear_entity_maps()
            raise

    def translate(self, hi_text: str) -> str:
        """Translate Hindi text to natural English using IndicTrans2."""
        if not hi_text or not hi_text.strip():
            return ""
        self._ensure_loaded()
        sentences = split_sentences(hi_text)
        if not sentences:
            return ""
        return " ".join(self._translate_sentences(sentences)).strip()

    def translate_many(self, texts: list[str], batch_size: int = DEFAULT_BATCH_SIZE) -> list[str]:
        """Translate many texts, batching their sentences across texts.

        Same result as calling translate() on each text, but the GPU decodes up
        to `batch_size` sentences per beam-search call instead of one text's worth.
        """
        per_text = [split_sentences(t) if t and t.strip() else [] for t in texts]
        flat = [s for sents in per_text for s in sents]
        if not flat:
            return ["" for _ in texts]
        self._ensure_loaded()

        bs = max(1, batch_size)
        translated: list[str] = []
        for i in range(0, len(flat), bs):
            translated.extend(self._translate_sentences(flat[i : i + bs]))

        results: list[str] = []
        pos = 0
        for sents in per_text:
            results.append(" ".join(translated[pos : pos + len(sents)]).strip())
            pos += len(sents)
        return results

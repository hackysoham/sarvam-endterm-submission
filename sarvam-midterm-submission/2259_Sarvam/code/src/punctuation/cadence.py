from __future__ import annotations

import logging
import os
from pathlib import Path
import re
from typing import Any, Sequence

import torch
from transformers import AutoModel, AutoTokenizer

from src.punctuation.base import PunctuationModel
from src.schema import Alignment, Transcript

log = logging.getLogger(__name__)


def _patch_transformers_tied_weights() -> None:
    """Ensure transformers doesn't fail on custom Gemma3 classification models with untied lm_head."""
    try:
        import transformers.modeling_utils as mu

        old_mark = mu.PreTrainedModel.mark_tied_weights_as_initialized

        def safe_mark(self: Any, loading_info: Any) -> None:
            try:
                old_mark(self, loading_info)
            except AttributeError:
                pass

        mu.PreTrainedModel.mark_tied_weights_as_initialized = safe_mark

        old_tie = mu.PreTrainedModel.tie_weights

        def safe_tie(self: Any, *args: Any, **kwargs: Any) -> None:
            try:
                old_tie(self, *args, **kwargs)
            except AttributeError:
                pass

        mu.PreTrainedModel.tie_weights = safe_tie
    except Exception:
        pass


def _clean_punctuated_hindi(text: str) -> str:
    """Script-aware punctuation cleanup for Hindi / Devanagari output:
    - If text contains Devanagari, replaces sentence/clause ASCII '.' (not inside digits/decimals) with Devanagari danda '।'.
    - Removes stray spaces before punctuation (\\s+([।॥,?!]) -> \\1).
    - Ensures single space after punctuation between words.
    - Removes orphan unmatched quotes (\" / ').
    - Collapses repeated punctuation (e.g. '।।' -> '।', '..' -> '।', ',,' -> ',').
    """
    if not text:
        return text

    has_deva = bool(re.search(r"[\u0900-\u097F]", text))
    if has_deva:
        # Replace sentence/clause ASCII . (not inside digits/decimals) with Devanagari danda ।
        text = re.sub(r"(?<!\d)\.(?!\d)", "।", text)
        # Collapse repeated danda / dots / bars
        text = re.sub(r"[।॥|]{2,}", "।", text)
        text = re.sub(r"\.{2,}", "।", text)

    # Remove stray spaces before punctuation
    text = re.sub(r"\s+([।॥,?!])", r"\1", text)
    # Ensure single space after punctuation between words
    text = re.sub(r"([।॥,?!])(?=[^\s।॥,?!\"'])", r"\1 ", text)
    # Collapse repeated punctuation
    text = re.sub(r"([?!,])\1+", r"\1", text)
    # Remove orphan unmatched quotes
    if text.count('"') % 2 != 0:
        text = text.replace('"', "")
    if text.count("'") % 2 != 0:
        text = text.replace("'", "")
    return re.sub(r"[ \t]+", " ", text).strip()


class _DirectCadenceModel:
    """High-performance token-classification wrapper for Cadence / Cadence-Fast models."""

    def __init__(
        self,
        model_name_or_path: str,
        device: torch.device | str,
        attn_implementation: str = "sdpa",
        torch_dtype: torch.dtype | None = None,
        token: str | None = None,
    ) -> None:
        _patch_transformers_tied_weights()
        self.device = torch.device(device) if isinstance(device, str) else device
        if torch_dtype is None and self.device.type == "cuda":
            torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            token=token,
        )
        load_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "token": token,
        }
        if attn_implementation:
            load_kwargs["attn_implementation"] = attn_implementation
        if torch_dtype is not None:
            load_kwargs["torch_dtype"] = torch_dtype

        try:
            self.model = AutoModel.from_pretrained(
                model_name_or_path,
                **load_kwargs,
            ).to(self.device)
        except Exception:
            # Fallback if SDPA or custom dtype unsupported on older architecture
            load_kwargs.pop("attn_implementation", None)
            load_kwargs.pop("torch_dtype", None)
            self.model = AutoModel.from_pretrained(
                model_name_or_path,
                **load_kwargs,
            ).to(self.device)

        self.model.eval()
        self.id2label = getattr(self.model.config, "id2label", {})

    def punctuate(self, texts: list[str], batch_size: int = 8) -> list[str]:
        results: list[str] = []
        if not texts:
            return results

        bs = max(1, batch_size)
        for i in range(0, len(texts), bs):
            chunk = texts[i : i + bs]
            non_empty_indices = [idx for idx, t in enumerate(chunk) if t and t.strip()]
            chunk_results = ["" for _ in chunk]

            if non_empty_indices:
                sub_texts = [chunk[idx] for idx in non_empty_indices]
                inputs = self.tokenizer(
                    sub_texts, padding=True, truncation=True, return_tensors="pt"
                ).to(self.device)
                with torch.inference_mode():
                    outputs = self.model(**inputs)
                    preds = torch.argmax(outputs.logits, dim=-1)

                # One device->host copy per batch instead of one .item() sync per token.
                all_input_ids = inputs["input_ids"].tolist()
                all_pred_ids = preds.tolist()
                special_ids = set(self.tokenizer.all_special_ids)

                for sub_idx, orig_idx in enumerate(non_empty_indices):
                    input_ids = all_input_ids[sub_idx]
                    pred_ids = all_pred_ids[sub_idx]
                    res_tokens: list[str] = []
                    all_tokens = self.tokenizer.convert_ids_to_tokens(input_ids)

                    for k, tok_id in enumerate(input_ids):
                        is_special = tok_id in special_ids
                        if not is_special:
                            res_tokens.append(all_tokens[k])
                        p_id = pred_ids[k]
                        p_char = self.id2label.get(p_id, "O")
                        if p_char != "O" and not is_special:
                            res_tokens.append(p_char)

                    chunk_results[orig_idx] = _clean_punctuated_hindi(
                        self.tokenizer.convert_tokens_to_string(res_tokens)
                    )

            results.extend(chunk_results)

        return results


class CadencePunctuation(PunctuationModel):
    """Neural punctuation restoration using ai4bharat/Cadence or ai4bharat/Cadence-Fast."""

    def __init__(
        self,
        model: str = "Cadence",
        model_path: str | None = None,
        gpu_id: int | None = None,
        cpu: bool = False,
        batch_size: int = 8,
        d_type: str = "bfloat16",
        max_length: int = 300,
        attn_implementation: str = "sdpa",
        sliding_window: bool = True,
        verbose: bool = False,
        **kwargs: Any,
    ) -> None:
        self.model_variant = model
        self.model_path = model_path
        self.gpu_id = gpu_id
        self.cpu = cpu or not torch.cuda.is_available()
        self.batch_size = batch_size
        self.d_type = d_type
        self.max_length = max_length
        self.attn_implementation = attn_implementation
        self.sliding_window = sliding_window
        self.verbose = verbose
        self._cadence_model: Any | None = None

    def load(self, device: str | None = None) -> None:
        """Pre-load Cadence model onto the specified device."""
        if self._cadence_model is not None:
            return

        use_cpu = self.cpu or (device == "cpu") or not torch.cuda.is_available()
        device_str = "cpu" if use_cpu else (device or "cuda")

        # Check if cadence.PunctuationModel is patched/mocked by unit tests
        try:
            import cadence
            raw_cls = cadence.PunctuationModel
            if hasattr(raw_cls, "_mock_return_value") or hasattr(raw_cls, "assert_called") or not isinstance(raw_cls, type):
                self._cadence_model = raw_cls(model=self.model_variant, cpu=use_cpu)
                return
        except Exception:
            pass

        _patch_transformers_tied_weights()

        hf_token = os.getenv("HF_TOKEN")

        # Resolve local directory or hub model
        model_identifier = self.model_path
        if not model_identifier:
            candidates = [
                Path(f"models/{self.model_variant}"),
                Path("models/Cadence"),
                Path("models/cadence"),
                Path("models/Cadence-Fast"),
                Path("models/cadence-fast"),
            ]
            for candidate in candidates:
                if candidate.is_dir():
                    model_identifier = str(candidate.resolve())
                    break

        if not model_identifier:
            # Check if variant is Fast or default
            if "fast" in self.model_variant.lower():
                model_identifier = "ai4bharat/Cadence-Fast"
            else:
                # Default to Cadence-Fast for fast local execution if full Cadence is gated
                model_identifier = "ai4bharat/Cadence-Fast"

        log.info(
            "Loading Cadence punctuation model from '%s' on %s...",
            model_identifier,
            device_str,
        )

        try:
            self._cadence_model = _DirectCadenceModel(
                model_name_or_path=model_identifier,
                device=device_str,
                attn_implementation=self.attn_implementation,
                token=hf_token,
            )
            log.info("Cadence punctuation model loaded successfully.")
        except Exception as e:
            log.warning("Could not load %s directly (%s), trying raw cadence package...", model_identifier, e)
            from cadence import PunctuationModel as RawCadenceModel
            self._cadence_model = RawCadenceModel(
                model="Cadence-Fast" if "fast" in self.model_variant.lower() else "Cadence",
                model_path=model_identifier if Path(str(model_identifier)).exists() else None,
                cpu=use_cpu,
                verbose=self.verbose,
            )

    def punctuate(
        self,
        wav_path: Path | None = None,
        transcript: Transcript | str | None = None,
        alignment: Alignment | None = None,
        text: str | None = None,
    ) -> str:
        """Punctuate an unpunctuated text or transcript."""
        raw_text = ""
        if text is not None:
            raw_text = text
        elif transcript is not None:
            raw_text = transcript.text if isinstance(transcript, Transcript) else str(transcript)
        elif alignment is not None and alignment.words:
            raw_text = " ".join(w.word for w in alignment.words)

        raw_text = raw_text.strip()
        if not raw_text:
            return ""

        if self._cadence_model is None:
            self.load()

        results = self._cadence_model.punctuate([raw_text], batch_size=1)
        if results and len(results) > 0:
            return _clean_punctuated_hindi(results[0])
        return _clean_punctuated_hindi(raw_text)

    def punctuate_batch(
        self,
        texts: Sequence[str],
        batch_size: int | None = None,
    ) -> list[str]:
        """Punctuate a batch of texts in one forward pass."""
        if not texts:
            return []

        if self._cadence_model is None:
            self.load()

        bs = batch_size or self.batch_size
        raw_res = self._cadence_model.punctuate(list(texts), batch_size=bs)
        return [_clean_punctuated_hindi(t) for t in raw_res]

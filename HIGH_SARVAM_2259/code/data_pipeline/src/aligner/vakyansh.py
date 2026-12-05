from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torchaudio.functional as TAF
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor  # type: ignore[import-untyped]

from src.aligner.base import AlignerModel
from src.aligner.blank_calibrator import BlankCalibrationResult, calibrate_blank_id
from src.aligner.normalization import NormalizedTranscript, normalize_for_alignment
from src.aligner.viterbi import TokenSpan, ctc_forced_align, merge_tokens as viterbi_merge_tokens
from src.preprocessing import AudioLoadError, load_audio
from src.schema import Alignment, Transcript, WordSpan

log = logging.getLogger(__name__)

_ALIGNER_SR = 16_000

EdgeMode = Literal["none", "leading", "trailing", "both"]
BoundaryMode = Literal[
    "char", "char_vad", "endsep", "endmid", "sep", "mid", "final_vad", "final_posterior"
]
FrameMapMode = Literal["stride", "ratio"]
BackendMode = Literal["auto", "torchaudio", "viterbi"]


class VakyanshAligner(AlignerModel):
    """CTC forced alignment using the Vakyansh Hindi Wav2Vec2 model.

    Fixes applied over the legacy aligner:
      - Model-specific calibrated CTC blank ID (never blindly assumes pad_token_id).
      - No artificial leading/trailing '|' edge delimiters by default.
      - Target-index-based word mapping (no fragile separator-count loop).
      - Configurable word-boundary strategy (default: ``char``: character-emission
        boundaries; best cross-model agreement on 5 h of real speech, 2026-11-29).
        ``final_vad`` / ``char_vad`` add bounded final-word acoustic refinement
        and remain available for ablation.
      - Exact convolution-stride frame-to-time mapping derived from model config.
      - Separate alignment normalization pipeline; never feeds ``<unk>`` to CTC.
      - Explicit ``ok`` / ``partial`` / ``failed`` status; uniform fallback removed.
    """

    def __init__(
        self,
        model_id: str = "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200",
        *,
        blank_id: int | None = None,
        edge_mode: EdgeMode = "none",
        boundary_mode: BoundaryMode = "char",
        frame_map_mode: FrameMapMode = "stride",
        backend: BackendMode = "auto",
    ) -> None:
        self._model_id = model_id
        self._explicit_blank_id = blank_id
        self._blank_id: int | None = blank_id
        self._calibration: BlankCalibrationResult | None = None
        self._edge_mode: EdgeMode = edge_mode
        self._boundary_mode: BoundaryMode = boundary_mode
        self._frame_map_mode: FrameMapMode = frame_map_mode
        self._backend: BackendMode = backend

        self._processor: Wav2Vec2Processor | None = None
        self._model: Wav2Vec2ForCTC | None = None
        self._device = "cpu"
        self._frame_stride_sec: float = 0.02
        self._receptive_field_samples: int = 400
        # True when the last align() call could not produce a CTC trellis and
        # returned a ``failed`` Alignment instead. Surfaced by src/align_cli.py
        # so an audit run can reject degraded output; there is no uniform
        # fallback timeline any more.
        self.last_align_used_fallback = False

    @property
    def blank_id(self) -> int | None:
        return self._blank_id

    @property
    def boundary_mode(self) -> BoundaryMode:
        return self._boundary_mode

    @property
    def calibration(self) -> BlankCalibrationResult | None:
        return self._calibration

    @property
    def frame_stride_sec(self) -> float:
        return self._frame_stride_sec

    def load(self, device: str) -> None:
        self._device = device

        repo_models = (
            Path(__file__).resolve().parents[2]
            / "models"
            / "vakyansh-wav2vec2-hindi-him-4200"
        )
        local_candidate = Path(self._model_id)
        if local_candidate.is_dir():
            model_path = str(local_candidate.resolve())
            local_only = True
        elif Path("models/vakyansh-wav2vec2-hindi-him-4200").is_dir():
            model_path = str(Path("models/vakyansh-wav2vec2-hindi-him-4200").resolve())
            local_only = True
        elif repo_models.is_dir():
            # Repo-relative fallback so the installed console script works from
            # any working directory on the evaluation host.
            model_path = str(repo_models)
            local_only = True
        else:
            model_path = self._model_id
            local_only = False

        try:
            self._processor = Wav2Vec2Processor.from_pretrained(model_path, local_files_only=local_only)
            self._model = Wav2Vec2ForCTC.from_pretrained(model_path, local_files_only=local_only).to(device)
        except Exception:
            if not local_only:
                # Retry strictly offline from HuggingFace cache if network is unavailable
                self._processor = Wav2Vec2Processor.from_pretrained(model_path, local_files_only=True)
                self._model = Wav2Vec2ForCTC.from_pretrained(model_path, local_files_only=True).to(device)
            else:
                raise
        self._model.eval()

        # Derive frame geometry from loaded model config
        conv_stride = getattr(self._model.config, "conv_stride", None)
        conv_kernel = getattr(self._model.config, "conv_kernel", None)
        if conv_stride:
            self._frame_stride_sec = math.prod(conv_stride) / float(_ALIGNER_SR)
        else:
            self._frame_stride_sec = 320.0 / float(_ALIGNER_SR)

        if conv_stride and conv_kernel and len(conv_stride) == len(conv_kernel):
            rf = 1
            stride_acc = 1
            for k, s in zip(conv_kernel, conv_stride):
                rf += (k - 1) * stride_acc
                stride_acc *= s
            self._receptive_field_samples = rf

        if self._explicit_blank_id is not None:
            self._blank_id = self._explicit_blank_id
        else:
            self._calibration = calibrate_blank_id(
                self._model, self._processor, device=self._device, sample_rate=_ALIGNER_SR
            )
            self._blank_id = self._calibration.blank_id

    def align(self, wav_path: Path, transcript: Transcript) -> Alignment:
        """Align one clip, recording whether the CTC trellis was usable.

        The legacy aligner silently degraded to a uniform timeline; here a
        degraded result is an explicit ``failed`` Alignment with a reason, and
        ``last_align_used_fallback`` is set so batch tools can reject it.
        """
        self.last_align_used_fallback = False
        alignment = self._align_impl(wav_path, transcript)
        if alignment.status == "failed":
            self.last_align_used_fallback = True
        return alignment

    def _align_impl(self, wav_path: Path, transcript: Transcript) -> Alignment:
        if self._model is None or self._processor is None or self._blank_id is None:
            raise RuntimeError("Model not loaded — call load() first")

        try:
            audio = load_audio(wav_path, _ALIGNER_SR)
        except AudioLoadError as exc:
            return Alignment(
                start=0.0,
                end=0.0,
                words=[],
                status="failed",
                method=f"ctc_{self._boundary_mode}",
                reason=f"audio_load_error: {exc}",
            )

        audio_duration = float(audio.shape[0]) / float(_ALIGNER_SR)
        vocab: dict[str, int] = self._processor.tokenizer.get_vocab()
        unk_id = int(getattr(self._processor.tokenizer, "unk_token_id", 3) or 3)

        norm: NormalizedTranscript = normalize_for_alignment(
            transcript.text, vocab=vocab, unk_token_id=unk_id
        )

        if norm.total_words == 0 or not norm.spoken_words:
            return Alignment(
                start=0.0,
                end=0.0,
                words=[],
                status="failed",
                method=f"ctc_{self._boundary_mode}",
                reason="empty_transcript",
                normalized_text=norm.normalized_text,
                total_words=norm.total_words,
                supported_words=0,
            )

        supported = norm.supported_words
        oov = norm.oov_words
        oov_indices = [w.original_index for w in oov]
        oov_char_map = {w.original_index: w.oov_chars for w in oov if w.oov_chars}

        if not supported:
            return Alignment(
                start=0.0,
                end=0.0,
                words=[],
                status="failed",
                method=f"ctc_{self._boundary_mode}",
                failed_words=oov_indices,
                oov_words=oov_indices,
                oov_chars=oov_char_map,
                reason="all_words_oov",
                normalized_text=norm.normalized_text,
                total_words=len(norm.spoken_words),
                supported_words=0,
            )

        emission = self._get_emission(audio)
        num_frames = int(emission.shape[1])
        if num_frames <= 0:
            return Alignment(
                start=0.0,
                end=0.0,
                words=[],
                status="failed",
                method=f"ctc_{self._boundary_mode}",
                reason="zero_emission_frames",
                normalized_text=norm.normalized_text,
                total_words=len(norm.spoken_words),
                supported_words=len(supported),
            )

        if self._frame_map_mode == "ratio":
            frame_sec = audio_duration / float(num_frames)
        else:
            frame_sec = self._frame_stride_sec

        try:
            words, total_score = self._align_supported_words(
                emission=emission,
                supported_words=supported,
                oov_indices_set=set(oov_indices),
                total_original_words=norm.total_words,
                vocab=vocab,
                blank_id=self._blank_id,
                frame_sec=frame_sec,
                audio_duration=audio_duration,
                audio=audio,
            )
        except Exception as exc:
            log.warning("Forced alignment failed for %s: %s", wav_path, exc)
            return Alignment(
                start=0.0,
                end=0.0,
                words=[],
                status="failed",
                method=f"ctc_{self._boundary_mode}",
                failed_words=[w.original_index for w in norm.spoken_words],
                oov_words=oov_indices,
                oov_chars=oov_char_map,
                reason=f"forced_align_error: {exc}",
                normalized_text=norm.normalized_text,
                total_words=len(norm.spoken_words),
                supported_words=len(supported),
            )

        status: Literal["ok", "partial", "failed"] = "partial" if oov_indices else "ok"
        reason = "partial_oov" if oov_indices else None
        start = words[0].start if words else 0.0
        end = words[-1].end if words else 0.0

        return Alignment(
            start=start,
            end=end,
            words=words,
            status=status,
            method=f"ctc_{self._boundary_mode}",
            score=total_score,
            failed_words=oov_indices,
            oov_words=oov_indices,
            oov_chars=oov_char_map,
            reason=reason,
            normalized_text=norm.normalized_text,
            total_words=len(norm.spoken_words),
            supported_words=len(supported),
        )

    def _get_emission(self, audio: torch.Tensor) -> torch.Tensor:
        """Return log-softmax emission of shape (1, T, C)."""
        assert self._processor is not None and self._model is not None
        inputs = self._processor(
            audio.numpy(), sampling_rate=_ALIGNER_SR, return_tensors="pt"
        )
        input_values = inputs.input_values.to(self._device)
        with torch.inference_mode():
            logits = self._model(input_values).logits
        return torch.nn.functional.log_softmax(logits, dim=-1)

    def _run_forced_align(
        self,
        emission: torch.Tensor,
        token_ids: list[int],
        blank_id: int,
    ) -> tuple[list[TokenSpan], float]:
        targets = torch.tensor([token_ids], dtype=torch.int32, device=self._device)
        input_lengths = torch.tensor([emission.shape[1]], dtype=torch.int32, device=self._device)
        target_lengths = torch.tensor([len(token_ids)], dtype=torch.int32, device=self._device)

        use_ta = self._backend == "torchaudio" or (
            self._backend == "auto" and hasattr(TAF, "forced_align")
        )
        if use_ta:
            aligned_tokens, scores = TAF.forced_align(
                emission,
                targets,
                input_lengths=input_lengths,
                target_lengths=target_lengths,
                blank=blank_id,
            )
            raw_spans = TAF.merge_tokens(aligned_tokens[0], scores[0], blank=blank_id)
            spans = [
                TokenSpan(
                    token=int(sp.token),
                    start=int(sp.start),
                    end=int(sp.end),
                    score=float(sp.score),
                )
                for sp in raw_spans
            ]
            total_score = float(scores[0].sum().item())
            return spans, total_score

        aligned_tokens, scores = ctc_forced_align(
            emission,
            targets,
            input_lengths=input_lengths,
            target_lengths=target_lengths,
            blank=blank_id,
        )
        spans = viterbi_merge_tokens(aligned_tokens[0], scores[0], blank=blank_id)
        total_score = float(scores[0].sum().item())
        return spans, total_score

    def _align_supported_words(
        self,
        emission: torch.Tensor,
        supported_words: list,
        oov_indices_set: set[int],
        total_original_words: int,
        vocab: dict[str, int],
        blank_id: int,
        frame_sec: float,
        audio_duration: float,
        audio: torch.Tensor,
    ) -> tuple[list[WordSpan], float]:
        sep_id = vocab.get("|")
        if sep_id is None:
            raise RuntimeError("Vocabulary missing word delimiter '|'")

        # Build target sequence with exact per-word target-index slices
        ids: list[int] = []
        slices: list[tuple[int, int]] = []
        for i, nw in enumerate(supported_words):
            if i > 0:
                ids.append(sep_id)
            s = len(ids)
            ids.extend(nw.token_ids)
            slices.append((s, len(ids)))

        if self._edge_mode in ("leading", "both"):
            ids = [sep_id] + ids
            slices = [(s + 1, e + 1) for s, e in slices]
        if self._edge_mode in ("trailing", "both"):
            ids = ids + [sep_id]

        spans, total_score = self._run_forced_align(emission, ids, blank_id)

        if len(spans) != len(ids):
            raise RuntimeError(
                f"Span count ({len(spans)}) != target length ({len(ids)}); "
                f"cannot guarantee target-index word mapping"
            )

        # Verify each non-separator span matches the expected target token ID
        for idx, (sp, expected_id) in enumerate(zip(spans, ids)):
            if sp.token != expected_id:
                raise RuntimeError(
                    f"Span token mismatch at index {idx}: got {sp.token}, expected {expected_id}"
                )

        n_spans = len(spans)
        n_frames = int(emission.shape[1])
        blank_probs = emission[0, :, blank_id].exp().detach().cpu().numpy()
        result: list[WordSpan] = []

        for word_pos, (nw, (s, e)) in enumerate(zip(supported_words, slices)):
            start_frame = float(spans[s].start)
            char_end_frame = float(spans[e - 1].end)

            prev_orig_idx = supported_words[word_pos - 1].original_index if word_pos > 0 else -1
            next_orig_idx = (
                supported_words[word_pos + 1].original_index
                if word_pos + 1 < len(supported_words)
                else total_original_words
            )
            oov_before = any(idx in oov_indices_set for idx in range(prev_orig_idx + 1, nw.original_index))
            oov_after = any(idx in oov_indices_set for idx in range(nw.original_index + 1, next_orig_idx))

            has_prev_sep = (not oov_before) and s > 0 and spans[s - 1].token == sep_id
            has_next_sep = (not oov_after) and e < n_spans and spans[e].token == sep_id

            if self._boundary_mode in ("char", "char_vad"):
                # Character-emission boundaries for every word; ``char_vad`` then
                # adds the bounded final-word acoustic tail refinement below.
                end_frame = char_end_frame
            elif self._boundary_mode in ("endsep", "final_vad"):
                end_frame = float(spans[e].start) if has_next_sep else char_end_frame
            elif self._boundary_mode == "final_posterior":
                if has_next_sep:
                    end_frame = float(spans[e].start)
                elif word_pos == len(supported_words) - 1 and not oov_after:
                    # Scan forward from char_end_frame while non-blank emission persists
                    f_cur = int(char_end_frame)
                    f_lim = min(n_frames, f_cur + 18)
                    last_active = f_cur
                    gap = 0
                    for f_idx in range(f_cur, f_lim):
                        if blank_probs[f_idx] < 0.85:
                            last_active = f_idx + 1
                            gap = 0
                        else:
                            gap += 1
                            if gap > 1:
                                break
                    end_frame = float(max(char_end_frame, last_active))
                else:
                    end_frame = char_end_frame
            elif self._boundary_mode == "endmid":
                end_frame = (
                    (char_end_frame + float(spans[e].start)) / 2.0
                    if has_next_sep
                    else char_end_frame
                )
            elif self._boundary_mode == "sep":
                if has_prev_sep:
                    start_frame = float(spans[s - 1].end)
                end_frame = float(spans[e].start) if has_next_sep else char_end_frame
            elif self._boundary_mode == "mid":
                if has_prev_sep:
                    start_frame = (start_frame + float(spans[s - 1].end)) / 2.0
                end_frame = (
                    (char_end_frame + float(spans[e].start)) / 2.0
                    if has_next_sep
                    else char_end_frame
                )
            else:
                raise ValueError(f"Unknown boundary_mode: {self._boundary_mode}")

            start_sec = max(0.0, min(start_frame * frame_sec, audio_duration))
            end_sec = max(0.0, min(end_frame * frame_sec, audio_duration))

            # Optional bounded local acoustic refinement on final word only
            if (
                self._boundary_mode in ("final_vad", "char_vad")
                and word_pos == len(supported_words) - 1
                and not has_next_sep
                and not oov_after
            ):
                end_sec = self._refine_final_end_acoustic(
                    audio=audio,
                    start_sec=start_sec,
                    char_end_sec=end_sec,
                    audio_duration=audio_duration,
                )

            if end_sec <= start_sec:
                end_sec = min(audio_duration, start_sec + max(frame_sec, 0.001))

            word_scores = [spans[k].score for k in range(s, e)]
            mean_score = sum(word_scores) / len(word_scores) if word_scores else 0.0

            result.append(
                WordSpan(
                    word=nw.original_word,
                    start=round(start_sec, 4),
                    end=round(end_sec, 4),
                    score=round(mean_score, 4),
                    original_index=nw.original_index,
                    status="ok",
                )
            )

        # Enforce strict monotonic non-overlapping bounds within [0.0, audio_duration]
        for i in range(len(result) - 1):
            if result[i].end > result[i + 1].start:
                mid = round((result[i].end + result[i + 1].start) / 2.0, 4)
                if mid > result[i].start and mid < result[i + 1].end:
                    result[i].end = mid
                    result[i + 1].start = mid
                else:
                    result[i].end = min(result[i].end, result[i + 1].start)

        return result, total_score

    @staticmethod
    def _refine_final_end_acoustic(
        audio: torch.Tensor,
        start_sec: float,
        char_end_sec: float,
        audio_duration: float,
        max_ext_sec: float = 0.35,
        hop_sec: float = 0.01,
        win_sec: float = 0.025,
        max_gap_sec: float = 0.06,
    ) -> float:
        """Bounded local acoustic tail extension for the final word only.

        Searches forward from ``char_end_sec`` up to ``min(audio_duration, char_end_sec + max_ext_sec)``
        using short-time RMS energy relative to the utterance's 10th-percentile noise floor and
        95th-percentile speech peak. Stops if silence exceeds ``max_gap_sec``.
        """
        wav = audio.numpy().astype(np.float64, copy=False)
        hop = int(round(hop_sec * _ALIGNER_SR))
        win = int(round(win_sec * _ALIGNER_SR))
        if len(wav) < win or hop <= 0:
            return char_end_sec

        # Vectorized short-time RMS (same windows as the old Python loop, far cheaper).
        frames = np.lib.stride_tricks.sliding_window_view(wav, win)[::hop]
        rms = np.sqrt(np.mean(frames ** 2, axis=1, dtype=np.float64))
        if rms.size == 0:
            return char_end_sec

        noise = float(np.percentile(rms, 10))
        peak = float(np.percentile(rms, 95))
        thr = max(noise * 3.0, 0.015 * peak, 1e-4)

        search_start = max(start_sec, char_end_sec - 0.02)
        search_end = min(audio_duration, char_end_sec + max_ext_sec)
        ia = max(0, int(search_start / hop_sec))
        ib = min(len(rms), int(search_end / hop_sec) + 1)
        if ib <= ia:
            return char_end_sec

        voiced = np.where(rms[ia:ib] > thr)[0] + ia
        if voiced.size == 0:
            return char_end_sec

        # Require voiced tail to connect close to char_end_sec
        if voiced[0] * hop_sec - char_end_sec > 0.15:
            return char_end_sec

        last_v = int(voiced[0])
        for v in voiced[1:]:
            if (int(v) - last_v) * hop_sec > max_gap_sec:
                break
            last_v = int(v)

        refined = min(audio_duration, (last_v + 1) * hop_sec + win_sec * 0.5)
        return max(char_end_sec, refined)

"""Recording batched streaming generator.

RecordingGenerator.run() is fast_suite.BatchModel.run() step for step (same Mimi encode / first-frame
reset / input-EOS marker / LMGen.step / decode / stop rules / RNG use), plus recording through
LMGen's own hooks, which use no RNG, so outputs are identical to BatchModel for the same weights,
settings and seed (P1 checks this). Recorded per loop index k (= sampling step s):

  in_codes[b, :, k]  the 16 Mimi codes fed to LMGen.step at step k (after the input-EOS marker)
  text[b, k]         text token sampled at step k        (belongs to output frame k)
  audio[b, :, k]     16 audio tokens sampled at step k   (semantic: frame k; acoustic: frame k - 2)

The frame RETURNED at loop k carries text sampled at step k - 2 (max delay 2); fast_suite stamps
its word with k. So the word time of a text token sampled at step s is (s + TEXT_LAG) * 0.08 +
0.0248 with TEXT_LAG = max_delay - delays[0] (see step_time()).
"""
from __future__ import annotations

import json
import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .common import FRAME, FRAME_S, OFFSET_S, SR

MAX_TAIL_S, TAIL_STOP_SILENCE_S, SPEECH_RMS = 30.0, 3.0, 1e-3   # = fast_suite


def text_lag(delays) -> int:
    return int(max(delays)) - int(delays[0])


def step_time(s, delays) -> float:
    """Time of sampling step s on the word-time clock (a text token sampled at s is stamped here)."""
    return (s + text_lag(delays)) * FRAME_S + OFFSET_S


def load_model_folder(model_dir, device="cuda"):
    """(CheckpointInfo, lm, mimi, tokenizer) exactly as fast_suite.BatchModel loads a folder."""
    import torch
    from moshi.models import loaders
    d = Path(model_dir).resolve()
    cfg = json.loads((d / "config.json").read_text())

    def loc(k, dflt):
        v = cfg.get(k, dflt)
        return (d / v) if v and (d / v).exists() else v

    info = loaders.CheckpointInfo.from_hf_repo("kyutai/hibiki-zero-3b-pytorch-bf16", loc("moshi_name", "model.safetensors"),
                                               loc("mimi_name", None), loc("tokenizer_name", None),
                                               config_path=d / "config.json")
    mimi = info.get_mimi(device=device)
    tok = info.get_text_tokenizer()
    lm = info.get_moshi(device=device, dtype=torch.bfloat16, fuse_lora=True)
    return info, lm, mimi, tok


class RecordingGenerator:
    def __init__(self, info, lm, mimi, tok, batch, gen_config, capture_logprobs=False, persistent=True):
        import torch
        from moshi.models import LMGen
        from moshi.run_inference import get_condition_tensors
        self.torch, self.B, self.info, self.lm, self.mimi, self.tok = torch, batch, info, lm, mimi, tok
        self.gen_config = dict(gen_config)
        self.delays = list(lm.delays)
        self.capture = capture_logprobs
        self.persistent = persistent       # False (trainer): LMGen streams only inside run(), so the same
        cond = get_condition_tensors(info.model_type, lm, batch_size=batch, cfg_coef=1)
        self._rec = None
        hooks = dict(on_text_hook=self._on_text, on_audio_hook=self._on_audio)
        if capture_logprobs:
            hooks["on_text_logits_hook"] = self._on_text_logits
            self._wrap_depformer()
        self.gen = LMGen(lm, cfg_coef=1, condition_tensors=cond, **hooks, **self.gen_config)
        self.eos = tok.eos_id()
        if self.mimi._streaming_state is None:   # a 2nd generator on the same Mimi (smoke P2) reuses it
            self.mimi.streaming_forever(batch)  # lm can run full-sequence training forwards between runs;
        if persistent:                      # CUDA graphs are re-captured per run (fresh LMGen state)
            self.gen.streaming_forever(batch)

    @classmethod
    def from_folder(cls, model_dir, batch, gen_overrides=None, greedy=False, capture_logprobs=False):
        info, lm, mimi, tok = load_model_folder(model_dir)
        cfg = dict(info.lm_gen_config)
        cfg.update({k: v for k, v in (gen_overrides or {}).items() if v is not None})
        if greedy:
            cfg["temp"] = 0.0
            cfg["temp_text"] = 0.0
        return cls(info, lm, mimi, tok, batch, cfg, capture_logprobs)

    # ---------------------------------------------------------------- hooks (no RNG use)
    def _on_text(self, text_token):
        if self._rec is not None:
            self._rec["text"][:, self._rec["k"]] = text_token

    def _on_audio(self, audio_tokens):
        if self._rec is not None:
            self._rec["audio"][:, :, self._rec["k"]] = audio_tokens

    def _on_text_logits(self, logits):          # test-only (P2): [B, 1, 1, card]
        if self._rec is not None:
            self._rec["text_logits"].append(logits[:, 0, 0].float().clone())

    def _wrap_depformer(self):
        """Test-only (P2): capture the depformer logits per codebook (needs CUDA graphs off)."""
        lm = self.lm
        orig = lm.forward_depformer

        def wrapped(cb_index, sequence, transformer_out):
            logits = orig(cb_index, sequence, transformer_out)
            if self._rec is not None:
                self._rec["audio_logits"].append(logits[:, 0, 0].float().clone())
            return logits
        lm.forward_depformer = wrapped

    # ---------------------------------------------------------------- generation
    def run(self, wavs, seed, keep_audio=False):
        torch, B = self.torch, self.B
        from moshi.utils.compile import no_cuda_graph
        ctx = no_cuda_graph() if self.capture else nullcontext()
        stream = nullcontext() if self.persistent else self.gen.streaming(B)
        with torch.inference_mode(), ctx, stream:
            n = len(wavs)
            assert n <= B
            nf = [int(math.ceil(len(w) / FRAME)) for w in wavs] + [1] * (B - n)
            buf = np.zeros((B, max(nf) * FRAME), np.float32)
            for i, w in enumerate(wavs):
                buf[i, :len(w)] = w
            max_k = max(nf) + int(MAX_TAIL_S / FRAME_S)
            dev = next(self.lm.parameters()).device
            self._rec = dict(k=0, text=torch.zeros(B, max_k, dtype=torch.long, device=dev),
                             audio=torch.zeros(B, 16, max_k, dtype=torch.long, device=dev),
                             in_codes=torch.zeros(B, 16, max_k, dtype=torch.long, device=dev),
                             text_logits=[], audio_logits=[])
            torch.manual_seed(seed)
            self.mimi.reset_streaming()
            self.gen.reset_streaming()
            texts = [[] for _ in range(B)]
            rms = [[] for _ in range(B)]
            audio = [[] for _ in range(B)]
            since_eos = [None] * B
            last_speech = [f - 1 for f in nf]
            stop = ["max_tail"] * B
            done = [i >= n for i in range(B)]
            steps = [0] * B
            skip, k = 1, 0
            while k < max_k and not all(done):
                frame = buf[:, k * FRAME:(k + 1) * FRAME] if (k + 1) * FRAME <= buf.shape[1] else np.zeros((B, FRAME), np.float32)
                codes = self.mimi.encode(torch.from_numpy(np.ascontiguousarray(frame)).to(dev)[:, None, :])
                if skip:
                    self.mimi.reset_streaming()
                    skip -= 1
                rows = [i for i in range(B) if k == nf[i]]
                if rows:
                    codes[rows] = self.mimi.cardinality
                for c in range(codes.shape[-1]):
                    self._rec["k"] = k
                    self._rec["in_codes"][:, :, k] = codes[:, :16, c]
                    t = self.gen.step(codes[:, :, c:c + 1])
                    if t is None:
                        continue
                    pcm = self.mimi.decode(t[:, 1:]).float()
                    r = pcm.pow(2).mean(dim=tuple(range(1, pcm.dim()))).sqrt().cpu().numpy()
                    tids = t[:, 0, 0].cpu().tolist()
                    for i in range(B):
                        if done[i]:
                            continue
                        rms[i].append((k, round(float(r[i]), 5)))
                        if keep_audio:
                            audio[i].append(pcm[i].reshape(-1).cpu().numpy())
                        if r[i] > SPEECH_RMS:
                            last_speech[i] = max(last_speech[i], k)
                        if tids[i] == self.eos and since_eos[i] is None:
                            since_eos[i] = 0
                        elif tids[i] not in (0, 3):
                            texts[i].append((k, self.tok.id_to_piece(tids[i]).replace("▁", " ")))
                for i in range(B):
                    if done[i]:
                        continue
                    if since_eos[i] is not None:
                        since_eos[i] += 1
                    if k + 1 >= nf[i]:
                        if since_eos[i] is not None and since_eos[i] >= 3:
                            done[i], stop[i], steps[i] = True, "model_finished", k + 1
                        elif (k - last_speech[i]) * FRAME_S >= TAIL_STOP_SILENCE_S:
                            done[i], stop[i], steps[i] = True, "output_silent_after_input_end", k + 1
                k += 1
            for i in range(n):
                steps[i] = steps[i] or k
            rec = self._rec
            self._rec = None
            text_np = rec["text"][:, :k].cpu().numpy()
            audio_np = rec["audio"][:, :, :k].cpu().numpy()
            in_np = rec["in_codes"][:, :, :k].cpu().numpy()
            out = []
            for i in range(n):
                s = steps[i]
                out.append(dict(texts=texts[i], rms=rms[i], stop=stop[i], steps=s, n_frames=nf[i],
                                text=text_np[i, :s].astype(np.int32), audio=audio_np[i, :, :s].astype(np.int16),
                                in_codes=in_np[i, :, :s].astype(np.int16)))
                if keep_audio:
                    out[i]["_audio"] = np.concatenate(audio[i]) if audio[i] else np.zeros(0, np.float32)
            if self.capture:
                out_capture = self._captured_logprobs(rec, k, text_np, audio_np)
                for i in range(n):
                    s = steps[i]
                    out[i]["gen_lp_text"] = out_capture[0][i, :s]
                    out[i]["gen_lp_audio"] = out_capture[1][i, :, :s]
            return out

    def _captured_logprobs(self, rec, k, text_np, audio_np):
        """Sampling-consistent log-probs of the sampled tokens from logits captured in the generator."""
        torch = self.torch
        from .logprob import sampled_logprob
        tl = torch.stack(rec["text_logits"][:k], dim=1)                 # [B, k, card]
        al = torch.stack(rec["audio_logits"][:16 * k], dim=1)           # [B, 16k, card]
        al = al.view(al.shape[0], k, 16, -1).permute(0, 2, 1, 3)        # [B, 16, k, card]
        tt = torch.from_numpy(text_np).to(tl.device).long()
        at = torch.from_numpy(audio_np).to(al.device).long()
        g = self.gen_config
        lp_t = sampled_logprob(tl, tt, g.get("temp_text", 0.7), g.get("top_k_text", 25))
        lp_a = sampled_logprob(al, at, g.get("temp", 0.8), g.get("top_k", 250))
        return lp_t.cpu().numpy(), lp_a.cpu().numpy()


def words_with_times(texts):
    """= fast_suite.words_with_times: [[word, time_s], ...] from (k, piece) pairs."""
    words = []
    for k, piece in texts:
        t = k * FRAME_S + OFFSET_S
        if piece.startswith(" ") or not words:
            for w in piece.split():
                words.append([w, t])
        else:
            parts = piece.split()
            if parts:
                words[-1][0] += parts[0]
                words += [[w, t] for w in parts[1:]]
    return words


def load_wav(path, prepend=None):
    """Mono float32 at 24 kHz (fast_suite.load_audio), optionally with a noise array prepended."""
    import soundfile as sf
    import soxr
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = data.mean(axis=1)
    x = soxr.resample(x, sr, SR, quality="HQ").astype(np.float32) if sr != SR else x
    if prepend is not None and len(prepend):
        x = np.concatenate([prepend.astype(np.float32), x])
    return x

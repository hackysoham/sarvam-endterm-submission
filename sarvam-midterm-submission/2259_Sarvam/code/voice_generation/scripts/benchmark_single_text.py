"""Benchmark a single text through the Mr-Meeseks voice cloning pipeline."""
import time
import sys
from pathlib import Path
import numpy as np

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
import torch
import soundfile as sf

from meeseks.config import load_config
from meeseks.text.rules import text_issues
from meeseks.text.normalize import normalize_whisper_to_devanagari
from meeseks.text.match import check_clip
from meeseks.quality.keep_rule import decide
from meeseks.audio.checks import trim_silence_and_tails, is_silent_or_invalid_len, check_speaking_rate
from meeseks.audio.convert import write_wav16, read_audio
from meeseks.voices.bank import load_bank, Reference
from meeseks.tts.omnivoice import OmniVoiceSynthesizer
from meeseks.asr.whisper import WhisperASR

def main():
    print("=" * 70)
    print("MR-MEESEKS: BENCHMARKING SINGLE TEXT THROUGH VOICE CLONING PIPELINE")
    print("=" * 70)

    # 1. Input text and reference voice
    sample_text = "मैं एचडीएफसी बैंक में नया बचत खाता खुलवाना चाहता हूँ, कृपया प्रक्रिया समझाइए।"
    critical_keys = ["एचडीएफसी बैंक", "बचत खाता"]
    
    print(f"\n[1] Input Text: {sample_text}")
    print(f"    Critical Keys: {critical_keys}")
    
    issues = text_issues(sample_text)
    if issues:
        print(f"    Text validation failed: {issues}")
        return
    print("    Section 5.2 Text Validation: PASSED (0 Latin, 0 digits, valid punctuation)")

    # 2. Reference Voice
    refs = load_bank("data/bank/bank.csv")
    ref_voice = refs[0]
    print(f"\n[2] Reference Voice Selected:")
    print(f"    ID: {ref_voice.id}")
    print(f"    Speaker: {ref_voice.speaker} ({ref_voice.gender}, {ref_voice.native_language})")
    print(f"    Reference Audio: {ref_voice.file} ({ref_voice.duration:.2f}s)")
    print(f"    Reference Transcript: {ref_voice.text[:60]}...")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"\n[3] Hardware Execution Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # 3. Model Initialization
    print("\n[4] Initializing OmniVoice TTS model...")
    t0 = time.perf_counter()
    tts = OmniVoiceSynthesizer(model_name="k2-fsa/OmniVoice", device=device)
    tts_init_time = time.perf_counter() - t0
    print(f"    OmniVoice loaded in {tts_init_time:.2f}s")

    # 4. Voice Clone Prompt Pre-caching
    print("\n[5] Stage 3A: Voice Clone Prompt Extraction & Caching...")
    t0 = time.perf_counter()
    prompt = tts.get_voice_clone_prompt(ref_voice.file, ref_voice.text)
    prompt_extract_time = time.perf_counter() - t0
    print(f"    Voice clone prompt extracted and cached in {prompt_extract_time:.3f}s")

    # Subsequent fetch (from cache)
    t0 = time.perf_counter()
    prompt_cached = tts.get_voice_clone_prompt(ref_voice.file, ref_voice.text)
    cached_fetch_time = time.perf_counter() - t0
    print(f"    Cached prompt fetch latency: {cached_fetch_time*1000:.3f} ms (Speedup: {prompt_extract_time / max(cached_fetch_time, 1e-6):.1f}x)")

    # 5. TTS Synthesis (Autoregressive Generation)
    print("\n[6] Stage 3B: Autoregressive Synthesis...")
    t0 = time.perf_counter()
    raw_audio = tts.synthesize(sample_text, ref_voice.file, ref_voice.text, seed=42)
    synthesis_time = time.perf_counter() - t0
    raw_dur = len(raw_audio) / 24000.0
    rtf_tts = synthesis_time / raw_dur
    print(f"    Raw audio generated: {raw_dur:.2f}s in {synthesis_time:.3f}s (RTF: {rtf_tts:.3f})")

    # 6. Audio DSP Conditioning
    print("\n[7] Stage 4: Audio DSP Conditioning (Silence Trimming & Boundary Fades)...")
    t0 = time.perf_counter()
    conditioned_audio = trim_silence_and_tails(
        raw_audio, sr=24000, db_thresh=-28.0, margin_ms=120, fade_ms=5, lead_silence_ms=50, tail_silence_ms=100
    )
    dsp_time = time.perf_counter() - t0
    final_dur = len(conditioned_audio) / 24000.0
    print(f"    DSP completed in {dsp_time*1000:.2f} ms")
    print(f"    Final audio duration: {final_dur:.2f}s (Lead: 50ms, Tail: 100ms silence)")

    # Save output WAV immediately
    out_dir = Path("outputs/benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / "sample_cloned.wav"
    write_wav16(out_wav, conditioned_audio, sr=24000)
    print(f"    Audio saved to: {out_wav}")
    info = sf.info(str(out_wav))
    print(f"    WAV Verification: {info.channels} channel (Mono), {info.samplerate} Hz, {info.subtype}")

    # 7. Quality Checks
    print("\n[8] Stage 5: Multi-Gate QA Filter...")
    # Gate 1: Physical Sanity
    silent_or_bad, len_reason = is_silent_or_invalid_len(conditioned_audio, sr=24000, min_sec=0.3, max_sec=60.0)
    print(f"    Gate 1 (Physical Sanity): {'PASS' if not silent_or_bad else 'FAIL (' + len_reason + ')'}")

    # Gate 2: Speaking Rate Ratio
    rate_ok, rate_ratio, rate_reason = check_speaking_rate(sample_text, final_dur, ref_voice.text, ref_voice.duration)
    print(f"    Gate 2 (Speaking Rate): {'PASS' if rate_ok else 'FAIL'} (Ratio: {rate_ratio:.2f}, Status: {rate_reason})")

    # Gate 3: Whisper ASR Check
    print("    Gate 3: Loading Whisper Large-v3 ASR...")
    t0 = time.perf_counter()
    asr = WhisperASR(model_name="openai/whisper-large-v3", language="hindi", device=device)
    asr_init_time = time.perf_counter() - t0
    print(f"    Whisper Large-v3 loaded in {asr_init_time:.2f}s")

    t0 = time.perf_counter()
    raw_hyp = asr.transcribe(conditioned_audio, sr=24000)
    asr_time = time.perf_counter() - t0
    rtf_asr = asr_time / final_dur
    print(f"    Whisper Transcribed in {asr_time:.3f}s (RTF: {rtf_asr:.3f})")
    print(f"    Whisper Raw Heard: \"{raw_hyp}\"")

    # Gate 4: Whisper Normalization & Transcript Check
    chk = check_clip(sample_text, critical_keys, raw_hyp)
    matched = [k for k, h in zip(critical_keys, chk.get("hits", [])) if h]
    print(f"    Normalized Hyp   : \"{chk['hyp']}\"")
    print(f"    Character Error Rate (CER): {chk['cer']:.4f} ({chk['cer']*100:.2f}%)")
    print(f"    Keys Found: {chk['keys_found']}/{chk['keys_total']} (Matched: {matched})")

    # Gate 5: Keep Rule Decision
    keep, reason = decide(chk)
    print(f"    Keep Rule Decision: {'ACCEPTED' if keep else 'REJECTED'} (Reason: {reason})")

    total_pipeline_time = synthesis_time + dsp_time + asr_time
    total_rtf = total_pipeline_time / final_dur
    print("\n" + "=" * 70)
    print("BENCHMARK EXECUTION SUMMARY (PER CLIP)")
    print("=" * 70)
    print(f"Speech Duration Generated : {final_dur:.2f} s")
    print(f"TTS Synthesis Time        : {synthesis_time:.3f} s (RTF: {rtf_tts:.3f})")
    print(f"DSP & Trimming Time       : {dsp_time*1000:.2f} ms")
    print(f"Whisper QA Audit Time     : {asr_time:.3f} s (RTF: {rtf_asr:.3f})")
    print(f"Total Clip Processing Time: {total_pipeline_time:.3f} s")
    print(f"Effective Real-Time Factor: {total_rtf:.3f}x")
    print("=" * 70)

if __name__ == "__main__":
    main()

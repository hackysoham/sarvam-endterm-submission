"""Seeded waveform augmentation for the Hindi (source) side of training pairs.

Ported from the team's ``s2s_dynamic_augmenter.py`` with these fixes:

* 24 kHz is the default sample rate (the pipeline's audio rate); time stretch
  no longer hard-codes 16 kHz.
* the ``brown_drone`` noise branch returned an undefined variable and crashed.
* every random draw comes from a caller-supplied ``numpy.random.Generator``,
  so an augmented clip is reproducible from ``(seed, pair_id, variant)``.
* time stretch and time shift are disabled by default and refused unless
  ``allow_timing_changes=True``: they move the Hindi timeline while the
  silence-scheduled English target stays fixed, which breaks the
  Hindi->English lag the target was built for.

Only the Hindi source is ever augmented. The English target must stay the
original Bulbul ``shubh`` audio.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import signal


TIMING_AUGMENTATIONS = ("time_stretch", "time_shift")

DEFAULT_AUGMENT_CONFIG: dict[str, Any] = {
    "sample_rate": 24_000,
    # Number of concurrent augmentations per clip.
    "category_probs": {0: 0.20, 1: 0.35, 2: 0.30, 3: 0.12, 4: 0.03},
    # time_stretch / time_shift are 0: see module docstring.
    "individual_weights": {
        "noise": 0.23,
        "gain": 0.17,
        "rir": 0.17,
        "time_stretch": 0.0,
        "time_shift": 0.0,
        "bandpass": 0.10,
        "time_mask": 0.06,
        "polarity": 0.03,
    },
    "preferred_combinations": {
        2: {
            ("gain", "noise"): 0.35,
            ("rir", "noise"): 0.35,
            ("noise", "bandpass"): 0.20,
            "other_random": 0.10,
        },
        3: {
            ("gain", "rir", "noise"): 0.45,
            ("rir", "noise", "bandpass"): 0.35,
            "other_random": 0.20,
        },
    },
    "params": {
        "noise": {
            "snr_min_db": 5.0,
            "snr_max_db": 20.0,
            "burst_prob": 0.50,
            "min_burst_ms": 350,
            "max_burst_ms": 1200,
            "types": ["pink", "brown_drone", "electric_buzz", "radio_static", "rain_ambient", "white"],
            "type_weights": [0.30, 0.25, 0.15, 0.15, 0.10, 0.05],
        },
        # Quiet end widened to Moshi's -24 dB (Moshi §4.4); loud end kept at
        # +6 dB because louder settings clip 16-bit audio.
        "gain": {"min_db": -24.0, "max_db": 6.0},
        "rir": {
            "min_rt60": 0.15,
            "max_rt60": 0.50,
            "min_direct_ratio": 0.55,
            "max_direct_ratio": 0.85,
        },
        "time_stretch": {"min_rate": 0.85, "max_rate": 1.18},
        "time_shift": {"min_ms": -250, "max_ms": 250, "mode": "pad"},
        # Telephone-like band limit.
        "bandpass": {
            "min_low_hz": 250.0,
            "max_low_hz": 400.0,
            "min_high_hz": 3000.0,
            "max_high_hz": 3800.0,
        },
        "time_mask": {
            "num_masks_min": 1,
            "num_masks_max": 4,
            "min_mask_ms": 15,
            "max_mask_ms": 50,
        },
    },
}


def _probabilities(weights: Sequence[float]) -> np.ndarray:
    array = np.asarray(weights, dtype=np.float64)
    total = array.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("augmentation weights must have a positive finite sum")
    return array / total


class AudioTransforms:
    """Transforms on 1D float32 arrays in [-1, 1]; all randomness via ``rng``."""

    @staticmethod
    def generate_noise(noise_type: str, num_samples: int, sr: int, rng: np.random.Generator) -> np.ndarray:
        t = np.arange(num_samples) / sr
        if noise_type == "pink":
            white = rng.normal(0, 1, num_samples)
            spectrum = np.fft.rfft(white)
            freqs = np.fft.rfftfreq(num_samples)
            freqs[0] = 1e-5
            noise = np.fft.irfft(spectrum / np.sqrt(freqs), n=num_samples)
        elif noise_type == "brown_drone":
            drone = 0.7 * np.sin(2 * np.pi * 90 * t) + 0.5 * np.sin(2 * np.pi * 180 * t)
            b, a = signal.butter(3, 400.0 / (0.5 * sr), btype="low")
            noise = signal.filtfilt(b, a, rng.normal(0, 1, num_samples)) + drone
        elif noise_type == "electric_buzz":
            buzz = (
                0.6 * np.sin(2 * np.pi * 150 * t)
                + 0.8 * np.sin(2 * np.pi * 300 * t)
                + 0.4 * np.sin(2 * np.pi * 450 * t)
            )
            noise = buzz + rng.normal(0, 0.2, num_samples)
        elif noise_type == "radio_static":
            b, a = signal.butter(3, 2200.0 / (0.5 * sr), btype="high")
            noise = signal.filtfilt(b, a, rng.normal(0, 1, num_samples))
        elif noise_type == "rain_ambient":
            b, a = signal.butter(3, [350.0 / (0.5 * sr), 2800.0 / (0.5 * sr)], btype="bandpass")
            noise = signal.filtfilt(b, a, rng.normal(0, 1, num_samples))
        else:
            noise = rng.normal(0, 1, num_samples)
        return (noise / (np.std(noise) + 1e-8)).astype(np.float32)

    @classmethod
    def apply_noise(cls, wav, sr, params, rng, custom_noise_pool=None):
        snr_db = rng.uniform(params["snr_min_db"], params["snr_max_db"])
        is_burst = rng.random() < params["burst_prob"]
        noise_type = str(rng.choice(params["types"], p=_probabilities(params["type_weights"])))

        sig_power = float(np.mean(wav**2)) or 1e-4
        desired_noise_power = sig_power / (10.0 ** (snr_db / 10.0))

        if custom_noise_pool:
            raw = custom_noise_pool[int(rng.integers(len(custom_noise_pool)))]
            if len(raw) < len(wav):
                raw = np.tile(raw, int(np.ceil(len(wav) / len(raw))))
            offset = int(rng.integers(0, len(raw) - len(wav) + 1))
            full_noise = raw[offset : offset + len(wav)]
        else:
            full_noise = cls.generate_noise(noise_type, len(wav), sr, rng)

        scale = np.sqrt(desired_noise_power / (np.mean(full_noise**2) + 1e-10))
        scaled_noise = full_noise * scale

        if not is_burst:
            augmented = wav + scaled_noise
        else:
            augmented = wav.copy()
            for _ in range(int(rng.integers(1, 3))):
                burst_ms = rng.uniform(params["min_burst_ms"], params["max_burst_ms"])
                burst_len = int((burst_ms / 1000.0) * sr)
                if len(wav) > burst_len:
                    start = int(rng.integers(0, len(wav) - burst_len))
                    fade_len = min(int(0.025 * sr), burst_len // 4)
                    window = np.ones(burst_len)
                    if fade_len > 0:
                        ramp = np.arange(fade_len) / fade_len
                        window[:fade_len] = 0.5 * (1 - np.cos(np.pi * ramp))
                        window[-fade_len:] = 0.5 * (1 + np.cos(np.pi * ramp))
                    augmented[start : start + burst_len] += scaled_noise[start : start + burst_len] * window
        return np.clip(augmented, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def apply_gain(wav, params, rng):
        gain_db = rng.uniform(params["min_db"], params["max_db"])
        return np.clip(wav * (10.0 ** (gain_db / 20.0)), -1.0, 1.0).astype(np.float32)

    @staticmethod
    def apply_rir(wav, sr, params, rng):
        rt60 = rng.uniform(params["min_rt60"], params["max_rt60"])
        direct_ratio = rng.uniform(params["min_direct_ratio"], params["max_direct_ratio"])
        rir_len = max(1, int(rt60 * sr))
        t = np.linspace(0, rt60, rir_len)
        rir = rng.normal(0, 1, rir_len) * np.exp(-6.908 * t / rt60)
        rir[0] = 1.0
        rir = rir / np.max(np.abs(rir))
        reverb = signal.fftconvolve(wav, rir, mode="full")[: len(wav)]
        augmented = direct_ratio * wav + (1.0 - direct_ratio) * reverb
        peak = np.max(np.abs(augmented))
        if peak > 0:
            augmented = augmented / peak * np.max(np.abs(wav))
        return augmented.astype(np.float32)

    @staticmethod
    def apply_time_shift(wav, sr, params, rng):
        shift_ms = rng.uniform(params["min_ms"], params["max_ms"])
        shift = int((shift_ms / 1000.0) * sr)
        if params.get("mode") == "wrap":
            return np.roll(wav, shift), shift_ms / 1000.0
        augmented = np.zeros_like(wav)
        if shift > 0:
            augmented[shift:] = wav[:-shift]
        elif shift < 0:
            augmented[:shift] = wav[-shift:]
        else:
            augmented = wav.copy()
        return augmented, shift_ms / 1000.0

    @staticmethod
    def apply_time_stretch(wav, sr, params, rng):
        import torch
        import torchaudio

        rate = float(rng.uniform(params["min_rate"], params["max_rate"]))
        tensor = torch.from_numpy(wav).unsqueeze(0).float()
        stretched = torchaudio.functional.speed(tensor, orig_freq=sr, factor=rate)[0]
        return stretched.squeeze(0).numpy().astype(np.float32), rate

    @staticmethod
    def apply_bandpass(wav, sr, params, rng):
        low_hz = rng.uniform(params["min_low_hz"], params["max_low_hz"])
        high_hz = rng.uniform(params["min_high_hz"], params["max_high_hz"])
        nyquist = 0.5 * sr
        b, a = signal.butter(4, [low_hz / nyquist, high_hz / nyquist], btype="bandpass")
        filtered = signal.filtfilt(b, a, wav).astype(np.float32)
        peak = np.max(np.abs(filtered))
        if peak > 0:
            filtered = filtered / peak * np.max(np.abs(wav))
        return filtered

    @staticmethod
    def apply_time_mask(wav, sr, params, rng):
        augmented = wav.copy()
        for _ in range(int(rng.integers(params["num_masks_min"], params["num_masks_max"] + 1))):
            mask_ms = rng.uniform(params["min_mask_ms"], params["max_mask_ms"])
            mask_len = int((mask_ms / 1000.0) * sr)
            if len(augmented) > mask_len:
                start = int(rng.integers(0, len(augmented) - mask_len))
                augmented[start : start + mask_len] = 0.0
        return augmented

    @staticmethod
    def apply_polarity(wav):
        return -1.0 * wav


def update_metadata_timestamps(obj, shift_sec=0.0, stretch_rate=1.0, precision=3):
    """Recursively rescale ``start``/``end``/``*_start``/``*_end``/``duration``."""

    def scale_time(value):
        return round(max(0.0, (float(value) / stretch_rate) + shift_sec), precision)

    if isinstance(obj, dict):
        updated = {}
        for key, value in obj.items():
            if key == "duration" and isinstance(value, (int, float)):
                updated[key] = round(float(value) / stretch_rate, 2)
            elif (
                key in ("start", "end") or key.endswith("_start") or key.endswith("_end")
            ) and isinstance(value, (int, float)):
                updated[key] = scale_time(value)
            else:
                updated[key] = update_metadata_timestamps(value, shift_sec, stretch_rate, precision)
        return updated
    if isinstance(obj, list):
        return [update_metadata_timestamps(item, shift_sec, stretch_rate, precision) for item in obj]
    return obj


class DynamicAugmenter:
    """Draw a random augmentation chain and apply it with a supplied RNG."""

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        custom_noise_pool: Sequence[np.ndarray] | None = None,
        allow_timing_changes: bool = False,
    ) -> None:
        self.cfg = copy.deepcopy(dict(config or DEFAULT_AUGMENT_CONFIG))
        self.sr = int(self.cfg["sample_rate"])
        self.custom_noise_pool = list(custom_noise_pool) if custom_noise_pool else None
        self.categories = [int(key) for key in self.cfg["category_probs"]]
        self.category_p = _probabilities(list(self.cfg["category_probs"].values()))
        self.aug_names = list(self.cfg["individual_weights"])
        self.aug_p = _probabilities(list(self.cfg["individual_weights"].values()))
        if not allow_timing_changes:
            enabled_timing = [
                name
                for name in TIMING_AUGMENTATIONS
                if self.cfg["individual_weights"].get(name, 0) > 0
                or any(
                    name in combo
                    for combos in self.cfg["preferred_combinations"].values()
                    for combo in combos
                    if combo != "other_random"
                )
            ]
            if enabled_timing:
                raise ValueError(
                    "Timing augmentations change the Hindi timeline relative to the fixed "
                    f"English target; disable {enabled_timing} or pass allow_timing_changes=True"
                )
        nonzero = int(np.count_nonzero(self.aug_p))
        if max(self.categories) > nonzero:
            raise ValueError("category_probs asks for more augmentations than have nonzero weight")

    def select_augmentations(self, rng: np.random.Generator) -> list[str]:
        count = int(rng.choice(self.categories, p=self.category_p))
        if count == 0:
            return []
        preferred = self.cfg["preferred_combinations"].get(count)
        if preferred:
            combos = list(preferred)
            chosen = combos[int(rng.choice(len(combos), p=_probabilities(list(preferred.values()))))]
            if chosen != "other_random":
                return list(chosen)
        picked = rng.choice(self.aug_names, size=count, replace=False, p=self.aug_p)
        return [str(name) for name in picked]

    def __call__(
        self,
        audio_array: np.ndarray,
        rng: np.random.Generator,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[np.ndarray, Any, list[str]]:
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator (seed it per clip)")
        wav = np.asarray(audio_array, dtype=np.float32)
        if wav.ndim != 1:
            raise ValueError("audio_array must be mono 1D")
        applied = self.select_augmentations(rng)
        if not applied:
            return wav.copy(), copy.deepcopy(metadata), ["clean"]

        wav = wav.copy()
        shift_sec = 0.0
        stretch_rate = 1.0
        params = self.cfg["params"]
        # Fixed order: timing -> polarity -> reverb -> filter -> mask -> noise -> gain.
        if "time_stretch" in applied:
            wav, rate = AudioTransforms.apply_time_stretch(wav, self.sr, params["time_stretch"], rng)
            stretch_rate *= rate
        if "time_shift" in applied:
            wav, shift = AudioTransforms.apply_time_shift(wav, self.sr, params["time_shift"], rng)
            shift_sec += shift
        if "polarity" in applied:
            wav = AudioTransforms.apply_polarity(wav)
        if "rir" in applied:
            wav = AudioTransforms.apply_rir(wav, self.sr, params["rir"], rng)
        if "bandpass" in applied:
            wav = AudioTransforms.apply_bandpass(wav, self.sr, params["bandpass"], rng)
        if "time_mask" in applied:
            wav = AudioTransforms.apply_time_mask(wav, self.sr, params["time_mask"], rng)
        if "noise" in applied:
            wav = AudioTransforms.apply_noise(wav, self.sr, params["noise"], rng, self.custom_noise_pool)
        if "gain" in applied:
            wav = AudioTransforms.apply_gain(wav, params["gain"], rng)

        updated = None
        if metadata is not None:
            updated = update_metadata_timestamps(dict(metadata), shift_sec, stretch_rate)
            updated["duration"] = round(len(wav) / self.sr, 2)
        return wav.astype(np.float32), updated, applied


def augmentation_rng(seed: int, pair_id: str, variant: int) -> np.random.Generator:
    """Deterministic per-(seed, pair, variant) generator, independent of order."""
    digest = hashlib.sha256(f"{int(seed)}\0{pair_id}\0{int(variant)}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "little"))


def augment_config_sha256(config: Mapping[str, Any] | None = None) -> str:
    """Stable digest of an augmentation config (tuple keys are stringified)."""

    def normalise(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {
                ("|".join(key) if isinstance(key, tuple) else str(key)): normalise(item)
                for key, item in sorted(value.items(), key=lambda kv: str(kv[0]))
            }
        if isinstance(value, (list, tuple)):
            return [normalise(item) for item in value]
        return value

    payload = json.dumps(normalise(config or DEFAULT_AUGMENT_CONFIG), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

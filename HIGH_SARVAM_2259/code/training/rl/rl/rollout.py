"""Rollouts (SPEC section 3): clip order, noise prepend, batched generation of clips x G rows.

Every group = one clip repeated G times in ONE batched generation (rows differ through the RNG).
A noise-prepended clip gets the same prepend in all its G rows; its Hindi times are shifted
(clipprep.shift_clip) so rewards and credit use one clock (t = 0 at the start of the fed audio).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .clipprep import shift_clip
from .common import ROOT, SR, add_vendor_path, read_jsonl
from .gen import load_wav, words_with_times

NOISE_SEED_BASE = 900000


class ClipOrder:
    """Fixed-seed shuffled order; no clip repeats until the list is exhausted (SPEC 9)."""

    def __init__(self, clips: list[dict], seed: int, cursor: int = 0):
        self.clips = clips
        self.seed = seed
        self.cursor = cursor

    def _perm(self, epoch: int) -> np.ndarray:
        return np.random.default_rng([self.seed, epoch]).permutation(len(self.clips))

    def draw(self, n: int) -> list[dict]:
        out = []
        for _ in range(n):
            e, i = divmod(self.cursor, len(self.clips))
            out.append(self.clips[int(self._perm(e)[i])])
            self.cursor += 1
        return out


def load_clips(path: Path | None = None) -> list[dict]:
    return read_jsonl(path or (ROOT / "data" / "rl_clips.jsonl"))


class Noise:
    def __init__(self, index_path: Path | None = None):
        p = index_path or (ROOT / "inputs" / "noise_index.json")
        self.idx = json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).is_file() else dict(kind="synthetic", prepend_frac=0.25)
        self.frac = float(self.idx.get("prepend_frac", 0.25))

    def plan(self, rng: np.random.Generator) -> dict | None:
        """None (75%) or {seconds, level_db, source}; drawn once per clip."""
        if rng.random() >= self.frac:
            return None
        sec = float(rng.uniform(2.0, 4.0))
        db = float(rng.uniform(10.0, 25.0))
        if self.idx.get("kind") == "library" and self.idx.get("files"):
            f = self.idx["files"][int(rng.integers(len(self.idx["files"])))]
            return dict(seconds=sec, level_db=db, kind="library", file=f, start=float(rng.random()))
        colour = ["brown", "pink", "white"][int(rng.integers(3))]
        return dict(seconds=sec, level_db=db, kind="synthetic", colour=colour,
                    seed=NOISE_SEED_BASE + int(rng.integers(1_000_000)))

    def render(self, plan: dict, speech: np.ndarray) -> np.ndarray:
        n = int(round(plan["seconds"] * SR))
        if plan["kind"] == "library":
            x = load_wav(Path(self.idx["noise_dir"]).expanduser() / plan["file"])
            if len(x) < n:
                x = np.tile(x, int(math.ceil(n / max(1, len(x)))))
            st = int(plan["start"] * max(0, len(x) - n))
            x = x[st:st + n]
        else:
            add_vendor_path()
            import fast_suite
            x = fast_suite.noise(plan["colour"], n, np.random.default_rng(plan["seed"]))
        rms_speech = float(np.sqrt(np.mean(speech.astype(np.float64) ** 2)) + 1e-9)
        rms_noise = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)
        target = rms_speech * 10 ** (-plan["level_db"] / 20)
        return (x * (target / rms_noise)).astype(np.float32)


def prepare_clips(clips: list[dict], noise: Noise, rng: np.random.Generator):
    """-> [(shifted clip, wav, noise plan or None)]."""
    out = []
    for c in clips:
        speech = load_wav(c["audio"])
        plan = noise.plan(rng)
        if plan:
            nz = noise.render(plan, speech)
            wav = np.concatenate([nz, speech])
            c2 = shift_clip(c, len(nz) / SR)
        else:
            wav, c2 = speech, c
        out.append((c2, wav, plan))
    return out


def generate_groups(generator, prepared, G: int, seed: int) -> list[list[dict]]:
    """One batched generation of len(prepared) x G rows -> groups[i][g] rollout dicts."""
    wavs = [w for _, w, _ in prepared for _ in range(G)]
    if len(wavs) > generator.B:
        raise ValueError(f"{len(wavs)} rows > generator batch {generator.B}")
    outs = generator.run(wavs, seed)
    groups = []
    for i, (clip, _, plan) in enumerate(prepared):
        g = []
        for j in range(G):
            o = outs[i * G + j]
            o.update(clip=clip, noise=plan, words=words_with_times(o["texts"]), row=i * G + j, seed=seed)
            g.append(o)
        groups.append(g)
    return groups

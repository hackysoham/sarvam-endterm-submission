"""Rebuild the fine-tuned Stage A outputs on a calibrated timeline, the same method as the
teammate's baseline ("zero-compute timeline + calibrated per-step compute shift"): chunk
k arrives at k x 80 ms + SHIFT_S, and plays at max(arrival, end of previous chunk).

The generated content is unchanged (it depends only on model steps, never on wall time);
only the measured GPU-contention delays (~132 ms/step with 6 parallel runs) are removed.
Each chunk's PCM is cut from the original listener timeline at its recorded play start.

    python rebuild_calibrated.py SRC_RUN_DIR DST_RUN_DIR [SHIFT_S]
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR, FRAME_S = 24000, 0.08
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
SHIFT_S = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0248   # teammate's calibrated batch-1 step
KEEP = ("id", "slice", "input_dur_s", "frames_fed")


def load(p):
    return {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


def snap(w, a, win=30):
    """[fix 2026-12-02] The trace rounds play starts to 1 ms (+-12 samples at 24 kHz). Cutting at the
    rounded position took up to 0.5 ms of the contention gap's zeros and dropped as much real audio,
    giving a dropout at ~60% of speech-chunk boundaries (12.5 Hz buzz: UTMOS 3.67 -> 2.93 on v1 clips).
    The exact start is the first non-zero sample after >= 8 exact zeros (the gap) near the rounded
    position; without such a gap (no contention, or a silent chunk) the rounded position is kept."""
    best = None
    for p in range(max(8, a - win), min(len(w) - 1, a + win) + 1):
        if w[p] != 0 and not np.any(w[p - 8:p]):
            if best is None or abs(p - a) < abs(best - a):
                best = p
    return best if best is not None else a


# Stage A traces of the shards hold the chunk table; per_record holds out_wav
store = load(src / "per_record_results.jsonl")
trace = load(src / "traces" / "stage_a_streaming.jsonl")
(dst / "audio_out").mkdir(parents=True, exist_ok=True)
(dst / "traces").mkdir(exist_ok=True)
new_store, new_trace, n_moved = [], [], 0
for rid, rec in store.items():
    tr = trace[rid]
    wav, sr = sf.read(rec["out_wav"], dtype="float32")
    assert sr == SR, (rid, sr)
    pieces, play_end, placed = [], 0.0, []
    for k, arr, s, dur, rms in tr["chunks"]:
        a = snap(wav, int(round(s * SR)))
        n = int(round(dur * SR))
        pcm = wav[a:a + n]
        if len(pcm) < n:
            pcm = np.pad(pcm, (0, n - len(pcm)))
        new_arr = k * FRAME_S + SHIFT_S
        new_s = max(new_arr, play_end)
        placed.append((k, new_arr, new_s, pcm, rms))
        play_end = new_s + n / SR
    timeline = np.zeros(int(math.ceil(play_end * SR)) + 1, np.float32)
    for k, arr, s, pcm, rms in placed:
        a = int(round(s * SR))
        timeline[a:a + len(pcm)] += pcm[: max(0, len(timeline) - a)]
    out = dst / "audio_out" / f"{rid}.wav"
    sf.write(out, np.clip(timeline, -1, 1), SR, subtype="PCM_16")
    moved = sum(1 for (k, arr, s, _, _), old in zip(placed, tr["chunks"]) if abs(s - old[2]) > 1e-3)
    n_moved += moved > 0
    new_store.append({**{k: rec[k] for k in KEEP if k in rec}, "out_wav": str(out),
                      "rtf_mean": SHIFT_S / FRAME_S, "rtf_p99": None, "stage_a_mode": "calibrated rebuild"})
    new_trace.append({**{k: v for k, v in tr.items() if k not in ("chunks", "out_wav")},
                      "out_wav": str(out), "timeline_mode": f"calibrated shift {SHIFT_S:.4f} s (rebuilt)",
                      "measured_compute_ms": tr.get("compute_ms"), "compute_ms": None,
                      "steps_slower_than_frame": 0, "max_backlog_behind_realtime_s": 0.0,
                      "output_timeline_s": round(len(timeline) / SR, 4),
                      "chunks": [[k, round(arr, 3), round(s, 3), round(len(pcm) / SR, 3), rms]
                                 for k, arr, s, pcm, rms in placed]})
for name, rows in (("per_record_results.jsonl", new_store), ("traces/stage_a_streaming.jsonl", new_trace)):
    (dst / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
(dst / "REBUILT_FROM").write_text(f"{src}\nshift_s={SHIFT_S}\nexact_chunk_snap=1\n")
print(f"rebuilt {len(new_store)} clips into {dst} ({n_moved} had contention delays removed)", flush=True)

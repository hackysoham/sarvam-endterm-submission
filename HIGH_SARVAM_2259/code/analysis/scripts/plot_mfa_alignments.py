#!/usr/bin/env python3
"""
Compute exact MFA alignment metrics from `combined_alignments.jsonl` (40,732 clips)
and generate 300 DPI Matplotlib figures for the end-term report.
"""

import collections
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "mfa_alignment_figures" / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INPUT_PATH = Path(r"e:\sarvam\combined_alignments.jsonl")
OUT_DIR = Path(r"e:\sarvam\mfa_alignment_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def collect_metrics():
    statuses = collections.Counter()
    parts = collections.defaultdict(collections.Counter)
    mismatches = []
    durs, rates, n_words_l, n_phones_l = [], [], [], []
    word_durs, phone_durs, gaps = [], [], []
    oob_strict, oob_50ms = 0, 0
    vocab = set()

    with INPUT_PATH.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            st = r.get("status")
            statuses[st] += 1
            fn = r.get("file_name", "")
            part = fn.split("/")[1] if "/" in fn else "unknown"
            parts[part][st] += 1
            dur = float(r["duration"])
            durs.append(dur)

            norm_toks = (r.get("normalized_text") or "").split()
            vocab.update(norm_toks)

            if not r.get("words_match"):
                mismatches.append({
                    "id": r["id"],
                    "norm_n": len(norm_toks),
                    "aligned_n": len(r.get("words") or []),
                    "norm_tail": " ".join(norm_toks[-8:]),
                    "aligned_tail": " ".join(w["word"] for w in (r.get("words") or [])[-8:]),
                })

            w = r.get("words") or []
            ph = r.get("phones") or []
            if st == "aligned" and dur > 0:
                n_words_l.append(len(w))
                n_phones_l.append(len(ph))
                rates.append(len(w) / dur)
                for x in w:
                    word_durs.append((x["end"] - x["start"]) * 1000.0)
                for x in ph:
                    phone_durs.append((x["end"] - x["start"]) * 1000.0)
                for i in range(len(w) - 1):
                    gaps.append((w[i + 1]["start"] - w[i]["end"]) * 1000.0)
                if any(x["start"] < 0 or x["end"] > dur for x in w + ph):
                    oob_strict += 1
                if any(x["start"] < 0 or x["end"] > dur + 0.05 for x in w + ph):
                    oob_50ms += 1

    durs = np.array(durs, dtype=np.float64)
    rates = np.array(rates, dtype=np.float64)
    word_durs = np.array(word_durs, dtype=np.float64)
    phone_durs = np.array(phone_durs, dtype=np.float64)
    gaps = np.array(gaps, dtype=np.float64)

    summary = {
        "total_clips": int(sum(statuses.values())),
        "statuses": dict(statuses),
        "words_match_count": int(sum(statuses.values()) - len(mismatches)),
        "words_match_pct": round(100.0 * (sum(statuses.values()) - len(mismatches)) / sum(statuses.values()), 4),
        "mismatches": mismatches,
        "vocab_unique_words": len(vocab),
        "oob_strict": oob_strict,
        "oob_50ms": oob_50ms,
        "total_hours": round(float(durs.sum() / 3600.0), 3),
        "clip_duration_s": {
            "mean": round(float(durs.mean()), 3),
            "p50": round(float(np.median(durs)), 3),
            "p90": round(float(np.percentile(durs, 90)), 3),
            "min": round(float(durs.min()), 3),
            "max": round(float(durs.max()), 3),
        },
        "total_words": int(sum(n_words_l)),
        "total_phones": int(sum(n_phones_l)),
        "speaking_rate_wps": {
            "mean": round(float(rates.mean()), 3),
            "p50": round(float(np.median(rates)), 3),
            "p10": round(float(np.percentile(rates, 10)), 3),
            "p90": round(float(np.percentile(rates, 90)), 3),
        },
        "word_dur_ms": {
            "mean": round(float(word_durs.mean()), 2),
            "p50": round(float(np.median(word_durs)), 2),
            "p90": round(float(np.percentile(word_durs, 90)), 2),
            "p99": round(float(np.percentile(word_durs, 99)), 2),
        },
        "phone_dur_ms": {
            "mean": round(float(phone_durs.mean()), 2),
            "p50": round(float(np.median(phone_durs)), 2),
            "p90": round(float(np.percentile(phone_durs, 90)), 2),
        },
        "inter_word_gap_ms": {
            "mean": round(float(gaps.mean()), 2),
            "p50": round(float(np.median(gaps)), 2),
            "p90": round(float(np.percentile(gaps, 90)), 2),
            "p99": round(float(np.percentile(gaps, 99)), 2),
            "zero_gap_pct": round(float(100.0 * np.mean(gaps <= 1.0)), 2),
        },
        "per_part": {k: dict(v) for k, v in sorted(parts.items())},
    }
    (OUT_DIR / "mfa_metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary, durs, rates, word_durs, phone_durs, gaps


def plot_corpus_stats(summary, durs, rates):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.9), constrained_layout=True)

    clipped_r = rates[(rates >= 0.8) & (rates <= 4.5)]
    ax1.hist(clipped_r, bins=55, color="#1d4ed8", alpha=0.75, edgecolor="white", linewidth=0.4)
    ax1.axvline(summary["speaking_rate_wps"]["p50"], color="#b30a0a", lw=1.8,
                label=f"Bulbul pace=1.0 median: {summary['speaking_rate_wps']['p50']:.2f} w/s")
    ax1.axvline(2.46, color="#0f766e", lw=1.6, ls="--", label="Hindi real public median: 2.46 w/s")
    ax1.axvline(2.21, color="#d97706", lw=1.5, ls=":", label="Hindi cloned mean: 2.21 w/s")
    ax1.set_title("A. Aligned English Speaking Rate (Tempo Parity Check)")
    ax1.set_xlabel("Speaking Rate (words / s)")
    ax1.set_ylabel("Clip Count (N = 40,732)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", frameon=True, fontsize=7.6)

    ax2.hist(durs, bins=55, color="#0f766e", alpha=0.78, edgecolor="white", linewidth=0.4)
    ax2.axvline(summary["clip_duration_s"]["p50"], color="#111827", lw=1.6, ls="--",
                label=f"Median: {summary['clip_duration_s']['p50']:.2f} s")
    ax2.axvline(summary["clip_duration_s"]["p90"], color="#b30a0a", lw=1.5, ls=":",
                label=f"p90: {summary['clip_duration_s']['p90']:.2f} s (total {summary['total_hours']:.1f} h)")
    ax2.set_title("B. Head-Trimmed English Clip Duration Distribution")
    ax2.set_xlabel("Clip Duration (seconds)")
    ax2.set_ylabel("Clip Count")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", frameon=True, fontsize=7.8)

    fig.suptitle("MFA 3.0 + G2P Alignment Across 40,732 Bulbul v3 Target Clips (100% Aligned, 173.2 h)", fontsize=10.8, fontweight="bold")
    fig.savefig(OUT_DIR / "fig13_mfa_corpus_stats.png")
    plt.close(fig)


def plot_boundary_distributions(summary, word_durs, phone_durs, gaps):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.9), constrained_layout=True)

    wd_c = word_durs[word_durs <= 800]
    ph_c = phone_durs[phone_durs <= 300]
    ax1.hist(wd_c, bins=60, density=True, color="#1d4ed8", alpha=0.55,
             label=f"Words (1.62M, mean={summary['word_dur_ms']['mean']:.0f} ms, p50={summary['word_dur_ms']['p50']:.0f} ms)")
    ax1.hist(ph_c, bins=50, density=True, color="#d97706", alpha=0.60,
             label=f"Phones (5.87M, mean={summary['phone_dur_ms']['mean']:.0f} ms, p50={summary['phone_dur_ms']['p50']:.0f} ms)")
    ax1.set_title("A. MFA Word & Phone Segment Duration Densities")
    ax1.set_xlabel("Segment Duration (ms)")
    ax1.set_ylabel("Probability Density")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", frameon=True, fontsize=7.6)

    pos_gaps = gaps[(gaps > 1.0) & (gaps <= 1000.0)]
    ax2.hist(pos_gaps, bins=50, color="#7c3aed", alpha=0.75, edgecolor="white", linewidth=0.4)
    ax2.set_title(f"B. Non-Zero Inter-Word Gaps ({summary['inter_word_gap_ms']['zero_gap_pct']:.1f}% are 0-ms)", fontsize=9.5)
    ax2.set_xlabel("Inter-Word Pause Duration (ms, > 1 ms)")
    ax2.set_ylabel("Boundary Count (1.58M gaps total)")
    ax2.axvline(summary["inter_word_gap_ms"]["p90"], color="#b30a0a", lw=1.5, ls="--",
                label=f"Overall p90 gap: {summary['inter_word_gap_ms']['p90']:.0f} ms")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", frameon=True)

    fig.savefig(OUT_DIR / "fig14_mfa_boundary_distributions.png")
    plt.close(fig)


def plot_aligner_benchmark():
    aligners = ["WhisperX*\n(ASR)", "NeMo*\n(CTC)", "MMS*\n(CTC)", "MFA ARPA\n1.0", "MFA ARPA\n3.0 (Ours)"]
    timit_25 = [4.21, 15.50, 26.52, 56.95, 66.50]
    buckeye_25 = [2.85, 13.31, 20.27, 61.99, 70.16]
    mean_err_buck = [110.90, 88.62, 49.54, 27.22, 21.75]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.8), constrained_layout=True)
    x = np.arange(len(aligners))
    w = 0.35
    ax1.bar(x - w / 2, timit_25, width=w, color="#64748b", label="TIMIT Read (t <= 25 ms)")
    ax1.bar(x + w / 2, buckeye_25, width=w, color="#1d4ed8", label="Buckeye Spontaneous (t <= 25 ms)")
    for xi, (t, b) in enumerate(zip(timit_25, buckeye_25)):
        ax1.text(xi - w / 2, t + 1.5, f"{t:.1f}%", ha="center", fontsize=7.2)
        ax1.text(xi + w / 2, b + 1.5, f"{b:.1f}%", ha="center", fontsize=7.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(aligners)
    ax1.set_ylim(0, 82)
    ax1.set_title("A. Word Boundary Accuracy <= 25 ms (Higher = Better)")
    ax1.set_ylabel("Boundaries Within 25 ms (%)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", frameon=True)

    colors = ["#b30a0a", "#b30a0a", "#d97706", "#64748b", "#0f766e"]
    bars = ax2.bar(x, mean_err_buck, width=0.52, color=colors, edgecolor="#111827", linewidth=0.4)
    for b, v in zip(bars, mean_err_buck):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.1f} ms", ha="center", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(aligners)
    ax2.set_ylim(0, 128)
    ax2.set_title("B. Buckeye Mean Boundary Error (Lower = Better)")
    ax2.set_ylabel("Mean Error (ms)")
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Forced Aligner Selection Rationale (McAuliffe et al., 2026) Supporting Our 40,732-Clip Pipeline", fontsize=10.5, fontweight="bold")
    fig.savefig(OUT_DIR / "fig15_mfa_vs_neural_bench.png")
    plt.close(fig)


if __name__ == "__main__":
    summary, durs, rates, word_durs, phone_durs, gaps = collect_metrics()
    plot_corpus_stats(summary, durs, rates)
    plot_boundary_distributions(summary, word_durs, phone_durs, gaps)
    plot_aligner_benchmark()
    print(json.dumps({k: v for k, v in summary.items() if k != "mismatches"}, indent=2))
    print("Mismatches:", json.dumps(summary["mismatches"], indent=2))

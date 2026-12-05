#!/usr/bin/env python3
"""
Generate 300 DPI Matplotlib figures from the 64-clip real-audio MI experiment
(`sarvam_64_real_audio_mi/`) for the report and Markdown analysis.
"""

import glob
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "mi_64clips_figures" / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = Path(r"e:\sarvam\sarvam_64_real_audio_mi")
OUT_DIR = Path(r"e:\sarvam\mi_64clips_figures")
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


def load_data():
    with open(DATA_DIR / "per_clip_results.jsonl", encoding="utf-8") as f:
        df = pd.DataFrame([json.loads(l) for l in f if l.strip()])
    df["dur_s"] = df["n_frames"] * 0.08
    df["decode_ratio"] = df["n_decoded"] / df["n_text_tokens"].clip(lower=1)

    ls_files = sorted(glob.glob(str(DATA_DIR / "activations" / "*_layerstats.json")))
    ls_rows = [
        {"clip_id": os.path.basename(p).replace("_layerstats.json", ""), **item}
        for p in ls_files
        for item in json.load(open(p, encoding="utf-8"))
    ]
    ls_df = pd.DataFrame(ls_rows)
    ls_df["lidx"] = ls_df["layer"].str.slice(1).astype(int)
    return df, ls_df


def plot_layer_norms(ls_df):
    agg = ls_df.groupby("lidx")[["l2_mean", "l2_last", "std"]].agg(["mean", "std"])
    x = agg.index.values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.9), constrained_layout=True)

    m1, s1 = agg["l2_mean"]["mean"].values, agg["l2_mean"]["std"].values
    m2, s2 = agg["l2_last"]["mean"].values, agg["l2_last"]["std"].values
    ax1.plot(x, m1, marker="o", ms=3.5, lw=1.8, color="#b30a0a", label="l2_mean (mean +/- 1 SD across 64 clips)")
    ax1.fill_between(x, m1 - s1, m1 + s1, color="#b30a0a", alpha=0.15)
    ax1.plot(x, m2, marker="s", ms=3.2, lw=1.6, ls="--", color="#1d4ed8", label="l2_last (mean +/- 1 SD across 64 clips)")
    ax1.fill_between(x, m2 - s2, m2 + s2, color="#1d4ed8", alpha=0.15)
    ax1.axvline(2, color="#6b7280", ls=":", lw=1.0)
    ax1.set_title("A. Residual L2 Norms Across 64 Real Clips")
    ax1.set_xlabel("Temporal Layer Index (L0–L27)")
    ax1.set_ylabel("L2 Norm")
    ax1.set_xticks(range(0, 28, 3))
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", frameon=True)

    ms, ss = agg["std"]["mean"].values, agg["std"]["std"].values
    ax2.plot(x, ms, marker="o", ms=3.5, lw=1.8, color="#0f766e", label="Activation std (mean +/- 1 SD)")
    ax2.fill_between(x, ms - ss, ms + ss, color="#0f766e", alpha=0.18)
    ax2.annotate(f"L1->L2 pivot: {ms[1]:.3f} -> {ms[2]:.3f} (12.4x)",
                 xy=(2, ms[2]), xytext=(5.5, 0.25),
                 arrowprops=dict(arrowstyle="->", color="#111827", lw=0.9), fontsize=8,
                 bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#0f766e", lw=0.7))
    ax2.set_title("B. Activation Std Pivot at L2 (All 64 Real Clips)")
    ax2.set_xlabel("Temporal Layer Index (L0–L27)")
    ax2.set_ylabel("Tensor Std")
    ax2.set_xticks(range(0, 28, 3))
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", frameon=True)

    fig.suptitle("64 Real Hindi Utterances: Residual Norm & L2 Phase-Transition Replication", fontsize=11, fontweight="bold")
    fig.savefig(OUT_DIR / "fig9_64clips_layer_norms.png")
    plt.close(fig)


def plot_wer_and_length_confound(df):
    order = df.groupby("primary_category")["wer"].mean().sort_values().index.tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.1), constrained_layout=True)

    data = [df.loc[df["primary_category"] == c, "wer"].values for c in order]
    bp = ax1.boxplot(data, tick_labels=order, patch_artist=True, showfliers=False,
                     medianprops=dict(color="#111827", lw=1.8))
    palette = ["#0f766e", "#1d4ed8", "#3b82f6", "#64748b", "#d97706", "#b30a0a"]
    for patch, col in zip(bp["boxes"], palette):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
    rng = np.random.default_rng(42)
    for idx, (vals, col) in enumerate(zip(data, palette), start=1):
        jx = idx + rng.uniform(-0.16, 0.16, size=len(vals))
        ax1.scatter(jx, vals, s=18, color=col, alpha=0.85, zorder=3)
    ax1.set_title("A. Streaming Text WER by Clip Category (N=64)")
    ax1.set_ylabel("Text WER vs. en_text (Lower = Better)")
    ax1.tick_params(axis="x", rotation=20)
    ax1.set_ylim(0.15, 1.08)
    ax1.grid(axis="y", alpha=0.25)

    sc = ax2.scatter(df["dur_s"], df["wer"], c=df["decode_ratio"] * 100, cmap="viridis",
                     s=42, alpha=0.9, edgecolors="#111827", linewidths=0.4)
    z = np.polyfit(df["dur_s"], df["wer"], 1)
    xs = np.linspace(df["dur_s"].min(), df["dur_s"].max(), 100)
    ax2.plot(xs, np.polyval(z, xs), ls="--", lw=1.5, color="#b30a0a",
             label=f"Linear fit (r = {df['n_frames'].corr(df['wer']):.3f})")
    cbar = fig.colorbar(sc, ax=ax2, pad=0.02)
    cbar.set_label("Decoded Token Ratio (% non-pad)")
    ax2.set_title("B. Length / Pad-Prefix Confound (decode_ratio r = -0.807)")
    ax2.set_xlabel("Clip Duration (seconds, n_frames × 0.08)")
    ax2.set_ylabel("Text WER")
    ax2.set_ylim(0.15, 1.08)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", frameon=True)

    fig.savefig(OUT_DIR / "fig10_64clips_wer_categories.png")
    plt.close(fig)


def loocv_ridge_multiclass(X, labels, lam=50.0):
    classes = sorted(set(labels))
    Y = np.array([[1.0 if l == c else 0.0 for c in classes] for l in labels])
    correct = 0
    for i in range(len(X)):
        mask = np.arange(len(X)) != i
        Xtr, Ytr = X[mask], Y[mask]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr_n, Xte_n = (Xtr - mu) / sd, (X[i:i + 1] - mu) / sd
        K = Xtr_n @ Xtr_n.T + lam * np.eye(len(Xtr_n))
        pred = (Xte_n @ Xtr_n.T) @ np.linalg.solve(K, Ytr)
        if classes[int(np.argmax(pred[0]))] == labels[i]:
            correct += 1
    return correct / len(X)


def plot_pca_and_probing(df):
    cats = df.set_index("clip_id")["primary_category"].to_dict()
    corpora = df.set_index("clip_id")["source_corpus"].to_dict()
    cids = sorted(cats.keys())
    y = np.array([cats[c] for c in cids])
    yc = np.array([corpora[c] for c in cids])

    metrics = []
    X_l27 = None
    ve_l27 = None
    for L in ["L2", "L14", "L27"]:
        X = np.stack([np.load(DATA_DIR / "activations" / f"{c}_{L}_pooled.npy", allow_pickle=False).reshape(-1) for c in cids]).astype(np.float32)
        norms = np.linalg.norm(X, axis=1)
        Xn = X / (norms[:, None] + 1e-8)
        cos_mat = Xn @ Xn.T
        same = np.mean([cos_mat[i, j] for i in range(len(cids)) for j in range(i + 1, len(cids)) if y[i] == y[j]])
        diff = np.mean([cos_mat[i, j] for i in range(len(cids)) for j in range(i + 1, len(cids)) if y[i] != y[j]])
        acc_cat = loocv_ridge_multiclass(X, y, lam=50.0)
        acc_corp = loocv_ridge_multiclass(X, yc, lam=50.0)
        Xc = X - X.mean(0)
        U, S, _ = np.linalg.svd(Xc, full_matrices=False)
        ve = (S ** 2) / np.sum(S ** 2)
        metrics.append((L, acc_cat, acc_corp, same, diff, float(ve[:2].sum())))
        if L == "L27":
            X_l27 = U[:, :2] * S[:2]
            ve_l27 = ve

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.1), constrained_layout=True)

    cat_colors = {
        "Numbers": "#0f766e", "NamedEntities": "#1d4ed8", "LongMonologue": "#7c3aed",
        "Random": "#64748b", "Disfluencies": "#d97706", "PureHindi": "#b30a0a"
    }
    for c, col in cat_colors.items():
        m = (y == c)
        ax1.scatter(X_l27[m, 0], X_l27[m, 1], label=c, color=col, s=38, alpha=0.88, edgecolors="#111827", linewidths=0.4)
    ax1.set_title(f"A. L27 Pooled Residual PCA (PC1+PC2 = {ve_l27[:2].sum()*100:.1f}% var)")
    ax1.set_xlabel(f"PC1 ({ve_l27[0]*100:.1f}% var)")
    ax1.set_ylabel(f"PC2 ({ve_l27[1]*100:.1f}% var)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="best", frameon=True, ncol=2, fontsize=7.5)

    ls = [m[0] for m in metrics]
    x = np.arange(len(ls))
    w = 0.25
    ax2.bar(x - w, [m[1] for m in metrics], width=w, color="#1d4ed8", label="6-Category LOOCV (chance=0.167)")
    ax2.bar(x, [m[2] for m in metrics], width=w, color="#0f766e", label="4-Corpus LOOCV (chance=0.250)")
    ax2.bar(x + w, [m[5] for m in metrics], width=w, color="#d97706", label="PC1+PC2 Var Explained")
    for xi, m in enumerate(metrics):
        ax2.text(xi - w, m[1] + 0.015, f"{m[1]:.2f}", ha="center", fontsize=7.5)
        ax2.text(xi, m[2] + 0.015, f"{m[2]:.2f}", ha="center", fontsize=7.5)
        ax2.text(xi + w, m[5] + 0.015, f"{m[5]:.2f}", ha="center", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ls)
    ax2.set_ylim(0, 1.28)
    ax2.set_title("B. Linear Probe & Geometry Evolution (L2 -> L14 -> L27)")
    ax2.set_ylabel("Accuracy / Variance Ratio")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", frameon=True, fontsize=7.5)

    fig.savefig(OUT_DIR / "fig11_64clips_pca_probing.png")
    plt.close(fig)


def plot_vram_and_latency(df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.8), constrained_layout=True)

    ax1.scatter(df["n_frames"], df["vram_peak_gb"], s=32, color="#1d4ed8", alpha=0.85)
    ax1.axhline(4.0, color="#b30a0a", ls="--", lw=1.3, label="4.0 GB strict cap (exceeded on all 64 clips)")
    ax1.set_title(f"A. H100 Peak VRAM vs. Clip Length (r = {df['n_frames'].corr(df['vram_peak_gb']):.3f})")
    ax1.set_xlabel("Input Frames (12.5 Hz, 80 ms/frame)")
    ax1.set_ylabel("Peak VRAM (GB)")
    ax1.set_ylim(3.5, 7.6)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="center right", frameon=True)

    ax2.scatter(df["n_frames"], df["clip_wall_s"], s=32, color="#0f766e", alpha=0.85, label="Measured wall time")
    ax2.plot(df["n_frames"].sort_values(), df["dur_s"].sort_values(), color="#6b7280", ls=":", lw=1.4, label="Real-time 1.0x line (dur_s)")
    ax2.set_title(f"B. Streaming Wall Time vs. Frames (Mean RTF = {df['rtf'].mean():.3f})")
    ax2.set_xlabel("Input Frames (12.5 Hz)")
    ax2.set_ylabel("Clip Wall Time (seconds)")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", frameon=True)

    fig.savefig(OUT_DIR / "fig12_64clips_vram_latency.png")
    plt.close(fig)


if __name__ == "__main__":
    df, ls_df = load_data()
    plot_layer_norms(ls_df)
    plot_wer_and_length_confound(df)
    plot_pca_and_probing(df)
    plot_vram_and_latency(df)
    print("Generated 4 64-clip MI figures in:", OUT_DIR)

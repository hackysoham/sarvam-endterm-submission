#!/usr/bin/env python3
"""
Generate publication-quality (300 DPI) Mechanistic Interpretability baseline audit figures
from `mi_sarvam_lowvram_artifacts/` and `mi_experiments/`.
"""

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "mi_baseline_figures" / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ART_DIR = Path(r"e:\sarvam\mi_sarvam_lowvram_artifacts")
EXP_DIR = Path(r"e:\sarvam\mi_experiments")
OUT_DIR = Path(r"e:\sarvam\mi_baseline_figures")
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


def plot_activation_profile():
    act_stats = pd.read_csv(ART_DIR / "activation_stats.csv")
    lan = pd.read_csv(ART_DIR / "layer_activation_norms.csv")
    geom = pd.read_csv(EXP_DIR / "residual_geometry.csv")
    act_npz = np.load(ART_DIR / "activations" / "activations.npz", allow_pickle=False)

    layers = np.arange(28)
    act_layers = act_stats[act_stats["name"] != "embed"].copy()
    pos0_l2 = [float(np.linalg.norm(act_npz[f"L{i}"][0, 0].astype(np.float32))) for i in range(28)]
    pos1plus_l2 = [float(np.mean(np.linalg.norm(act_npz[f"L{i}"][0, 1:].astype(np.float32), axis=1))) for i in range(28)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), constrained_layout=True)

    ax1.plot(layers, act_layers["l2"], marker="o", ms=3.5, lw=1.8, color="#b30a0a", label="Full tensor L2 [1, 24, 2048] (activation_stats.csv)")
    ax1.plot(layers, pos0_l2, marker="s", ms=3.0, lw=1.4, ls="--", color="#d97706", label="pos=0 L2 norm (activations.npz, outlier sink)")
    ax1.plot(layers, pos1plus_l2, marker="^", ms=3.0, lw=1.4, color="#1d4ed8", label="Mean L2 over pos 1..23 (activations.npz)")
    ax1.axvline(2, color="#6b7280", ls=":", lw=1.0)
    ax1.annotate("L2 pos=0 outlier spike\n(ch 526=-154, 1382=-148)", xy=(2, pos0_l2[2]), xytext=(5.5, 225),
                 arrowprops=dict(arrowstyle="->", color="#374151", lw=0.9), fontsize=7.8,
                 bbox=dict(boxstyle="round,pad=0.25", fc="#fef3c7", ec="#d97706", lw=0.6))
    ax1.set_title("A. Unpooled Residual Norms & pos=0 Sink")
    ax1.set_xlabel("Temporal Transformer Layer Index")
    ax1.set_ylabel("L2 Norm")
    ax1.set_xticks(range(0, 28, 3))
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", frameon=True)

    ax2.plot(layers, lan["pooled_l2"], marker="o", ms=3.5, lw=1.8, color="#0f766e", label="pooled_l2 (layer_activation_norms.csv / probe_features.npz)")
    ax2.plot(layers, geom["resid_l2_last"], marker="d", ms=3.0, lw=1.5, ls="--", color="#7c3aed", label="resid_l2_last (residual_geometry.csv)")
    ax2.set_title("B. Pooled / Last-Position Norms (Excludes pos=0 Spike)")
    ax2.set_xlabel("Temporal Transformer Layer Index")
    ax2.set_ylabel("L2 Norm")
    ax2.set_xticks(range(0, 28, 3))
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle("Hibiki-Zero 3B Temporal Residual Profile: Unpooled vs. Pooled Conventions", fontsize=11, fontweight="bold")
    fig.savefig(OUT_DIR / "fig1_activation_profile.png")
    plt.close(fig)


def plot_logit_lens_logprob():
    ll = pd.read_csv(ART_DIR / "logit_lens.csv")
    ll_em = pd.read_csv(EXP_DIR / "logit_lens_emergence.csv")
    layers = np.arange(28)

    fig, ax = plt.subplots(figsize=(7.2, 3.8), constrained_layout=True)
    ax.plot(layers, ll["target_logprob"], marker="o", ms=4, lw=1.8, color="#1d4ed8",
            label="logit_lens.csv (mi_sarvam_lowvram_artifacts)")
    ax.plot(layers, ll_em["target_logprob"], marker="s", ms=3.5, lw=1.5, ls="--", color="#b30a0a",
            label="logit_lens_emergence.csv (mi_experiments)")
    ax.annotate(f"L27 jump: {ll['target_logprob'].iloc[-1]:.2f} / {ll_em['target_logprob'].iloc[-1]:.2f}\n(top1: 66.7% / 70.8%)",
                xy=(27, ll_em["target_logprob"].iloc[-1]), xytext=(16.5, -5.2),
                arrowprops=dict(arrowstyle="->", color="#111827", lw=0.9), fontsize=8,
                bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec="#1d4ed8", lw=0.6))
    ax.set_title("Logit-Lens Target-Token Log-Probability Across Temporal Layers (Higher = Better)")
    ax.set_xlabel("Temporal Layer Index (L0–L27)")
    ax.set_ylabel("Mean Target Log-Probability (nats, n_positions=24)")
    ax.set_xticks(range(0, 28, 2))
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", frameon=True)
    fig.savefig(OUT_DIR / "fig2_logit_lens_target_logprob.png")
    plt.close(fig)


def plot_logit_lens_entropy_rank():
    ll = pd.read_csv(ART_DIR / "logit_lens.csv")
    ll_em = pd.read_csv(EXP_DIR / "logit_lens_emergence.csv")
    layers = np.arange(28)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.8), constrained_layout=True)

    ax1.plot(layers, ll["mean_entropy"], marker="o", ms=3.5, lw=1.8, color="#0f766e", label="logit_lens.csv")
    ax1.plot(layers, ll_em["mean_entropy"], marker="s", ms=3.0, lw=1.4, ls="--", color="#b30a0a", label="logit_lens_emergence.csv")
    ax1.set_title("A. Next-Token Entropy Across Layers (Lower = Sharper)")
    ax1.set_xlabel("Temporal Layer Index")
    ax1.set_ylabel("Mean Entropy (nats)")
    ax1.set_xticks(range(0, 28, 3))
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower left", frameon=True)

    ax2.plot(layers, ll["mean_rank"], marker="o", ms=3.5, lw=1.8, color="#7c3aed", label="logit_lens.csv")
    ax2.plot(layers, ll_em["mean_rank"], marker="s", ms=3.0, lw=1.4, ls="--", color="#d97706", label="logit_lens_emergence.csv")
    ax2.set_yscale("log")
    ax2.set_title("B. Mean Target Token Rank Across Layers (Lower = Better)")
    ax2.set_xlabel("Temporal Layer Index")
    ax2.set_ylabel("Mean Rank (log scale, vocab=48,000)")
    ax2.set_xticks(range(0, 28, 3))
    ax2.grid(alpha=0.25, which="both")
    ax2.legend(loc="lower left", frameon=True)

    fig.savefig(OUT_DIR / "fig3_logit_lens_entropy_rank.png")
    plt.close(fig)


def plot_logit_lens_heatmap():
    ll_npz = np.load(ART_DIR / "activations" / "logit_lens.npz", allow_pickle=False)
    mat = ll_npz["target_logprob"]  # (28, 24)

    fig, ax = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
    im = ax.imshow(mat, aspect="auto", origin="lower", cmap="viridis", vmin=-15.0, vmax=0.0)
    ax.axvline(11.5, color="#f87171", ls="--", lw=1.2, label="CORRUPT_CUT = 12")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Target-Token Log-Probability (nats, 0 = p=1.0)")
    ax.set_title("Logit-Lens Target Log-Probability Heatmap (28 Temporal Layers × 24 Positions)")
    ax.set_xlabel("Frame Position (0..23)")
    ax.set_ylabel("Temporal Layer Index")
    ax.set_xticks(range(0, 24, 2))
    ax.set_yticks(range(0, 28, 2))
    ax.set_yticklabels([f"L{i}" for i in range(0, 28, 2)])
    ax.legend(loc="lower right", frameon=True)
    fig.savefig(OUT_DIR / "fig4_logit_lens_heatmap.png")
    plt.close(fig)


def plot_patching_audit():
    den = pd.read_csv(ART_DIR / "patching_sweep_denoise.csv")
    noi = pd.read_csv(ART_DIR / "patching_sweep_noise.csv")

    fig, ax = plt.subplots(figsize=(7.6, 3.6), constrained_layout=True)
    ax.plot(den["layer"], den["recovery"], marker="o", ms=4.5, lw=2.0, color="#1d4ed8",
            label="Denoise recovery (patched=-3.322 == clean=-3.322 at all 28 layers)")
    ax.plot(noi["layer"], noi["recovery"], marker="x", ms=5.0, lw=1.5, ls="--", color="#b30a0a",
            label="Noise recovery (patched=-2.573 == corrupt=-2.573 at all 28 layers)")
    ax.text(13.5, 0.52,
            "VALIDATION FAILURE / NOT INTERPRETABLE\n"
            "Identical recovery = 1.0 across all 28 layers in both directions.\n"
            "Indicates whole-pass state overwrite or unlocalized hook replacement,\n"
            "NOT layer-specific causal circuit discovery.",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.5", fc="#fef2f2", ec="#b30a0a", lw=1.2))
    ax.set_ylim(-0.05, 1.15)
    ax.set_title("Activation Patching Audit: Denoise & Noise Sweeps (Invalid / Unlocalized)")
    ax.set_xlabel("Temporal Layer Index")
    ax.set_ylabel("Reported Recovery Score")
    ax.set_xticks(range(0, 28, 2))
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", frameon=True)
    fig.savefig(OUT_DIR / "fig5_patching_audit.png")
    plt.close(fig)


def plot_ablation_audit():
    ma = pd.read_csv(ART_DIR / "mean_ablation.csv")
    za = pd.read_csv(EXP_DIR / "zero_ablation.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.8), constrained_layout=True)

    ax1.plot(ma["layer_idx"], ma["kl_mean_ablation"], marker="o", ms=3.5, lw=1.8, color="#0f766e")
    ax1.set_title("A. Mean Ablation KL Divergence (Caveat: target_logprob = 0.0)")
    ax1.set_xlabel("Temporal Layer Index")
    ax1.set_ylabel("Reported kl_mean_ablation (nats)")
    ax1.set_xticks(range(0, 28, 3))
    ax1.grid(alpha=0.25)
    ax1.text(13.5, 18.0, "Caveat: Single synthetic 24-frame probe;\ntarget_logprob collapses to 0.0 at L1–L27\n(requires code audit before causal claims).",
             ha="center", fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc="#fffbeb", ec="#d97706", lw=0.7))

    ax2.plot(za["layer_idx"], za["kl_zero_ablation"], marker="s", ms=3.5, lw=1.8, color="#b30a0a")
    ax2.set_ylim(0, 6.5)
    ax2.set_title("B. Zero Ablation KL (mi_experiments — Identical Flat Line)")
    ax2.set_xlabel("Temporal Layer Index")
    ax2.set_ylabel("Reported kl_zero_ablation (nats)")
    ax2.set_xticks(range(0, 28, 3))
    ax2.grid(alpha=0.25)
    ax2.text(13.5, 2.5, "INVALID CONTROL:\nEvery layer L0–L27 reports identical\nKL = 4.9138 & target_logprob = -10.7790.",
             ha="center", fontsize=8.0, fontweight="bold", color="#991b1b",
             bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#b30a0a", lw=0.9))

    fig.savefig(OUT_DIR / "fig6_ablation_audit.png")
    plt.close(fig)


def plot_parameter_distribution():
    mr = pd.read_csv(ART_DIR / "module_registry.csv")
    lp = pd.read_csv(ART_DIR / "layer_parameters.csv")

    top = mr[mr["path"].str.count(r"\.") == 0].copy()
    top = top[top["total_params"] > 0].sort_values("total_params", ascending=True)
    # Group small items for readability if needed, keep major modules explicit
    labels = top["path"].tolist()
    vals_m = (top["total_params"] / 1e6).tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), constrained_layout=True)
    colors = ["#64748b" if "depformer" not in l and l != "transformer" else ("#b30a0a" if l == "transformer" else "#1d4ed8") for l in labels]
    bars = ax1.barh(labels, vals_m, color=colors, edgecolor="#111827", linewidth=0.4)
    for b, v in zip(bars, vals_m):
        ax1.text(v + 20, b.get_y() + b.get_height() / 2, f"{v:.1f}M", va="center", fontsize=7.5)
    ax1.set_xlim(0, max(vals_m) * 1.18)
    ax1.set_title("A. Top-Level Module Parameters (Total = 3,131.69M)")
    ax1.set_xlabel("Parameters (Millions)")
    ax1.grid(axis="x", alpha=0.25)

    layers = lp["layer"].values
    attn_m = lp["attn_params"].values / 1e6
    mlp_m = lp["mlp_params"].values / 1e6
    norm_m = lp["norm_params"].values / 1e6
    ax2.bar(layers, attn_m, color="#1d4ed8", label="Self-Attn (in_proj+out_proj: 12.58M/L)")
    ax2.bar(layers, mlp_m, bottom=attn_m, color="#0f766e", label="Gated SiLU FFN (50.33M/L)")
    ax2.bar(layers, norm_m, bottom=attn_m + mlp_m, color="#d97706", label="RMSNorm (0.004M/L)")
    ax2.set_title("B. Uniform Temporal Layer Budget (62.92M/Layer × 28)")
    ax2.set_xlabel("Temporal Layer Index")
    ax2.set_ylabel("Parameters (Millions)")
    ax2.set_xticks(range(0, 28, 3))
    ax2.set_ylim(0, 76)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", frameon=True)

    fig.savefig(OUT_DIR / "fig7_parameter_distribution.png")
    plt.close(fig)


def plot_residual_geometry():
    geom = pd.read_csv(EXP_DIR / "residual_geometry.csv")
    fig, ax = plt.subplots(figsize=(7.4, 3.6), constrained_layout=True)
    ax.plot(geom["layer_idx"], geom["cos_to_prev"], marker="o", ms=4, lw=1.8, color="#1d4ed8",
            label="Cosine similarity to previous layer (cos_to_prev)")
    ax.plot(geom["layer_idx"], geom["cka_to_last"], marker="s", ms=3.5, lw=1.6, ls="--", color="#0f766e",
            label="CKA similarity to L27 (cka_to_last)")
    ax.annotate("L2 sink shift\n(cos=0.280)", xy=(2, geom.loc[geom["layer_idx"] == 2, "cos_to_prev"].values[0]),
                xytext=(4.5, 0.35), arrowprops=dict(arrowstyle="->", color="#111827", lw=0.9), fontsize=8)
    ax.annotate("L27 final rotation\n(cos=0.463)", xy=(27, geom.loc[geom["layer_idx"] == 27, "cos_to_prev"].values[0]),
                xytext=(20.5, 0.55), arrowprops=dict(arrowstyle="->", color="#111827", lw=0.9), fontsize=8)
    ax.set_ylim(0.15, 1.06)
    ax.set_title("Residual Stream Geometry Across Temporal Layers (residual_geometry.csv)", fontsize=10)
    ax.set_xlabel("Temporal Layer Index")
    ax.set_ylabel("Similarity Score")
    ax.set_xticks(range(0, 28, 2))
    ax.grid(alpha=0.25)
    ax.legend(loc="lower center", frameon=True)
    fig.savefig(OUT_DIR / "fig8_residual_geometry.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_activation_profile()
    plot_logit_lens_logprob()
    plot_logit_lens_entropy_rank()
    plot_logit_lens_heatmap()
    plot_patching_audit()
    plot_ablation_audit()
    plot_parameter_distribution()
    plot_residual_geometry()
    print("Generated 8 figures in:", OUT_DIR)

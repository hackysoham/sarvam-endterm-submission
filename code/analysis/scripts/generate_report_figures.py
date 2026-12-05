from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

OUT = Path(r"E:\sarvam\assets\figures")
OUT.mkdir(parents=True, exist_ok=True)

# Clean academic/print palette (muted, IEEE/ACL-style)
INK = "#1f242b"
MUTED = "#596270"
GRID = "#e6e8ec"
NAVY = "#1d4e89"
BRICK = "#a63a2b"
SAGE = "#2f6b55"
OCHRE = "#b37414"
SLATE = "#6b7280"
LIGHT_BG = "#f7f8fa"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#aeb5bf",
    "axes.linewidth": 0.7,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.65, linestyle="-")
    ax.set_axisbelow(True)


# ==============================================================================
# Figure 1: Latency vs. Accuracy Trade-off (Test + Val Scale Trajectory)
# ==============================================================================
def make_fig1():
    # Official 1,998-clip test points (uniform precision: LAAL 2 dec, I1 3 dec, MX 2 dec)
    test_pts = [
        ("Base",                    3.89, 0.317, 7.66, SLATE, "D", (-8, 12)),
        ("Version 1 (too early)",   3.51, 0.262, 9.09, BRICK, "s", (8, -8)),
        ("Version 2",               5.44, 0.399, 8.39, SAGE,  "^", (-14, -22)),
        ("Version 2 (x0.65)",       4.72, 0.428, 7.77, NAVY,  "o", (8, -14)),
        ("Version 2 (Scaled Best)", 4.54, 0.434, 7.48, OCHRE, "*", (8, 6)),
    ]
    sweep = [
        (0.00, 4.20, 0.388, 7.263),
        (0.40, 3.94, 0.348, 8.094),
        (0.50, 4.22, 0.428, 7.528),
        (0.55, 4.38, 0.418, 7.380),
        (0.60, 4.54, 0.456, 7.290),
        (0.65, 4.68, 0.504, 7.039),
        (0.70, 4.97, 0.500, 7.084),
        (0.75, 5.15, 0.484, 7.105),
        (0.80, 5.35, 0.480, 7.075),
        (0.85, 5.57, 0.514, 7.105),
        (0.90, 5.55, 0.492, 7.270),
        (1.00, 5.47, 0.464, 7.597),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.95), dpi=300, constrained_layout=True)

    sw_laal = [x[1] for x in sweep[1:]]
    sw_int  = [x[2] for x in sweep[1:]]
    sw_mx   = [x[3] for x in sweep[1:]]

    # Non-dominated official test Pareto frontier on (LAAL, Intent): Base -> V2 x0.65 -> Scaled Best
    pareto_x = [3.89, 4.54, 4.72]
    # Note Base (3.89, 0.317) and Scaled Best (4.54, 0.434) are non-dominated on both I1 and MX!

    # Panel A: LAAL vs Intent I1
    style_ax(ax1)
    ax1.plot([3.89, 4.54], [0.317, 0.434], color=OCHRE, lw=1.4, ls="-", alpha=0.65,
             label="Viable test trade-off (Base -> Scaled Best)")
    ax1.plot(sw_laal, sw_int, color="#9ab2cf", lw=1.1, ls=":", marker=".", ms=4.5,
             label="Val scale trajectory (x0.40..x1.00, 1,053 clips)")
    ax1.scatter([sweep[0][1]], [sweep[0][2]], color="#9ab2cf", marker="d", s=22, zorder=3)
    ax1.annotate("Val x0.65 (0.504)", (4.68, 0.504), textcoords="offset points", xytext=(-18, 12),
                 ha="center", fontsize=6.9, color=MUTED,
                 arrowprops=dict(arrowstyle="-", color="#aeb5bf", lw=0.6))

    rect_a = FancyBboxPatch((3.62, 0.415), 0.62, 0.065, boxstyle="round,pad=0.01",
                            fc="#eef5f1", ec=SAGE, ls=":", lw=0.95, zorder=1)
    ax1.add_patch(rect_a)
    ax1.text(3.93, 0.448, "RL target\n(TODO final)", ha="center", va="center", fontsize=6.9, color=SAGE)

    for name, laal, intent, mx, col, mk, off in test_pts:
        sz = 95 if mk == "*" else 52
        alpha = 0.85 if "too early" in name else 1.0
        ax1.scatter([laal], [intent], color=col, marker=mk, s=sz, edgecolor="white", linewidth=0.8,
                    alpha=alpha, zorder=5, label=f"Test: {name}")
        ha = "right" if off[0] < -10 else "left"
        ax1.annotate(f"{name}\n({laal:.2f}s, {intent:.3f})", (laal, intent),
                     textcoords="offset points", xytext=off, ha=ha, fontsize=6.9,
                     fontweight="bold" if col in (NAVY, OCHRE) else "normal", color=col)

    ax1.set_title("A. Streaming Latency vs. Intent Accuracy", loc="left")
    ax1.set_xlabel("L1 LAAL Latency (s)  [lower is better]")
    ax1.set_ylabel("I1 Intent Pass Rate  [higher is better]")
    ax1.set_xlim(3.30, 5.95)
    ax1.set_ylim(0.225, 0.56)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor=GRID, fontsize=6.1)

    # Panel B: LAAL vs MetricX (non-dominated test frontier: Base (3.89, 7.66) -> Scaled Best (4.54, 7.48))
    style_ax(ax2)
    ax2.plot([3.89, 4.54], [7.66, 7.48], color=OCHRE, lw=1.4, ls="-", alpha=0.65)
    ax2.plot(sw_laal, sw_mx, color="#9ab2cf", lw=1.1, ls=":", marker=".", ms=4.5)
    ax2.scatter([sweep[0][1]], [sweep[0][3]], color="#9ab2cf", marker="d", s=22, zorder=3)
    ax2.annotate("Val x0.65 (7.04)", (4.68, 7.039), textcoords="offset points", xytext=(8, -14),
                 fontsize=6.9, color=MUTED, arrowprops=dict(arrowstyle="-", color="#aeb5bf", lw=0.6))

    rect_b = FancyBboxPatch((3.82, 6.86), 0.56, 0.36, boxstyle="round,pad=0.015",
                            fc="#eef5f1", ec=SAGE, ls=":", lw=0.95, zorder=1)
    ax2.add_patch(rect_b)
    ax2.text(4.10, 7.04, "RL target\n(TODO)", ha="center", va="center", fontsize=6.9, color=SAGE)

    offs_b = {
        "Base": (-10, 12),
        "Version 1 (too early)": (8, 2),
        "Version 2": (-6, 10),
        "Version 2 (x0.65)": (8, 8),
        "Version 2 (Scaled Best)": (8, -16),
    }
    for name, laal, intent, mx, col, mk, _ in test_pts:
        sz = 95 if mk == "*" else 52
        alpha = 0.85 if "too early" in name else 1.0
        ax2.scatter([laal], [mx], color=col, marker=mk, s=sz, edgecolor="white", linewidth=0.8, alpha=alpha, zorder=5)
        off = offs_b[name]
        ha = "right" if off[0] < 0 else "left"
        ax2.annotate(f"{name}\n({laal:.2f}s, {mx:.2f})", (laal, mx),
                     textcoords="offset points", xytext=off, ha=ha, fontsize=6.9,
                     fontweight="bold" if col in (NAVY, OCHRE) else "normal", color=col)

    ax2.set_title("B. Streaming Latency vs. Translation MetricX", loc="left")
    ax2.set_xlabel("L1 LAAL Latency (s)  [lower is better]")
    ax2.set_ylabel("T1 MetricX Score  [lower is better]")
    ax2.set_xlim(3.30, 5.95)
    ax2.set_ylim(6.72, 9.48)

    fig.savefig(OUT / "fig_latency_accuracy_tradeoff.png", dpi=300)
    plt.close(fig)


# ==============================================================================
# Figure 2: LoRA Uniform Scale Curve & Per-Module / Temp Combo (Val 1,053 clips)
# ==============================================================================
def make_fig2():
    scales = [0.00, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 1.00]
    intent = [0.388, 0.348, 0.428, 0.418, 0.456, 0.504, 0.500, 0.484, 0.480, 0.514, 0.492, 0.464]
    metricx = [7.263, 8.094, 7.528, 7.380, 7.290, 7.039, 7.084, 7.105, 7.075, 7.105, 7.270, 7.597]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85), dpi=300, constrained_layout=True)

    # Panel A
    style_ax(ax1)
    l1, = ax1.plot(scales[1:], intent[1:], color=NAVY, lw=2.0, marker="o", ms=4.5, label="Intent I1 (left axis, higher better)")
    ax1.plot([0.0, 0.40], [intent[0], intent[1]], color=NAVY, lw=1.2, ls=":")
    ax1.scatter([0.0], [intent[0]], color=NAVY, marker="D", s=32, zorder=4)

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.spines["left"].set_visible(False)
    ax1r.spines["right"].set_color("#aeb5bf")
    ax1r.spines["right"].set_linewidth(0.7)
    l2, = ax1r.plot(scales[1:], metricx[1:], color=BRICK, lw=1.8, marker="s", ms=4.2, ls="--", label="MetricX (right axis, lower better)")
    ax1r.plot([0.0, 0.40], [metricx[0], metricx[1]], color=BRICK, lw=1.1, ls=":")
    ax1r.scatter([0.0], [metricx[0]], color=BRICK, marker="D", s=30, zorder=4)

    ax1.axvline(0.65, color=SAGE, lw=1.15, ls="-.")
    ax1.annotate("x0.65 selected (min MX 7.04,\npaired -0.224 [-0.41,-0.02];\n0/40 noise triggers)",
                 (0.65, 0.504), textcoords="offset points", xytext=(-130, -82),
                 fontsize=6.3, color=SAGE, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#f4f8f5", ec=SAGE, lw=0.65),
                 arrowprops=dict(arrowstyle="->", color=SAGE, lw=0.8))

    ax1.set_title("A. Version 2 Scale Sweep (Step 1500, Val 1,053 Clips)", loc="left")
    ax1.set_xlabel("Adapter Scale Factor s  (W_base + s * dW)")
    ax1.set_ylabel("Intent Pass Rate (I1)", color=NAVY)
    ax1r.set_ylabel("MetricX (lower better)", color=BRICK)
    ax1.set_xticks([0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax1.set_ylim(0.32, 0.55)
    ax1r.set_ylim(6.8, 8.35)
    ax1.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="lower left",
               frameon=True, framealpha=0.94, edgecolor=GRID, fontsize=6.7)

    # Panel B: Non-misleading axis (3.00 to 4.15) with Base UTMOS reference line
    style_ax(ax2)
    configs = [
        "V2 (x0.65)\nT=0.8 (ref)\nSpk MX: 7.79",
        "Depth x0.40\nT=0.8 | I1 0.456\nLAAL: -0.15s",
        "V2 (x0.65)\nT=0.6 | +0.23s\nSpk MX: 7.58",
        "Scaled Best\n(Depth x0.40, T=0.6)\nSpk MX 7.45 | I1 0.477",
    ]
    utmos_vals = [3.840, 3.844, 3.916, 3.933]
    x = np.arange(len(configs))
    bars = ax2.bar(x, utmos_vals, width=0.46, color=[SLATE, "#4b79a1", OCHRE, SAGE], edgecolor="none", zorder=3)
    ax2.axhline(3.810, color=MUTED, ls=":", lw=1.1, zorder=4)
    ax2.text(3.38, 4.06, "Dotted line: Base UTMOS = 3.81", ha="right", fontsize=6.6, color=MUTED,
             bbox=dict(boxstyle="round,pad=0.18", fc="#ffffff", ec=GRID, lw=0.5))
    ax2.set_ylim(3.00, 4.12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(configs, fontsize=6.6)
    ax2.set_ylabel("A1 UTMOS Speech Naturalness  [1-5 scale]")
    ax2.set_title("B. Depth Scaling + Audio Temp 0.6 Combo (Val)", loc="left")

    for bar, val in zip(bars, utmos_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.3f}",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=INK)

    fig.savefig(OUT / "fig_lora_scaling_utmos.png", dpi=300)
    plt.close(fig)


# ==============================================================================
# Figure 3: Entity & Number Error Breakdown (Corpus Coverage + x0.65 Error Audit)
# ==============================================================================
def make_fig3():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.3, 3.55), dpi=300, constrained_layout=True)

    # Panel A
    style_ax(ax1)
    labels = ["ORG", "PERSON", "GPE", "NORP", "PRODUCT", "LOC", "FAC"]
    counts = [18869, 18694, 12596, 1766, 997, 990, 716]
    y = np.arange(len(labels))
    ax1.barh(y, [c / 1000.0 for c in counts], height=0.62, color=NAVY, zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.7)
    ax1.invert_yaxis()
    ax1.set_xlabel("Tagged Entity Mentions (thousands)")
    ax1.set_title("A. Version 2 2x-Weighted Entities (N=54.6k)", loc="left", fontsize=8.5)
    ax1.set_xlim(0, 24.0)
    for yi, c in zip(y, counts):
        ax1.text(c / 1000.0 + 0.35, yi, f"{c:,}", va="center", ha="left", fontsize=7.2, color=INK)

    # Panel B
    style_ax(ax2)
    cats = ["Names:\nExact", "Names:\nMisspelled", "Names:\nMissing", "Digits:\nExact", "Synth\nDigits"]
    base_v = [65, 16, 19, None, 44]
    x65_v  = [69, 15, 16, 58,   65]
    x65_cols = [SAGE, BRICK, BRICK, NAVY, SAGE]

    x = np.arange(len(cats))
    w = 0.34
    for i in range(len(cats)):
        if base_v[i] is not None:
            ax2.bar(x[i] - w/2, base_v[i], width=w, color=SLATE, zorder=3,
                    label="Base" if i == 0 else "")
            ax2.text(x[i] - w/2, base_v[i] + 1.4, f"{base_v[i]}%", ha="center", va="bottom", fontsize=6.7, color=MUTED)
            ax2.bar(x[i] + w/2, x65_v[i], width=w, color=x65_cols[i], zorder=3,
                    label=("V2 x0.65 (higher = better)" if i == 0 else ("V2 x0.65 (error share)" if i == 1 else "")))
            ax2.text(x[i] + w/2, x65_v[i] + 1.4, f"{x65_v[i]}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=INK)
        else:
            ax2.bar(x[i], x65_v[i], width=w * 1.15, color=NAVY, zorder=3)
            ax2.text(x[i], x65_v[i] + 1.4, f"{x65_v[i]}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=NAVY)
    ax2.text(0.45, 0.56, "Digit misses:\n~1/3 fmt ('16' vs 'sixteen')\n~2/3 drop/swap",
             transform=ax2.transAxes, ha="center", va="center", fontsize=6.3, color=INK,
             bbox=dict(boxstyle="round,pad=0.22", fc=LIGHT_BG, ec="#cbd2d9", lw=0.55))
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=6.8)
    ax2.set_ylabel("Share / Accuracy (%)")
    ax2.set_ylim(0, 88)
    ax2.set_title("B. Names & Digits Error Audit (Val)", loc="left", fontsize=8.8)
    ax2.legend(loc="upper right", frameon=True, edgecolor=GRID, fontsize=6.1)

    # Panel C
    style_ax(ax3)
    durs = ["10-15 s", "15-25 s", "25 s+\n(overall 43%)"]
    role_fail = [41, 50, 55]
    xd = np.arange(len(durs))
    bars = ax3.bar(xd, role_fail, width=0.46, color=OCHRE, zorder=3)
    for b, v in zip(bars, role_fail):
        ax3.text(b.get_x() + b.get_width()/2, v + 1.2, f"{v}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=INK)
    ax3.set_xticks(xd)
    ax3.set_xticklabels(durs, fontsize=7.2)
    ax3.set_ylabel("Intent Role-Field Failure Rate (%)")
    ax3.set_ylim(0, 74)
    ax3.set_title("C. Role Failures vs. Clip Length", loc="left", fontsize=8.8)
    ax3.text(0.5, 0.93,
             "30-clip audit: 47% rare/misheard words,\n27% role swaps, 13% pronouns, 13% judge",
             transform=ax3.transAxes, ha="center", va="top", fontsize=6.4, color=INK,
             bbox=dict(boxstyle="round,pad=0.25", fc=LIGHT_BG, ec="#cbd2d9", lw=0.6))

    fig.savefig(OUT / "fig_entity_error_analysis.png", dpi=300)
    plt.close(fig)


# ==============================================================================
# Figure 4: Streaming Checkpoint GRPO Loop (rl_source architecture)
# ==============================================================================
def make_fig4():
    fig, ax = plt.subplots(figsize=(9.4, 3.05), dpi=300, constrained_layout=True)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#ffffff", ec=NAVY, title_col=NAVY):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.08",
                           fc=fc, ec=ec, lw=1.0)
        ax.add_patch(p)
        ax.text(x + w/2, y + h - 0.20, title, ha="center", va="top", fontsize=8.0, fontweight="bold", color=title_col)
        ax.text(x + w/2, y + h/2 - 0.14, body, ha="center", va="center", fontsize=6.9, color=INK, linespacing=1.3)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.0, shrinkA=2, shrinkB=2))

    box(0.15, 0.55, 2.05, 2.25, "1. Part A Prompt Pool",
        "7,998 train prompts\n(0 overlap val/test)\n25% prepended noise\nU(2,4)s @ -10..-25 dB\n\nPause units (>=0.35s)\n$\\tau_k$ = unit end + 1.0s + final",
        fc=LIGHT_BG, ec=SLATE, title_col=INK)

    box(2.55, 0.55, 2.15, 2.25, "2. Batched Rollouts",
        "Start: Version 2 Scaled Best\n(x0.65, Depth x0.40, T=0.6)\n\nRL Adapter: rank-16\n112 Temporal linears\n(Depth & Mimi frozen)\n10 clips x G=4 rollouts",
        fc="#f3f6fb", ec=NAVY, title_col=NAVY)

    box(5.05, 0.55, 2.25, 2.25, "3. Checkpoint Rewards",
        "Reference text only (no TTS)\nR1: Prefix chrF vs deadline\nR2: Negation ($\\tau_{k+1}$)\nR3: Entity recall (lakh/digits)\nR4: Final chrF++\nR5: Gated end (R4 $\\geq q_{thres}$)\npre-speech + guards",
        fc="#f3f8f5", ec=SAGE, title_col=SAGE)

    box(7.65, 0.55, 2.20, 2.25, "4. Dr. GRPO + DAPO",
        "Group baseline + batch std\nCredit at step s ($\\tau_k \\geq t_s$)\nAsym. clip (0.20 / 0.28)\nDual clip 3.0; C = 32x250\n\nAudio $KL_{k3}$ ($\\beta=0.02$)\nvs ghost adapter (x0)",
        fc="#fbf5f3", ec=BRICK, title_col=BRICK)

    arrow(2.26, 1.68, 2.49, 1.68)
    arrow(4.76, 1.68, 4.99, 1.68)
    arrow(7.36, 1.68, 7.59, 1.68)

    ax.annotate("", xy=(3.62, 0.48), xytext=(8.75, 0.48),
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.95, ls="--"))
    ax.text(6.18, 0.24, "Update Temporal rank-16 LoRA only (1 pass / batch, grad clip 1.0, bf16)",
            ha="center", va="center", fontsize=7.1, color=NAVY, fontweight="bold")

    ax.text(0.15, 3.02, "Streaming Checkpoint-Gated GRPO Pipeline",
            ha="left", va="center", fontsize=9.2, fontweight="bold", color=INK)

    fig.savefig(OUT / "fig_rl_checkpoint_grpo.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Regenerated 4 figures cleanly in", OUT)
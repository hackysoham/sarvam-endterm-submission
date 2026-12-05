import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.path import Path
import numpy as np

BG = "#FFFFFF"
ZONE_DATA_BG = "#F6F8FB"
ZONE_DATA_EC = "#94A3B8"
ZONE_TRAIN_BG = "#FBF9F5"
ZONE_TRAIN_EC = "#C29B61"
ZONE_SERVE_BG = "#F4FAF7"
ZONE_SERVE_EC = "#4D9A78"

C_NAVY = "#1E3A5F"
C_SLATE = "#334155"
C_MUTED = "#475569"
C_TEAL = "#0F766E"
C_TEAL_FILL = "#E6F4F1"
C_BLUE = "#1D4ED8"
C_BLUE_FILL = "#EFF6FF"
C_AMBER = "#B45309"
C_AMBER_FILL = "#FEF3C7"
C_RED = "#B91C1C"
C_RED_FILL = "#FEE2E2"
C_PURPLE = "#6D28D9"
C_PURPLE_FILL = "#F3E8FF"
C_GRAY_FILL = "#F1F5F9"
C_GOLD_FILL = "#FFFBEB"

FONT = "DejaVu Sans"


def draw_cylinder(ax, cx, cy, w, h, fc, ec, title, subtitle="", lw=1.4, fontsize=7.8):
    ry = h * 0.13
    x0, x1 = cx - w / 2, cx + w / 2
    y_bot = cy - h / 2 + ry
    y_top = cy + h / 2 - ry
    k = 0.55228475
    rx = w / 2
    path_data = [
        (Path.MOVETO, (x0, y_top)),
        (Path.LINETO, (x0, y_bot)),
        (Path.CURVE4, (x0, y_bot - ry * k)),
        (Path.CURVE4, (cx - rx * k, y_bot - ry)),
        (Path.CURVE4, (cx, y_bot - ry)),
        (Path.CURVE4, (cx + rx * k, y_bot - ry)),
        (Path.CURVE4, (x1, y_bot - ry * k)),
        (Path.CURVE4, (x1, y_bot)),
        (Path.LINETO, (x1, y_top)),
        (Path.CLOSEPOLY, (x0, y_top)),
    ]
    codes, pts = zip(*path_data)
    body = patches.PathPatch(Path(pts, codes), facecolor=fc, edgecolor=ec, lw=lw, zorder=3)
    ax.add_patch(body)
    top_cap = patches.Ellipse((cx, y_top), w, 2 * ry, facecolor=fc, edgecolor=ec, lw=lw, zorder=4)
    ax.add_patch(top_cap)
    text_y = cy - ry * 0.45
    if title:
        dy = 0.14 if subtitle else 0.0
        ax.text(cx, text_y + dy, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color="#0F172A", family=FONT, zorder=5)
    if subtitle:
        ax.text(cx, text_y - 0.15, subtitle, ha="center", va="center",
                fontsize=fontsize - 1.15, color=C_SLATE, family=FONT, linespacing=1.22, zorder=5)


def draw_funnel_trapezium(ax, cx, cy, w_top, w_bot, h, fc, ec, title, subtitle="", lw=1.4, fontsize=7.6):
    pts = np.array([
        [cx - w_top / 2, cy + h / 2],
        [cx + w_top / 2, cy + h / 2],
        [cx + w_bot / 2, cy - h / 2],
        [cx - w_bot / 2, cy - h / 2],
    ])
    poly = patches.Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=lw, zorder=3)
    ax.add_patch(poly)
    if title:
        ax.text(cx, cy + (0.16 if subtitle else 0.0), title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color="#7F1D1D" if ec == C_RED else "#0F172A",
                family=FONT, zorder=5)
    if subtitle:
        ax.text(cx, cy - 0.15, subtitle, ha="center", va="center",
                fontsize=fontsize - 1.25, color=C_SLATE, family=FONT, linespacing=1.2, zorder=5)


def draw_horiz_trapezoid(ax, cx, cy, w, h_left, h_right, fc, ec, title, subtitle="", lw=1.4, fontsize=7.8):
    pts = np.array([
        [cx - w / 2, cy + h_left / 2],
        [cx + w / 2, cy + h_right / 2],
        [cx + w / 2, cy - h_right / 2],
        [cx - w / 2, cy - h_left / 2],
    ])
    poly = patches.Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=lw, zorder=3)
    ax.add_patch(poly)
    if title:
        ax.text(cx, cy + (0.15 if subtitle else 0.0), title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color="#0F172A", family=FONT, zorder=5)
    if subtitle:
        ax.text(cx, cy - 0.15, subtitle, ha="center", va="center",
                fontsize=fontsize - 1.2, color=C_SLATE, family=FONT, linespacing=1.2, zorder=5)


def draw_parallelogram(ax, cx, cy, w, h, skew, fc, ec, title, subtitle="", lw=1.4, fontsize=7.8):
    pts = np.array([
        [cx - w / 2 + skew, cy + h / 2],
        [cx + w / 2 + skew, cy + h / 2],
        [cx + w / 2 - skew, cy - h / 2],
        [cx - w / 2 - skew, cy - h / 2],
    ])
    poly = patches.Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=lw, zorder=3)
    ax.add_patch(poly)
    if title:
        ax.text(cx, cy + (0.20 if subtitle else 0.0), title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color="#0F172A", family=FONT, zorder=5)
    if subtitle:
        ax.text(cx, cy - 0.14, subtitle, ha="center", va="center",
                fontsize=fontsize - 1.2, color=C_SLATE, family=FONT, linespacing=1.22, zorder=5)


def draw_hexagon(ax, cx, cy, w, h, fc, ec, title, subtitle="", lw=1.4, fontsize=7.6):
    tip = min(0.22, w * 0.13)
    pts = np.array([
        [cx - w / 2 + tip, cy + h / 2],
        [cx + w / 2 - tip, cy + h / 2],
        [cx + w / 2, cy],
        [cx + w / 2 - tip, cy - h / 2],
        [cx - w / 2 + tip, cy - h / 2],
        [cx - w / 2, cy],
    ])
    poly = patches.Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=lw, zorder=3)
    ax.add_patch(poly)
    if title:
        ax.text(cx, cy + (0.16 if subtitle else 0.0), title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color="#0F172A", family=FONT, zorder=5)
    if subtitle:
        ax.text(cx, cy - 0.14, subtitle, ha="center", va="center",
                fontsize=fontsize - 1.25, color=C_SLATE, family=FONT, linespacing=1.2, zorder=5)


def draw_diamond(ax, cx, cy, w, h, fc, ec, title, subtitle="", lw=1.4, fontsize=7.4):
    pts = np.array([
        [cx, cy + h / 2],
        [cx + w / 2, cy],
        [cx, cy - h / 2],
        [cx - w / 2, cy],
    ])
    poly = patches.Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=lw, zorder=3)
    ax.add_patch(poly)
    if title:
        ax.text(cx, cy + (0.14 if subtitle else 0.0), title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color="#0F172A", family=FONT, zorder=5)
    if subtitle:
        ax.text(cx, cy - 0.14, subtitle, ha="center", va="center",
                fontsize=fontsize - 1.25, color=C_SLATE, family=FONT, linespacing=1.18, zorder=5)


def draw_rbox(ax, cx, cy, w, h, fc, ec, title, subtitle="", lw=1.4, fontsize=7.8, stack=False, badge=None):
    if stack:
        for off in (0.10, 0.05):
            sh = patches.FancyBboxPatch(
                (cx - w / 2 + off, cy - h / 2 - off), w, h,
                boxstyle="round,pad=0.02,rounding_size=0.10",
                facecolor="#E2E8F0", edgecolor=ec, lw=0.8, alpha=0.65, zorder=2
            )
            ax.add_patch(sh)
    box = patches.FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor=fc, edgecolor=ec, lw=lw, zorder=3
    )
    ax.add_patch(box)
    if title:
        ax.text(cx, cy + (0.20 if subtitle else 0.0), title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color="#0F172A", family=FONT, zorder=5)
    if subtitle:
        ax.text(cx, cy - 0.15, subtitle, ha="center", va="center",
                fontsize=fontsize - 1.2, color=C_SLATE, family=FONT, linespacing=1.22, zorder=5)
    if badge:
        btxt, bfc, bec = badge
        bw = max(0.82, len(btxt) * 0.072 + 0.18)
        b = patches.FancyBboxPatch(
            (cx + w / 2 - bw - 0.08, cy + h / 2 - 0.11), bw, 0.22,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=bfc, edgecolor=bec, lw=0.9, zorder=6
        )
        ax.add_patch(b)
        ax.text(cx + w / 2 - bw / 2 - 0.08, cy + h / 2, btxt, ha="center", va="center",
                fontsize=6.1, fontweight="bold", color=bec, family=FONT, zorder=7)


def draw_op_circle(ax, cx, cy, r, sym, fc, ec, label="", label_pos="bottom", fontsize=11.0):
    c = patches.Circle((cx, cy), r, facecolor=fc, edgecolor=ec, lw=1.5, zorder=4)
    ax.add_patch(c)
    ax.text(cx, cy - 0.01, sym, ha="center", va="center", fontsize=fontsize, fontweight="bold",
            color=ec, family=FONT, zorder=5)
    if label:
        dy = -(r + 0.23) if label_pos == "bottom" else (r + 0.23)
        ax.text(cx, cy + dy, label, ha="center", va="center", fontsize=6.7,
                fontweight="bold", color=C_SLATE, family=FONT, linespacing=1.18, zorder=5)


def arrow(ax, x1, y1, x2, y2, color=C_SLATE, lw=1.25, ls="-", rad=0.0, label="", lx=None, ly=None, zorder=2):
    arr = patches.FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        connectionstyle=f"arc3,rad={rad}",
        color=color, lw=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(arr)
    if label:
        mx = (x1 + x2) / 2 if lx is None else lx
        my = (y1 + y2) / 2 if ly is None else ly
        ax.text(mx, my, label, ha="center", va="center", fontsize=6.6,
                color=color, fontweight="bold", family=FONT,
                bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.90),
                zorder=6)


def draw_zone(ax, x, y, w, h, fc, ec, tag, tag_color):
    z = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.16",
        facecolor=fc, edgecolor=ec, lw=1.3, linestyle="--", zorder=1
    )
    ax.add_patch(z)
    tw = len(tag) * 0.095 + 0.40
    tb = patches.FancyBboxPatch(
        (x + 0.16, y + h - 0.16), tw, 0.30,
        boxstyle="round,pad=0.03,rounding_size=0.08",
        facecolor=tag_color, edgecolor="none", zorder=2
    )
    ax.add_patch(tb)
    ax.text(x + 0.16 + tw / 2, y + h - 0.01, tag, ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#FFFFFF", family=FONT, zorder=3)


def main():
    fig, ax = plt.subplots(figsize=(19.6, 13.6), dpi=300)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 19.6)
    ax.set_ylim(0, 13.6)
    ax.axis("off")

    # =========================================================================
    # HEADER & DEDICATED FULL-WIDTH SHAPE GRAMMAR LEGEND BAR (ZERO OVERLAP)
    # =========================================================================
    ax.text(0.32, 13.24, "End-to-End Streaming Hindi->English S2ST Architecture (Team 2259 — Hibiki-Zero 3B)",
            fontsize=14.5, fontweight="bold", color="#0F172A", family=FONT)
    ax.text(0.32, 12.90, "Context-Gated Causal Data Synthesis (Causal Scheduling), Dual-Stage LoRA SFT + WiSE-FT Scaling, Checkpoint-Gated Dr. GRPO RL, & Offline Non-Cascaded Serving",
            fontsize=9.3, color=C_MUTED, family=FONT)

    leg_x, leg_y, leg_w, leg_h = 0.32, 12.16, 18.96, 0.56
    leg_box = patches.FancyBboxPatch((leg_x, leg_y), leg_w, leg_h,
                                     boxstyle="round,pad=0.02,rounding_size=0.08",
                                     facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.0, zorder=2)
    ax.add_patch(leg_box)
    ax.text(leg_x + 0.18, leg_y + 0.28, "Shape Grammar:", va="center", fontsize=7.6, fontweight="bold", color=C_NAVY)

    items = [
        ("cyl", "Corpus / Token Cache", 2.15),
        ("trap", "Filter / Drop Gate (Trapezium)", 4.55),
        ("codec", "Codec / Synthesizer", 7.30),
        ("para", "Streaming Audio I/O", 9.65),
        ("hex", "Aligner / Signal Process", 12.00),
        ("diam", "Decision / Val Gate", 14.50),
        ("circ", "Blend / Loss Node", 16.70),
    ]
    for kind, txt, ix in items:
        cy = leg_y + 0.28
        if kind == "cyl":
            draw_cylinder(ax, ix, cy, 0.42, 0.32, C_GRAY_FILL, C_SLATE, "", lw=1.0)
        elif kind == "trap":
            draw_funnel_trapezium(ax, ix, cy, 0.54, 0.26, 0.28, C_RED_FILL, C_RED, "", lw=1.0)
        elif kind == "codec":
            draw_horiz_trapezoid(ax, ix, cy, 0.48, 0.30, 0.14, C_TEAL_FILL, C_TEAL, "", lw=1.0)
        elif kind == "para":
            draw_parallelogram(ax, ix, cy, 0.48, 0.26, 0.08, C_BLUE_FILL, C_BLUE, "", lw=1.0)
        elif kind == "hex":
            draw_hexagon(ax, ix, cy, 0.50, 0.28, C_AMBER_FILL, C_AMBER, "", lw=1.0)
        elif kind == "diam":
            draw_diamond(ax, ix, cy, 0.50, 0.30, C_GOLD_FILL, C_AMBER, "", lw=1.0)
        elif kind == "circ":
            draw_op_circle(ax, ix, cy, 0.14, "+", C_PURPLE_FILL, C_PURPLE, fontsize=8.5)
        ax.text(ix + 0.34, cy, txt, va="center", fontsize=7.1, color=C_SLATE, family=FONT)

    # =========================================================================
    # STAGE A: OFFLINE PART A CORPUS & PART B CAUSAL TRAINING-PAIR PIPELINE
    # =========================================================================
    draw_zone(ax, 0.32, 8.20, 18.96, 3.68, ZONE_DATA_BG, ZONE_DATA_EC,
              "STAGE A: OFFLINE PART A CORPUS & PART B CAUSAL TRAINING-PAIR ENGINEERING", C_NAVY)

    # 3 Source Cylinders
    draw_cylinder(ax, 1.38, 10.95, 1.82, 0.72, "#FFFFFF", C_NAVY, "8 Public Corpora", "109.93 h (IndicVoices etc.)", fontsize=7.5)
    draw_cylinder(ax, 1.38, 9.95, 1.82, 0.68, "#FFFFFF", C_NAVY, "Volunteer Speech", "2.98 h (99 speakers)", fontsize=7.5)
    draw_cylinder(ax, 1.38, 8.95, 1.82, 0.72, "#FFFFFF", C_NAVY, "OmniVoice Synth", "86.50 h | 220v | 1.8k repairs", fontsize=7.4)

    # Trapezium Funnel #1
    draw_funnel_trapezium(ax, 3.55, 9.95, 1.82, 1.08, 1.32, C_RED_FILL, C_RED,
                          "Quality Gate", "10-60s | 24 kHz\nSNR & Verbatim\nLevel-1 Filter", fontsize=7.4)
    for sy in (10.95, 9.95, 8.95):
        arrow(ax, 2.30, sy, 2.80, 9.95, color=C_SLATE, rad=0.04 if sy < 9.95 else (-0.04 if sy > 9.95 else 0))

    # Part A Corpus Cylinder
    draw_cylinder(ax, 5.50, 10.75, 1.85, 0.90, C_BLUE_FILL, C_BLUE,
                  "Part A Corpus", "40,732 clips | 199.41 h\n(HF Private Gate G3)", fontsize=7.5)
    arrow(ax, 4.25, 10.22, 4.58, 10.70, color=C_NAVY)

    # Diamond: Speaker-Disjoint Split
    draw_diamond(ax, 5.50, 9.08, 2.15, 1.15, C_GOLD_FILL, C_AMBER,
                 "Speaker Split", "92 / 3 / 5 Disjoint\n37.5k / 1.2k / 2.0k", fontsize=7.1)
    arrow(ax, 5.50, 10.28, 5.50, 9.67, color=C_SLATE)

    # Untouched Test Cylinder
    draw_cylinder(ax, 7.65, 8.85, 1.65, 0.72, C_GRAY_FILL, C_MUTED, "Untouched Test", "1,998 clips (Test)", fontsize=7.1)
    arrow(ax, 6.57, 9.02, 6.82, 8.88, color=C_MUTED, ls=":")

    # Text / Target Branch Hexagons & Bulbul Trapezoid
    draw_hexagon(ax, 7.75, 10.95, 1.95, 0.84, C_AMBER_FILL, C_AMBER,
                 "Hindi Aligner", "Vakyansh CTC + Cadence\nCalibrated Words", fontsize=7.2)
    arrow(ax, 6.43, 10.85, 6.77, 10.95, color=C_NAVY)

    draw_hexagon(ax, 7.75, 9.90, 1.95, 0.84, C_AMBER_FILL, C_AMBER,
                 "MT & Variants", "IndicTrans2 + DeepSeek v4\nPrimary & Monotonic", fontsize=7.2)
    arrow(ax, 6.42, 10.45, 6.77, 9.95, color=C_NAVY)

    draw_horiz_trapezoid(ax, 9.95, 9.90, 1.72, 0.58, 1.00, C_TEAL_FILL, C_TEAL,
                         "bulbul:v3 TTS", "shubh en-IN 24kHz\npace=1.0, temp=0.7", fontsize=7.2)
    arrow(ax, 8.73, 9.90, 9.09, 9.90, color=C_TEAL)

    draw_hexagon(ax, 12.05, 9.90, 1.85, 0.84, C_AMBER_FILL, C_AMBER,
                 "MFA 3.4.5 + G2P", "100% EN Timestamps\n(Fixes 0-ms grid)", fontsize=7.2)
    arrow(ax, 10.81, 9.90, 11.12, 9.90, color=C_AMBER)

    draw_hexagon(ax, 14.40, 10.65, 2.25, 1.05, C_PURPLE_FILL, C_PURPLE,
                 "SimAlign + Deadlines", "mBERT L8 | lookahead K=1\nm=0.25s, head<=4s, +3s holds\ntail_cap=1.0s (80ms grid)", fontsize=6.9)
    arrow(ax, 8.73, 10.95, 13.27, 10.85, color=C_NAVY, rad=-0.03)
    arrow(ax, 12.98, 10.02, 13.30, 10.42, color=C_PURPLE)

    # Trapezium Funnel #2
    draw_funnel_trapezium(ax, 14.40, 9.00, 2.75, 1.52, 1.10, C_RED_FILL, C_RED,
                          "Silence Drop Gate", "-3,918 head>8s | -9 under\n0 Early Words Enforced", fontsize=6.9)
    arrow(ax, 14.40, 10.12, 14.40, 9.56, color=C_RED)

    # Click-free Splicer Hexagon -> Cached Part B Tokens Cylinder
    draw_hexagon(ax, 16.55, 9.00, 1.65, 0.82, C_TEAL_FILL, C_TEAL,
                 "5ms Fade Splicer", "80ms zero chunks\nShift EN timings", fontsize=7.1)
    arrow(ax, 15.10, 9.00, 15.72, 9.00, color=C_TEAL)

    draw_cylinder(ax, 18.28, 10.35, 1.72, 1.15, C_TEAL_FILL, C_TEAL,
                  "Part B Cache", "33,421 Train (172.5h)\n1,090 Val | 33-ch\nMimi + Text Tokens", fontsize=7.0)
    arrow(ax, 17.20, 9.30, 17.85, 9.75, color=C_TEAL, rad=-0.10)

    # =========================================================================
    # STAGE B: DUAL-STAGE LORA SFT, WiSE-FT WEIGHT SCALING, & DR. GRPO RL
    # =========================================================================
    draw_zone(ax, 0.32, 4.18, 18.96, 3.68, ZONE_TRAIN_BG, ZONE_TRAIN_EC,
              "STAGE B: CAUSAL LoRA SFT, DETERMINISTIC WiSE-FT WEIGHT SCALING, & CHECKPOINT-GATED DR. GRPO RL", C_AMBER)

    # Sub-stage 1: LoRA SFT
    draw_hexagon(ax, 1.48, 6.40, 1.92, 0.86, C_AMBER_FILL, C_AMBER,
                 "DynamicAugmenter", "Hindi-Only MUSAN/RIR\n(Clean English Target)", fontsize=7.0)
    arrow(ax, 5.50, 8.48, 1.48, 6.85, color=C_MUTED, ls="--", rad=0.04, label="Train/Val Speaker IDs", lx=3.55, ly=8.00)
    arrow(ax, 18.28, 9.75, 3.68, 6.92, color=C_TEAL, ls="-", rad=-0.04, label="33-ch Shifted Sequences", lx=12.15, ly=8.02)

    draw_rbox(ax, 3.68, 6.38, 2.08, 1.02, C_BLUE_FILL, C_BLUE,
              "LoRA SFT (Ver. 2)", "r=64, alpha=128 (354 mod)\n148.63M FP32 trainable\nTemporal + Depformer",
              fontsize=7.1, stack=True, badge=("SFT LoRA", "#DBEAFE", C_BLUE))
    arrow(ax, 2.44, 6.40, 2.63, 6.40, color=C_AMBER)

    draw_op_circle(ax, 3.68, 5.02, 0.31, "+", C_RED_FILL, C_RED, "2x Entity/Num\nWeighted CE Loss")
    arrow(ax, 3.68, 5.85, 3.68, 5.35, color=C_RED)

    # Sub-stage 2: WiSE-FT Blend & Calibration
    draw_op_circle(ax, 5.95, 6.38, 0.35, "⊕", C_PURPLE_FILL, C_PURPLE,
                   "WiSE-FT Blend\nW_base + s·(α/r)BA", label_pos="top")
    arrow(ax, 4.74, 6.38, 5.59, 6.38, color=C_BLUE, label="Ver. 2 ΔW", ly=6.55)

    draw_rbox(ax, 7.82, 6.38, 2.42, 1.12, "#FFFFFF", C_PURPLE,
              "Version 2 (Scaled Best)", "Temporal/Text x0.65 | Dep x0.40\nAudio temp=0.6 (Offline Decode)\nMetricX 7.48 | chrF++ 65.10 | I1 0.434\nUTMOS 3.96 | LAAL 4.54s",
              fontsize=6.8, badge=("PRE-RL BEST", C_PURPLE_FILL, C_PURPLE))
    arrow(ax, 6.31, 6.38, 6.60, 6.38, color=C_PURPLE)

    draw_diamond(ax, 5.95, 4.98, 2.48, 1.06, C_GOLD_FILL, C_AMBER,
                 "Val Calibration", "1,053+40 | 0/40 Noise\nNo Retraining", fontsize=6.8)
    arrow(ax, 5.95, 6.02, 5.95, 5.52, color=C_AMBER, ls=":")

    # Sub-stage 3: Checkpoint-Gated Dr. GRPO RL
    draw_cylinder(ax, 10.22, 6.55, 1.76, 0.90, C_GRAY_FILL, C_SLATE,
                  "RL Prompt Pool", "7,998 Part A Primary\n25% Noise Prepend\n(No Bulbul / No ASR)", fontsize=6.9)

    draw_rbox(ax, 12.50, 6.55, 2.20, 1.02, C_TEAL_FILL, C_TEAL,
              "Batched RL Rollouts", "Temporal r=16 (112 lin) [TRAIN]\nDepformer & Mimi Frozen [FRZ]\n10 x G=4 (temp 0.6) @ τ_k",
              fontsize=6.8, stack=True, badge=("RL POLICY", "#CCFBF1", C_TEAL))
    arrow(ax, 9.04, 6.20, 11.40, 6.30, color=C_TEAL, label="Init weights", lx=10.22, ly=5.68, rad=0.18)
    arrow(ax, 11.11, 6.55, 11.39, 6.55, color=C_SLATE)

    draw_funnel_trapezium(ax, 12.50, 5.04, 2.38, 1.38, 0.96, C_RED_FILL, C_RED,
                          "Dynamic Group Filter", "<=8 Non-Flat Groups\n(Drop Degenerate R)", fontsize=6.8)
    arrow(ax, 12.50, 6.02, 12.50, 5.53, color=C_RED)

    draw_diamond(ax, 15.12, 6.55, 2.62, 1.34, C_GOLD_FILL, C_AMBER,
                 "τ_k Rewards", "R1 chrF | R2 Neg | R3 Ent\nR4 chrF++ | R5 End\nLen/Rep/Filler Guards", fontsize=6.5)
    arrow(ax, 13.61, 6.55, 13.80, 6.55, color=C_AMBER)

    draw_op_circle(ax, 15.12, 5.02, 0.34, "L", C_RED_FILL, C_RED,
                   "Dr. GRPO + DAPO\nclip(0.2/0.28,3.0) | C=8k")
    arrow(ax, 15.12, 5.87, 15.12, 5.37, color=C_RED)
    arrow(ax, 13.20, 5.02, 14.77, 5.02, color=C_RED)

    # Ghost Ref + Val Guard Gate (cleanly inside x <= 19.0)
    draw_rbox(ax, 17.95, 6.55, 2.02, 0.88, "#FFFFFF", C_MUTED,
              "Ghost Ref (RL ×0)", "Audio KL_k3 (β=0.02)\nSame Scaled Best weights",
              fontsize=6.8, badge=("FROZEN", "#F1F5F9", C_MUTED))
    arrow(ax, 16.95, 6.15, 15.45, 5.15, color=C_MUTED, ls="--", label="KL_k3", lx=16.45, ly=5.60)

    draw_diamond(ax, 17.95, 5.04, 2.34, 1.08, C_PURPLE_FILL, C_PURPLE,
                 "RL Val Gate", "LR {3e-6,1e-5} | s in\n{0.5,0.75,1.0} | Parity", fontsize=6.6)
    arrow(ax, 15.47, 5.02, 16.77, 5.04, color=C_PURPLE)
    # Feedback loop back to RL Policy
    arrow(ax, 14.80, 5.26, 13.30, 6.03, color=C_TEAL, ls="-", rad=-0.20, label="1 step/batch (bf16)", lx=13.88, ly=5.72)

    # =========================================================================
    # STAGE C: HIBIKI-ZERO 3B STREAMING RUNTIME & OFFLINE CONTAINER GATE G1
    # =========================================================================
    draw_zone(ax, 0.32, 0.35, 18.96, 3.38, ZONE_SERVE_BG, ZONE_SERVE_EC,
              "STAGE C: HIBIKI-ZERO 3B STREAMING ARCHITECTURE & OFFLINE WEBSOCKET CONTAINER (GATE G1 — ZERO EXTERNAL CASCADES)", C_TEAL)

    draw_parallelogram(ax, 1.48, 2.00, 2.00, 1.08, 0.16, C_BLUE_FILL, C_BLUE,
                       "Hindi Stream In", "24 kHz Mono PCM16\n80 ms (3,840 B) ticks\n12.5 Hz + input_end", fontsize=7.1)

    draw_horiz_trapezoid(ax, 3.80, 2.00, 1.82, 1.18, 0.66, C_TEAL_FILL, C_TEAL,
                         "Mimi Encoder", "Frozen (232M)\n24kHz -> 16 Src\nRVQ @ 12.5 Hz", fontsize=7.1)
    arrow(ax, 2.50, 2.00, 2.88, 2.00, color=C_BLUE)

    draw_rbox(ax, 5.95, 2.00, 1.88, 1.24, "#FFFFFF", C_NAVY,
              "33-Channel Clock", "16 Src HI Audio\n+ 1 EN Text Prefix\n+ 16 Tgt EN Audio\nmax_delay=2 (160ms)", fontsize=6.9)
    arrow(ax, 4.72, 2.00, 5.00, 2.00, color=C_TEAL)

    draw_rbox(ax, 8.65, 2.00, 2.65, 1.38, C_BLUE_FILL, C_BLUE,
              "Temporal Transformer", "28 Causal Layers (1.762B, ctx=3000)\nbf16 req. (L2 pos=0 outlier sink)\nMerged Ver. 2 (×0.65) + RL (r=16)",
              fontsize=7.1, stack=True, badge=("ADAPTED", "#DBEAFE", C_BLUE))
    arrow(ax, 6.90, 2.00, 7.31, 2.00, color=C_NAVY)

    draw_diamond(ax, 11.70, 2.82, 2.48, 1.06, C_GOLD_FILL, C_AMBER,
                 "Token Wait Gate", "PAD=3 (Wait SOV)\nvs EN Text Token", fontsize=6.8)
    arrow(ax, 9.98, 2.45, 10.46, 2.82, color=C_AMBER)

    draw_rbox(ax, 12.00, 1.35, 2.65, 1.16, C_PURPLE_FILL, C_PURPLE,
              "Depth Transformer (Depformer)", "6 Layers (906M) | 16 Serial CB/tick\nCB0 Semantic (100/115) + CB1..15 (1/115)\nMerged Ver. 2 (×0.40) | audio temp=0.6",
              fontsize=6.8, stack=True, badge=("RL FROZEN", "#F3E8FF", C_PURPLE))
    arrow(ax, 9.98, 1.62, 10.66, 1.42, color=C_NAVY, label="h_t", lx=10.30, ly=1.65)
    arrow(ax, 11.75, 2.28, 11.82, 1.95, color=C_AMBER, label="Text t", lx=12.18, ly=2.14)

    draw_horiz_trapezoid(ax, 14.92, 2.00, 1.90, 0.66, 1.22, C_TEAL_FILL, C_TEAL,
                         "Mimi Decoder", "Frozen (232M)\n16 RVQ -> 24 kHz\nMono English PCM16", fontsize=7.0)
    arrow(ax, 13.34, 1.50, 13.96, 1.88, color=C_PURPLE, label="16 CBs", lx=13.70, ly=1.36)

    arrow(ax, 13.34, 1.05, 5.95, 1.35, color=C_MUTED, ls=":", rad=0.12,
          label="Autoregressive t-1 Feedback (Text + 16 Target RVQ -> Next 80 ms Frame)", lx=9.55, ly=0.58)

    draw_parallelogram(ax, 17.68, 2.00, 2.62, 1.32, 0.14, C_TEAL_FILL, C_TEAL,
                       "Offline Server /ws", "0.0.0.0:8000 (/ws)\n/health <300s | <=1s chunks\nsession_complete <30s\n1xH100 | Zero Cascades", fontsize=6.8)
    arrow(ax, 15.88, 2.00, 16.36, 2.00, color=C_TEAL)

    # Deploy Final Merged Checkpoint connector cleanly between Stage B and Stage C
    arrow(ax, 17.95, 4.49, 8.65, 2.72, color=C_PURPLE, ls="--", rad=0.04,
          label="Deploy Final Merged Checkpoint (Audio temp=0.6, Self-Contained)", lx=13.85, ly=3.95)

    out_dir = r"e:\sarvam\assets\figures"
    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, "Architecture_EndTerm.png")
    svg_path = os.path.join(out_dir, "Architecture_EndTerm.svg")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("Saved:", png_path, svg_path)


if __name__ == "__main__":
    main()

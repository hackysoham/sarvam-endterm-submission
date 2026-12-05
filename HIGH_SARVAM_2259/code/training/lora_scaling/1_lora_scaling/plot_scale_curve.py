"""Metric vs LoRA scale for the v9 adapter sweep (validation: 1,053 clips; intent: 500 clips).
Bootstrap 95% CI bands for MetricX and intent (per-clip data); point values for the rest.
  python plot_scale_curve.py  -> scale_curve.png (+ scale_curve_table.csv)"""
import json
import random
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(__file__).parent / "curve_data"
RUNS = {"sweep_base": 0.0, "sweep_x040": 0.40, "sweep_x050": 0.50, "sweep_x055": 0.55, "sweep_x060": 0.60,
        "sweep_x065": 0.65, "sweep_x070": 0.70, "sweep_x075": 0.75, "sweep_x080": 0.80, "sweep_x085": 0.85,
        "sweep_x090": 0.90, "sweep_x100": 1.00}
SERIES, TEXT, TEXT2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
score = json.load(open(D / "scale_sweep_score.json"))
qe = {m.group(1): float(m.group(2)) for m in re.finditer(r"^(sweep_\w+)\s+QE-MetricX ([\d.]+)",
                                                         (D / "scale_sweep_qe.txt").read_text(), re.M)}


def boot(vals, n=2000, seed=0):
    rng = random.Random(seed)
    means = sorted(sum(vals[rng.randrange(len(vals))] for _ in vals) / len(vals) for _ in range(n))
    return sum(vals) / len(vals), means[int(0.025 * n)], means[int(0.975 * n)]


rows = []
for run, s in sorted(RUNS.items(), key=lambda kv: kv[1]):
    mx = list(json.load(open(D / f"{run}.metricx.json")).values())
    it = [1.0 if json.loads(l)["pass"] else 0.0 for l in open(D / f"judge_{run}.jsonl") if l.strip()]
    a = score[run]["all"]
    rows.append(dict(scale=s, run=run, metricx=boot(mx), intent=boot(it), n_intent=len(it), qe=qe[run],
                     chrf=a["chrf_corpus"], laal=a["laal_s"], pauses=a["pauses_per_min"]))

with open(Path(__file__).parent / "scale_curve_table.csv", "w") as f:
    f.write("scale,run,intent,intent_lo,intent_hi,metricx,metricx_lo,metricx_hi,qe,chrf,laal_s,pauses_per_min\n")
    for r in rows:
        f.write(f"{r['scale']},{r['run']},{r['intent'][0]:.3f},{r['intent'][1]:.3f},{r['intent'][2]:.3f},"
                f"{r['metricx'][0]:.3f},{r['metricx'][1]:.3f},{r['metricx'][2]:.3f},{r['qe']:.3f},{r['chrf']:.2f},"
                f"{r['laal']:.3f},{r['pauses']:.2f}\n")

panels = [("intent", "Intent pass rate (higher is better)", True),
          ("metricx", "MetricX (lower is better)", True),
          ("qe", "QE-MetricX (lower is better)", False),
          ("chrf", "chrF (higher is better)", False),
          ("laal", "Latency LAAL, s (lower is better)", False),
          ("pauses", "Long pauses per min (lower is better)", False)]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "text.color": TEXT})
fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), dpi=150)
xs = [r["scale"] for r in rows]
for ax, (key, title, ci) in zip(axes.flat, panels):
    ys = [r[key][0] if ci else r[key] for r in rows]
    if ci:
        ax.fill_between(xs, [r[key][1] for r in rows], [r[key][2] for r in rows], color=SERIES, alpha=0.15,
                        linewidth=0, label="95% CI")
    ax.plot(xs[:2], ys[:2], color=SERIES, linewidth=1.5, linestyle=(0, (2, 3)), zorder=3)   # no points in 0-0.4
    ax.plot(xs[1:], ys[1:], color=SERIES, linewidth=2, zorder=3)
    ax.scatter(xs, ys, s=28, color=SERIES, edgecolor="white", linewidth=1.5, zorder=4)
    ax.axvline(0.65, color=TEXT2, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    for x, lab in ((0.0, "base"), (0.65, "×0.65 pick"), (1.0, "v9")):
        y = ys[xs.index(x)]
        ax.annotate(f"{lab}\n{y:.3f}" if key == "intent" else f"{lab}\n{y:.2f}", (x, y), textcoords="offset points",
                    xytext=(6, 10) if x == 0.65 else (0, 9), ha="left" if x == 0.65 else "center", fontsize=8,
                    color=TEXT, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9), zorder=5)
    ax.set_title(title, fontsize=10.5, color=TEXT, loc="left")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xticks([0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlim(-0.05, 1.05)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * 0.18)
for ax in axes[1]:
    ax.set_xlabel("LoRA scale (0 = base, 1.0 = v9)")
fig.suptitle("v9 adapter scaled: metric vs scale — validation set (1,053 clips; intent on 500); bands = bootstrap 95% CI",
             fontsize=11.5, color=TEXT, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.96))
out = Path(__file__).parent / "scale_curve.png"
fig.savefig(out, facecolor="white")
print("wrote", out)
for r in rows:
    print(f"{r['scale']:.2f}  intent {r['intent'][0]:.3f} [{r['intent'][1]:.3f},{r['intent'][2]:.3f}]  "
          f"MetricX {r['metricx'][0]:.3f} [{r['metricx'][1]:.3f},{r['metricx'][2]:.3f}]  QE {r['qe']:.2f}  "
          f"chrF {r['chrf']:.1f}  LAAL {r['laal']:.2f}  pauses {r['pauses']:.2f}")

from pathlib import Path
import csv
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PAPER_DIR = Path(__file__).resolve().parents[2]
STUDIO_DIR = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_DIR))

from q1_figure_kit import apply_style, style_axes, export_figure, add_clean_lateral_callout, place_top_legend, OI

apply_style(preset="ieee_journal", base_font=9.5, title_font=10.0, tick_font=8.8, legend_font=8.8)

on_csv = PAPER_DIR / "experiments" / "results" / "solver_online_summary.csv"
q_csv = PAPER_DIR / "experiments" / "results" / "solver_by_q.csv"

with on_csv.open("r", encoding="utf-8", newline="") as fh:
    on_rows = list(csv.DictReader(fh))
with q_csv.open("r", encoding="utf-8", newline="") as fh:
    q_rows = list(csv.DictReader(fh))

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.45, 3.45), gridspec_kw={"width_ratios": [1.0, 1.20]})
fig.subplots_adjust(left=0.095, right=0.985, bottom=0.18, wspace=0.28)

# Panel (a): Held-out online solver comparison (log y)
s_labels = ["Scalar\nbisection", "Neural +\nscalar", "Generic\nHiGHS LP"]
times = [float(r["mean_online_ms"]) for r in on_rows]
cols = [OI["blue"], OI["green"], OI["vermilion"]]
x0 = np.arange(len(s_labels))

bars = ax0.bar(x0, times, width=0.52, color=cols, edgecolor="#2C3E50", linewidth=0.8, zorder=3)
for rect, val in zip(bars, times):
    ax0.text(rect.get_x() + rect.get_width() / 2.0, val * 1.18, f"{val:.4f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#1A1A1A")

ax0.set_yscale("log")
ax0.set_ylim(0.10, 55.0)
ax0.set_xticks(x0)
ax0.set_xticklabels(s_labels, fontsize=8.8)
ax0.set_ylabel("Mean Online Time (ms; log scale)", fontsize=9.0)
ax0.set_title("(a) Held-Out Online Comparison", fontsize=9.6, fontweight="bold", pad=7)
style_axes(ax0, grid="major")
ax0.xaxis.grid(False)

add_clean_lateral_callout(
    ax0,
    xy=(2.0, 10.5),
    xytext=(1.38, 12.0),
    text="LP / scalar median\nratio: 71.36x",
    color=OI["vermilion"],
    side="left",
    shrinkB=5.0,
    fontsize=9.0,
    bold=True,
)

# Panel (b): Component computation by user count Q
qs = [int(r["Q"]) for r in q_rows]
sc = [float(r["scalar_ms"]) for r in q_rows]
lp = [float(r["generic_lp_ms"]) for r in q_rows]
iq = [float(r["interval_quantile_ms"]) for r in q_rows]

ax1.semilogy(qs, lp, marker="s", color=OI["vermilion"], linewidth=1.8, markersize=5.8, label="Generic LP online", zorder=4)
ax1.semilogy(qs, iq, marker="^", color=OI["orange"], linestyle="--", linewidth=1.8, markersize=6.0, label="Interval-quantile stage", zorder=4)
ax1.semilogy(qs, sc, marker="o", color=OI["blue"], linewidth=1.8, markersize=5.8, label="Scalar online", zorder=4)

for qv, sv in zip(qs, sc):
    ax1.text(qv, sv * 0.72, f"{sv:.3f}", ha="center", va="top", fontsize=8.6, color=OI["blue"])
for qv, lv in zip(qs, lp):
    ax1.text(qv, lv * 1.18, f"{lv:.1f}", ha="center", va="bottom", fontsize=8.6, color=OI["vermilion"])
for qv, iv in zip(qs, iq):
    ax1.text(qv, iv * 0.72, f"{iv:.2f}", ha="center", va="top", fontsize=8.6, color=OI["orange"])

ax1.set_xticks(qs)
ax1.set_xticklabels([str(q) for q in qs], fontsize=9.0)
ax1.set_xlim(1.6, 6.4)
ax1.set_ylim(0.10, 55.0)
ax1.set_xlabel("Number of Users $Q$", fontsize=9.2)
ax1.set_ylabel("Mean Component Time (ms; log scale)", fontsize=9.0)
ax1.set_title("(b) Computation by User Count", fontsize=9.6, fontweight="bold", pad=7)
style_axes(ax1, grid="major")

handles = [
    Line2D([0], [0], color=OI["blue"], marker="o", linewidth=1.8, markersize=5.8, label="Scalar online"),
    Line2D([0], [0], color=OI["vermilion"], marker="s", linewidth=1.8, markersize=5.6, label="Generic HiGHS LP online"),
    Line2D([0], [0], color=OI["orange"], marker="^", linestyle="--", linewidth=1.8, markersize=6.0, label="Interval-quantile stage"),
]
place_top_legend(fig, handles=handles, labels=[h.get_label() for h in handles], ncol=3, y=0.91, top_margin=0.77, fontsize=9.0)

out_dir = Path(__file__).resolve().parent
overleaf_pdf = PAPER_DIR / "overleaf_package" / "fig4.pdf"
export_figure(
    fig,
    out_dir=out_dir,
    stem="fig4",
    overleaf_pdf=overleaf_pdf,
    source_csvs=[on_csv, q_csv],
    preset="ieee_journal",
    dpi=600,
    notes="Held-out solver-only time comparison and component runtime scaling across Q in {2, 3, 4, 6}.",
)
plt.close(fig)

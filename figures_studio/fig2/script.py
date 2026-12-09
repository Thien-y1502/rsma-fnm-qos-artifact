from pathlib import Path
import csv
import sys
import numpy as np
from scipy.special import gamma, gammainc
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PAPER_DIR = Path(__file__).resolve().parents[2]
STUDIO_DIR = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_DIR))

from q1_figure_kit import (
    apply_style,
    style_axes,
    export_figure,
    place_top_legend,
    add_clean_lateral_callout,
    OI,
)

apply_style(preset="ieee_journal", base_font=9.5, title_font=10.0, tick_font=8.8, legend_font=8.8)

m = 1.5
omega = 1.0
s_values = [1.2, 1.7, 3.0, 12.0]


def fnm_cdf(x: np.ndarray, s: float, m_val: float = m, omega_val: float = omega) -> np.ndarray:
    z = (m_val * s * x) / ((s - 1.0) * omega_val)
    p_mz = gammainc(m_val, z)
    p_ms = gammainc(m_val + s, z)
    ratio = gamma(m_val + s) / gamma(m_val)
    return p_mz - (z ** (-s)) * ratio * p_ms


x_full = np.logspace(-3, 2, 400)
x_ins = np.logspace(np.log10(0.3), np.log10(8.0), 220)
x_low = np.logspace(-3, np.log10(0.45), 320)
x0 = omega * (m + 1.0) * (1.2 - 1.0) / (m * 1.2)

csv_path = PAPER_DIR / "experiments" / "results" / "fnm_cdf_curves.csv"
with csv_path.open("w", encoding="utf-8", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(["x_over_omega", "F_s1p2", "F_s1p7", "F_s3p0", "F_s12p0"])
    cols = [fnm_cdf(x_full, s) for s in s_values]
    for idx in range(len(x_full)):
        writer.writerow([f"{x_full[idx]:.8g}"] + [f"{c[idx]:.8g}" for c in cols])

colors = [OI["vermilion"], OI["orange"], OI["sky"], OI["blue"]]
styles = ["-", "--", "-.", ":"]

fig, (ax0, ax1, ax2) = plt.subplots(
    1, 3, figsize=(7.65, 3.15), gridspec_kw={"wspace": 0.34, "width_ratios": [1.05, 0.95, 1.05]}
)
fig.subplots_adjust(left=0.075, right=0.985, bottom=0.19)

# Panel (a): Full gain axis showing global CDF crossing
for s, col, ls in zip(s_values, colors, styles):
    ax0.semilogx(x_full, fnm_cdf(x_full, s), color=col, linestyle=ls, linewidth=1.7, label=f"$s = {s:g}$", zorder=3)

ax0.set_xlim(1e-3, 1e2)
ax0.set_ylim(-0.02, 1.04)
ax0.set_xlabel(r"Threshold $x / \Omega$", fontsize=9.0)
ax0.set_ylabel(r"FNM Outage CDF $F_s(x)$", fontsize=9.0)
ax0.set_title("(a) Global CDF Crossing", fontsize=9.5, fontweight="bold", pad=7)
style_axes(ax0, grid="major")

# Panel (b): Dedicated side-by-side sign-change panel (zero inset_axes!)
diff = fnm_cdf(x_ins, 1.2) - fnm_cdf(x_ins, 12.0)
ax1.semilogx(x_ins, diff, color=OI["slate"], linewidth=1.7, zorder=3)
ax1.axhline(0.0, color="#6B7280", linestyle="--", linewidth=1.0, zorder=2)
cross_idx = int(np.argmin(np.abs(diff)))
ax1.scatter([x_ins[cross_idx]], [0.0], color=OI["vermilion"], s=34, zorder=5, edgecolor="white", linewidth=0.7)
ax1.set_xticks([0.5, 1.0, 2.0, 5.0])
ax1.set_xticklabels(["0.5", "1", "2", "5"])
ax1.xaxis.set_minor_formatter(plt.NullFormatter())
ax1.set_xlim(0.3, 8.0)
ax1.set_ylim(-0.045, 0.085)
ax1.set_xlabel(r"Threshold $x / \Omega$", fontsize=9.0)
ax1.set_ylabel(r"$F_{1.2}(x) - F_{12}(x)$", fontsize=9.0)
ax1.set_title("(b) Crossing Sign Change", fontsize=9.5, fontweight="bold", pad=7)
style_axes(ax1, grid="major")

# Panel (c): Threshold-local region x <= x0
for s, col, ls in zip(s_values, colors, styles):
    ax2.semilogx(x_low, fnm_cdf(x_low, s), color=col, linestyle=ls, linewidth=1.7, zorder=3)

ax2.axvline(x0, color=OI["slate"], linestyle="--", linewidth=1.25, zorder=2)
ax2.axvspan(1e-3, x0, color="#EEF8F4", alpha=0.7, zorder=0)
ax2.axhline(0.05, color=OI["green"], linestyle="--", linewidth=1.25, zorder=2)

f_12 = fnm_cdf(x_low, 1.2)
kappa_rob = float(np.interp(0.05, f_12, x_low))
ax2.scatter([kappa_rob], [0.05], color=OI["green"], s=36, zorder=5, edgecolor="#1A1A1A", linewidth=0.8)

add_clean_lateral_callout(
    ax2,
    xy=(kappa_rob, 0.05),
    xytext=(0.0014, 0.25),
    text=r"$\kappa_{\mathrm{rob}} = F_{s_-}^{-1}(\epsilon)$",
    color=OI["green"],
    side="right",
    shrinkB=5.0,
    fontsize=9.0,
    bold=True,
)
add_clean_lateral_callout(
    ax2,
    xy=(x0, 0.36),
    xytext=(0.065, 0.43),
    text=r"$x_0 = 0.278\Omega$",
    color=OI["slate"],
    side="left",
    shrinkB=5.0,
    fontsize=9.0,
    bold=True,
)

ax2.set_xlim(1e-3, 0.45)
ax2.set_ylim(-0.01, 0.56)
ax2.set_xlabel(r"Threshold $x / \Omega$", fontsize=9.0)
ax2.set_ylabel(r"FNM Outage CDF $F_s(x)$", fontsize=9.0)
ax2.set_title(r"(c) Lower Endpoint ($x \leq x_0$)", fontsize=9.5, fontweight="bold", pad=7)
style_axes(ax2, grid="major")

handles = [Line2D([0], [0], color=col, linestyle=ls, linewidth=1.7, label=f"$s = {s:g}$") for s, col, ls in zip(s_values, colors, styles)]
handles.append(Line2D([0], [0], color=OI["green"], linestyle="--", linewidth=1.25, label=r"$\epsilon = 0.05$"))
place_top_legend(fig, handles=handles, labels=[h.get_label() for h in handles], ncol=5, y=0.91, top_margin=0.77, fontsize=9.0)

out_dir = Path(__file__).resolve().parent
overleaf_pdf = PAPER_DIR / "overleaf_package" / "fig2.pdf"
export_figure(
    fig,
    out_dir=out_dir,
    stem="fig2",
    overleaf_pdf=overleaf_pdf,
    source_csvs=[csv_path],
    preset="ieee_journal",
    dpi=600,
    notes="Split 3-panel FNM CDF crossing, crossing difference curve, and threshold-local exact worst endpoint at s_- = 1.2 (zero inset_axes).",
)
plt.close(fig)

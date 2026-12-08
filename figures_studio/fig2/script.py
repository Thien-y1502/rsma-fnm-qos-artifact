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

from q1_figure_kit import apply_style, style_axes, export_figure, ortho_callout, OI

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
x_low = np.logspace(-3, np.log10(0.45), 320)
x0 = omega * (m + 1.0) * (1.2 - 1.0) / (m * 1.2)

# Persist exact computed curves to CSV for provenance
csv_path = PAPER_DIR / "experiments" / "results" / "fnm_cdf_curves.csv"
with csv_path.open("w", encoding="utf-8", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(["x_over_omega", "F_s1p2", "F_s1p7", "F_s3p0", "F_s12p0"])
    cols = [fnm_cdf(x_full, s) for s in s_values]
    for idx in range(len(x_full)):
        writer.writerow([f"{x_full[idx]:.8g}"] + [f"{c[idx]:.8g}" for c in cols])

colors = [OI["vermilion"], OI["orange"], OI["sky"], OI["blue"]]
styles = ["-", "--", "-.", ":"]

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.45, 3.20))
fig.subplots_adjust(left=0.085, right=0.985, top=0.81, bottom=0.18, wspace=0.28)

# Panel (a): Full gain axis showing global CDF crossing
for s, col, ls in zip(s_values, colors, styles):
    ax0.semilogx(x_full, fnm_cdf(x_full, s), color=col, linestyle=ls, linewidth=1.7, label=f"$s = {s:g}$", zorder=3)

ax0.set_xlim(1e-3, 1e2)
ax0.set_ylim(-0.02, 1.04)
ax0.set_xlabel(r"Normalized Threshold $x / \Omega$", fontsize=9.2)
ax0.set_ylabel(r"FNM Outage CDF $F_s(x)$", fontsize=9.2)
ax0.set_title("(a) Crossing Rules Out Global Endpoint", fontsize=9.6, fontweight="bold", pad=7)
style_axes(ax0, grid="major")

# Clean inset showing sign change F_1.2(x) - F_12(x)
ins = ax0.inset_axes([0.52, 0.14, 0.44, 0.34])
x_ins = np.logspace(np.log10(0.3), np.log10(8.0), 200)
diff = fnm_cdf(x_ins, 1.2) - fnm_cdf(x_ins, 12.0)
ins.semilogx(x_ins, diff, color=OI["slate"], linewidth=1.4)
ins.axhline(0.0, color="#6B7280", linestyle="--", linewidth=0.9)
ins.set_xticks([0.5, 1.0, 2.0, 5.0])
ins.set_xticklabels(["0.5", "1", "2", "5"])
ins.xaxis.set_minor_formatter(plt.NullFormatter())
ins.set_title(r"$F_{1.2}(x) - F_{12}(x)$", fontsize=8.6, pad=2)
ins.tick_params(labelsize=8.6)
ins.set_ylim(-0.04, 0.08)
ins.grid(True, linestyle=":", linewidth=0.5, alpha=0.45)

# Panel (b): Threshold-local region x <= x0
for s, col, ls in zip(s_values, colors, styles):
    ax1.semilogx(x_low, fnm_cdf(x_low, s), color=col, linestyle=ls, linewidth=1.7, zorder=3)

ax1.axvline(x0, color=OI["slate"], linestyle="--", linewidth=1.25, zorder=2)
ax1.axvspan(1e-3, x0, color="#EEF8F4", alpha=0.7, zorder=0)
ax1.axhline(0.05, color=OI["green"], linestyle="--", linewidth=1.25, zorder=2)

# Find exact kappa_rob at epsilon = 0.05 for s = 1.2
f_12 = fnm_cdf(x_low, 1.2)
kappa_rob = float(np.interp(0.05, f_12, x_low))
ax1.scatter([kappa_rob], [0.05], color=OI["green"], s=36, zorder=5, edgecolor="#1A1A1A", linewidth=0.8)

ortho_callout(
    ax1,
    r"$\kappa_{\mathrm{rob}} = F_{s_-}^{-1}(\epsilon)$",
    xy=(kappa_rob, 0.05),
    xytext=(0.0020, 0.23),
    color=OI["green"],
    mode="vh",
    fontsize=8.6,
)
ortho_callout(
    ax1,
    r"$x_0 = 0.278\Omega$",
    xy=(x0, 0.36),
    xytext=(0.032, 0.45),
    color=OI["slate"],
    mode="hv",
    fontsize=8.6,
)

ax1.set_xlim(1e-3, 0.45)
ax1.set_ylim(-0.01, 0.56)
ax1.set_xlabel(r"Normalized Threshold $x / \Omega$", fontsize=9.2)
ax1.set_ylabel(r"FNM Outage CDF $F_s(x)$", fontsize=9.2)
ax1.set_title(r"(b) Exact Lower Endpoint Within $x \leq x_0$", fontsize=9.6, fontweight="bold", pad=7)
style_axes(ax1, grid="major")

handles = [Line2D([0], [0], color=col, linestyle=ls, linewidth=1.7, label=f"$s = {s:g}$") for s, col, ls in zip(s_values, colors, styles)]
handles.append(Line2D([0], [0], color=OI["green"], linestyle="--", linewidth=1.25, label=r"$\epsilon = 0.05$"))
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.975), ncol=5, frameon=False, fontsize=8.8, columnspacing=1.2)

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
    notes="Analytic FNM CDF crossing and threshold-local exact worst endpoint at s_- = 1.2 (m = 1.5, Omega = 1).",
)
plt.close(fig)

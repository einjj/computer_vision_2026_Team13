"""Report figure: defect area ratio and pixel imbalance vs. Delta_PI for the 58 categories (Sec. 4.2).

Left: median defect area ratio (log x). Right: pixel imbalance = normal / defect pixels (log x).
One point per category, colored and marked by dataset as in fig1_scatter. The dashed line is a
least-squares fit of Delta_PI on log10(x), drawn only as a visual guide; the printed rho and
95% CI are the teammate's Spearman values (correlations.csv, 10,000 bootstrap resamples).

Reads (read only): OUT_DIR/cross_dataset/dPI_stats/{category_stats,correlations}.csv
Writes next to this script: fig_area_dpi.pdf / .png

Usage (repo root, EWHACV_DRIVE set): python docs/report/figures/make_fig_area.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from paths import OUT_DIR  # noqa: E402

STYLE = {  # same order, colors and markers as make_fig1.py
    "MVTec":         ("MVTec AD",      "#257de0", "o"),
    "VisA":          ("VisA",          "#f47230", "s"),
    "BTAD":          ("BTAD",          "#00b894", "D"),
    "MPDD":          ("MPDD",          "#f2a600", "^"),
    "DAGM":          ("DAGM",          "#ee7fac", "v"),
    "DTD-Synthetic": ("DTD-Synthetic", "#008a17", "P"),
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e0e0e0"

st = OUT_DIR / "cross_dataset/dPI_stats"
df = pd.read_csv(st / "category_stats.csv")
assert len(df) == 58 and set(df.dataset) == set(STYLE)
df["gap"] = df.P_AUROC - df.I_AUROC
df["area_pct"] = 100 * df.defect_area_median
corr = pd.read_csv(st / "correlations.csv").query("subset == 'all' and Y == 'dPI'").set_index("X")

PANELS = [("area_pct", "defect_area_median", "Defect area ratio (%)", (0.97, 0.97, "top")),
          ("pixel_ratio", "log10_pixel_ratio", "Pixel imbalance (normal : defect)", (0.97, 0.03, "bottom"))]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                     "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42, "mathtext.fontset": "stix"})
fig, axes = plt.subplots(1, 2, figsize=(3.25, 2.35), sharey=True)
for ax, (col, ckey, xlabel, (tx, ty, va)) in zip(axes, PANELS):
    ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
    for key, (label, color, marker) in STYLE.items():
        d = df[df.dataset == key]
        ax.scatter(d[col], d.gap, s=14, marker=marker, color=color, edgecolor="white",
                   linewidth=0.5, label=label, zorder=3)
    lx = np.log10(df[col]); b, a = np.polyfit(lx, df.gap, 1)
    xs = np.linspace(lx.min(), lx.max(), 50)
    ax.plot(10 ** xs, a + b * xs, color=TEXT, lw=0.8, ls="--", zorder=2)
    c = corr.loc[ckey]
    ax.text(tx, ty, rf"$\rho = {c.spearman_r:.2f}$" + "\n" + f"[{c.ci95_low:.2f}, {c.ci95_high:.2f}]".replace("-", "\u2212"),
            transform=ax.transAxes, ha="right", va=va, fontsize=7, color=TEXT)
    ax.set_xscale("log"); ax.set_xlabel(xlabel, fontsize=7)
    ax.grid(color=GRID, lw=0.5, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel(r"$\Delta_{PI}$ (pp)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, fontsize=6.5, frameon=False, handletextpad=0.1,
           columnspacing=0.8, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.86))
fig.savefig(HERE / "fig_area_dpi.pdf")
fig.savefig(HERE / "fig_area_dpi.png", dpi=300)
print(corr.loc[["defect_area_median", "log10_pixel_ratio"], ["spearman_r", "ci95_low", "ci95_high"]].round(3))
print("area range %", df.area_pct.min().round(3), df.area_pct.max().round(2),
      "| imbalance range", df.pixel_ratio.min().round(1), df.pixel_ratio.max().round(0))

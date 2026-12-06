"""Figure 1 of the report: pixel AUROC vs. image AUROC for the 58 categories.

Reads the teammate's per-category table (read only):
    OUT_DIR/cross_dataset/dPI_stats/category_stats.csv
Writes next to this script: fig1_scatter.pdf (for LaTeX) and fig1_scatter.png (preview).

Usage (repo root, EWHACV_DRIVE set): python docs/report/figures/make_fig1.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from paths import OUT_DIR  # noqa: E402

# fixed categorical order (reference palette slots 1-6) + a marker per dataset,
# so datasets stay distinguishable without color (print / color-vision deficiency)
STYLE = {
    "MVTec":         ("MVTec AD",      "#257de0", "o"),
    "VisA":          ("VisA",          "#f47230", "s"),
    "BTAD":          ("BTAD",          "#00b894", "D"),
    "MPDD":          ("MPDD",          "#f2a600", "^"),
    "DAGM":          ("DAGM",          "#ee7fac", "v"),
    "DTD-Synthetic": ("DTD-Synthetic", "#008a17", "P"),
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e0e0e0"

df = pd.read_csv(OUT_DIR / "cross_dataset/dPI_stats/category_stats.csv")
assert len(df) == 58 and set(df.dataset) == set(STYLE)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                     "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42, "mathtext.fontset": "stix"})
fig, ax = plt.subplots(figsize=(3.25, 2.9))

lo = 50
ax.fill_between([lo, 100], [lo, 100], [100, 100], color="#f2f2f2", zorder=0, lw=0)
ax.plot([lo, 100], [lo, 100], color=MUTED, lw=0.8, ls="--", zorder=1)
ax.text(52, 74, r"$\Delta_{PI} > 0$" + "\n(pixel > image)", fontsize=7, color=MUTED, va="top")

for key, (label, color, marker) in STYLE.items():
    d = df[df.dataset == key]
    ax.scatter(d.I_AUROC, d.P_AUROC, s=22, marker=marker, color=color,
               edgecolor="white", linewidth=0.6, label=label, zorder=3)

# the two MPDD categories compared in the introduction: similar pixel AUROC, very different image AUROC
for cat, xytext, ha in [("bracket_white", (57.5, 80.5), "left"), ("metal_plate", (100.3, 77.3), "right")]:
    r = df[(df.dataset == "MPDD") & (df.category == cat)].iloc[0]
    ax.annotate(f"MPDD {cat}\n(image {r.I_AUROC:.1f}, pixel {r.P_AUROC:.1f})",
                xy=(r.I_AUROC, r.P_AUROC), xytext=xytext, ha=ha,
                fontsize=6.5, color=TEXT, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))

ax.set_xlim(lo, 100.5); ax.set_ylim(lo, 100.5)
ax.set_aspect("equal")
ax.set_xlabel("Image AUROC (%)"); ax.set_ylabel("Pixel AUROC (%)")
ax.grid(color=GRID, lw=0.5, zorder=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="lower right", fontsize=6.5, frameon=False, handletextpad=0.2, borderaxespad=0.2)
fig.tight_layout(pad=0.3)
fig.savefig(HERE / "fig1_scatter.pdf")
fig.savefig(HERE / "fig1_scatter.png", dpi=300)
print("min I", df.I_AUROC.min(), "min P", df.P_AUROC.min(), "P>I", (df.P_AUROC > df.I_AUROC).sum())

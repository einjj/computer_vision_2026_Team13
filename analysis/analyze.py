"""Correlations, dataset summary and figures from category_stats.csv.

Outputs (next to category_stats.csv):
  correlations.csv             all 58 categories
  correlations_no_ceiling.csv  I_AUROC == 100 categories removed
  dataset_summary.csv
  figures/*.png

Spearman correlation with 95% bootstrap CI over categories (10000 resamples, seed 0).

Usage (from the repo root):  python analysis/analyze.py [--out DIR]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

N_BOOT = 10_000
SEED = 0
CEILING = 100.0

X_VARS = {"log10_pixel_ratio": "log10(pixel_ratio)",
          "defect_area_median": "defect_area_median"}
Y_VARS = {"P_AUROC": "P_AUROC", "I_AUROC": "I_AUROC", "dPI": "dPI (P_AUROC − I_AUROC)",
          "P_F1": "P_F1"}

DATASET_ORDER = ["MVTec", "VisA", "BTAD", "MPDD", "DAGM", "DTD-Synthetic"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
STYLE = {d: (c, m) for d, c, m in zip(DATASET_ORDER, COLORS, MARKERS)}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def is_ceiling(s: pd.Series) -> pd.Series:
    return np.isclose(s.astype(float), CEILING, rtol=0, atol=1e-9)


def _rowwise_spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman r per row of (B, n) arrays (NaN for constant rows)."""
    rx = rankdata(x, axis=1)
    ry = rankdata(y, axis=1)
    rx -= rx.mean(axis=1, keepdims=True)
    ry -= ry.mean(axis=1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(axis=1) * (ry ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rx * ry).sum(axis=1) / den


def correlations(df: pd.DataFrame, subset: str) -> pd.DataFrame:
    n = len(df)
    idx = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    out = []
    for xk in X_VARS:
        for yk in Y_VARS:
            x, y = df[xk].to_numpy(float), df[yk].to_numpy(float)
            r, p = spearmanr(x, y)
            boot = _rowwise_spearman(x[idx], y[idx])
            ok = np.isfinite(boot)
            lo, hi = np.percentile(boot[ok], [2.5, 97.5])
            out.append({"subset": subset, "X": xk, "Y": yk, "n": n,
                        "spearman_r": float(r), "p_value": float(p),
                        "ci95_low": float(lo), "ci95_high": float(hi),
                        "n_boot": N_BOOT, "n_boot_undefined": int((~ok).sum())})
    return pd.DataFrame(out)


def dataset_summary(df: pd.DataFrame) -> pd.DataFrame:
    def summ(g, name):
        return {"dataset": name, "n_categories": len(g),
                "n_P_AUROC_gt_I_AUROC": int((g.P_AUROC > g.I_AUROC).sum()),
                "mean_dPI": float(g.dPI.mean()),
                "n_I_AUROC_100": int(is_ceiling(g.I_AUROC).sum())}
    rows = [summ(df[df.dataset == d], d) for d in DATASET_ORDER if (df.dataset == d).any()]
    rows.append(summ(df, "ALL"))
    return pd.DataFrame(rows)


def _style_ax(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)


def _scatter_by_dataset(ax, df, xk, yk):
    for d in DATASET_ORDER:
        g = df[df.dataset == d]
        if g.empty:
            continue
        c, m = STYLE[d]
        ax.scatter(g[xk], g[yk], s=36, c=c, marker=m, label=f"{d} ({len(g)})",
                   edgecolors="white", linewidths=1.0, zorder=3)


def _legend(fig_or_ax, **kw):
    leg = fig_or_ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, **kw)
    return leg


def corr_title(row) -> str:
    return (f"Spearman r = {row.spearman_r:.2f}  "
            f"[95% CI {row.ci95_low:.2f}, {row.ci95_high:.2f}]  (n={row.n})")


def scatter_figures(df: pd.DataFrame, corr: pd.DataFrame, fig_dir: Path, tag: str):
    """One scatter per X-Y pair, plus a grid of all pairs."""
    cidx = corr.set_index(["X", "Y"])
    grid_fig, axes = plt.subplots(len(X_VARS), len(Y_VARS), figsize=(18, 8.5),
                                  constrained_layout=True)
    for i, (xk, xl) in enumerate(X_VARS.items()):
        for j, (yk, yl) in enumerate(Y_VARS.items()):
            row = cidx.loc[(xk, yk)]
            fig, ax = plt.subplots(figsize=(6, 4.6), constrained_layout=True)
            for a in (ax, axes[i, j]):
                _scatter_by_dataset(a, df, xk, yk)
                _style_ax(a)
                a.set_xlabel(xl, color=TEXT, fontsize=9)
                a.set_ylabel(yl, color=TEXT, fontsize=9)
                if xk == "defect_area_median":
                    a.set_xscale("log")
                    a.set_xlabel(f"{xl} (log axis)", color=TEXT, fontsize=9)
                if yk == "dPI":
                    a.axhline(0, color=TEXT2, linewidth=0.8, linestyle="--", zorder=1)
            ax.set_title(f"{yl} vs {xl}\n{corr_title(row)}", fontsize=9, color=TEXT)
            _legend(ax, loc="best")
            fig.savefig(fig_dir / f"{tag}scatter_{xk}__{yk}.png", dpi=200)
            plt.close(fig)
            axes[i, j].set_title(corr_title(row), fontsize=8, color=TEXT)
    h, l = axes[0, 0].get_legend_handles_labels()
    grid_fig.legend(h, l, loc="outside upper center", ncol=len(h), frameon=False,
                    fontsize=9, labelcolor=TEXT)
    grid_fig.savefig(fig_dir / f"{tag}scatter_grid.png", dpi=200)
    plt.close(grid_fig)


def diagonal_figure(df: pd.DataFrame, yk: str, fig_dir: Path):
    fig, ax = plt.subplots(figsize=(5.6, 5.2), constrained_layout=True)
    _scatter_by_dataset(ax, df, "I_AUROC", yk)
    lo = min(df.I_AUROC.min(), df[yk].min()) - 2
    lo = max(0.0, lo)
    ax.plot([lo, 100], [lo, 100], color=TEXT2, linewidth=1, linestyle="--", zorder=1,
            label="y = x")
    ax.set_xlim(lo, 101)
    ax.set_ylim(lo, 101)
    ax.set_aspect("equal")
    _style_ax(ax)
    ax.set_xlabel("I_AUROC", color=TEXT, fontsize=9)
    ax.set_ylabel(yk, color=TEXT, fontsize=9)
    ax.set_title(f"I_AUROC vs {yk} (n={len(df)})", fontsize=10, color=TEXT)
    _legend(ax, loc="lower right" if yk == "P_AUROC" else "upper left")
    fig.savefig(fig_dir / f"I_AUROC_vs_{yk}.png", dpi=200)
    plt.close(fig)


def main():
    from paths import OUT_DIR
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT_DIR / "cross_dataset" / "dPI_stats")
    args = ap.parse_args()

    df = pd.read_csv(args.out / "category_stats.csv", dtype={"category": str})
    df["log10_pixel_ratio"] = np.log10(df.pixel_ratio)
    fig_dir = args.out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    corr_all = correlations(df, "all")
    df_nc = df[~is_ceiling(df.I_AUROC)].reset_index(drop=True)
    corr_nc = correlations(df_nc, "no_ceiling")
    corr_all.to_csv(args.out / "correlations.csv", index=False)
    corr_nc.to_csv(args.out / "correlations_no_ceiling.csv", index=False)
    summary = dataset_summary(df)
    summary.to_csv(args.out / "dataset_summary.csv", index=False)

    scatter_figures(df, corr_all, fig_dir, "")
    scatter_figures(df_nc, corr_nc, fig_dir, "no_ceiling_")
    diagonal_figure(df, "P_AUROC", fig_dir)
    diagonal_figure(df, "P_F1", fig_dir)

    pd.set_option("display.width", 200)
    print(f"ceiling categories removed ({len(df) - len(df_nc)}): "
          + ", ".join(df[is_ceiling(df.I_AUROC)].category))
    for c in (corr_all, corr_nc):
        print(c.drop(columns=["n_boot"]).round(4).to_string(index=False), "\n")
    print(summary.round(3).to_string(index=False))
    print(f"\nfigures -> {fig_dir}")


if __name__ == "__main__":
    main()

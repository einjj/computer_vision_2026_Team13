"""Additional analyses on category_stats.csv -> <out>/supplementary/.

Each analysis runs on all 58 categories and on the no_ceiling subset
(I_AUROC == 100 removed).

  correlations_extra.csv    Spearman of X with gap_F1, gap_PRO, AUPRO
  x_correlation.csv         Spearman between the two X variables
  partial_correlations.csv  partial Spearman, holding the other X fixed
  leave_dataset_out.csv     Spearman with one dataset (or MPDD+VisA) removed
  within_dataset.csv        correlation of within-dataset ranks
                            (bootstrap stratified by dataset)
  onpixel_table1_check.csv  MVTec pixel_ratio vs Table 1 of Rafiei et al.
  onpixel_mask_facts.csv    mask details for transistor and wood

Bootstrap: 10000 resamples of categories, seed 0, 95% percentile CI.

Usage (from the repo root):  python analysis/supplementary.py [--out DIR]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, t as t_dist

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from analyze import (DATASET_ORDER, N_BOOT, SEED, _rowwise_spearman,  # noqa: E402
                     is_ceiling)

X_VARS = ["log10_pixel_ratio", "defect_area_median"]
PIXEL_SIZE = 518

# Rafiei et al., "On pixel-level performance assessment in anomaly detection",
# Table 1: MVTec AD normal:defect pixel ratio
ONPIXEL_TABLE1 = {
    "bottle": 16.30, "cable": 33.84, "capsule": 107.70, "carpet": 61.50,
    "grid": 143.93, "hazelnut": 45.95, "leather": 152.85, "metal_nut": 7.53,
    "pill": 28.76, "screw": 399.00, "tile": 13.20, "toothbrush": 64.36,
    "transistor": 31.79, "wood": 15.47, "zipper": 47.31,
}
ORIG_RES_CATS = ["transistor", "wood"]


def boot_idx(n: int) -> np.ndarray:
    return np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))


def ci(boot: np.ndarray):
    ok = np.isfinite(boot)
    lo, hi = np.percentile(boot[ok], [2.5, 97.5]) if ok.any() else (np.nan, np.nan)
    return float(lo), float(hi), int((~ok).sum())


def rowwise_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    den = np.sqrt((a ** 2).sum(axis=-1) * (b ** 2).sum(axis=-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(axis=-1) / den


def residualize(r: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Residual of r after linear regression on z (last axis)."""
    zc = z - z.mean(axis=-1, keepdims=True)
    rc = r - r.mean(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = (rc * zc).sum(axis=-1, keepdims=True) / (zc ** 2).sum(axis=-1, keepdims=True)
    return rc - beta * zc


def partial_spearman(x, y, z) -> np.ndarray:
    """Partial Spearman: Pearson of x and y ranks after removing the z rank."""
    rx, ry, rz = (rankdata(v, axis=-1) for v in (x, y, z))
    return rowwise_pearson(residualize(rx, rz), residualize(ry, rz))


def spearman_row(df, xk, yk, **extra) -> dict:
    x, y = df[xk].to_numpy(float), df[yk].to_numpy(float)
    r, p = spearmanr(x, y)
    idx = boot_idx(len(df))
    lo, hi, und = ci(_rowwise_spearman(x[idx], y[idx]))
    return {**extra, "X": xk, "Y": yk, "n": len(df), "spearman_r": float(r),
            "p_value": float(p), "ci95_low": lo, "ci95_high": hi,
            "n_boot": N_BOOT, "n_boot_undefined": und}


def a1_correlations_extra(subsets):
    return pd.DataFrame([spearman_row(df, xk, yk, subset=s)
                         for s, df in subsets.items()
                         for xk in X_VARS for yk in ["gap_F1", "gap_PRO", "AUPRO"]])


def a2_x_correlation(subsets):
    return pd.DataFrame([spearman_row(df, X_VARS[0], X_VARS[1], subset=s)
                         for s, df in subsets.items()])


def a3_partial(subsets):
    rows = []
    for s, df in subsets.items():
        n = len(df)
        idx = boot_idx(n)
        for yk in ["dPI", "I_AUROC", "P_AUROC", "P_F1", "gap_F1"]:
            for xk, zk in [("defect_area_median", "log10_pixel_ratio"),
                           ("log10_pixel_ratio", "defect_area_median")]:
                x, y, z = (df[k].to_numpy(float) for k in (xk, yk, zk))
                r = float(partial_spearman(x, y, z))
                tval = r * np.sqrt((n - 3) / (1 - r ** 2))
                p = float(2 * t_dist.sf(abs(tval), n - 3))
                lo, hi, und = ci(partial_spearman(x[idx], y[idx], z[idx]))
                rows.append({"subset": s, "x": xk, "y": yk, "control": zk, "n": n,
                             "partial_r": r, "p_value": p, "ci95_low": lo,
                             "ci95_high": hi, "_n_boot_undefined": und})
    return pd.DataFrame(rows)


def a4_leave_dataset_out(subsets):
    drops = [[d] for d in DATASET_ORDER] + [["MPDD", "VisA"]]
    rows = []
    for s, df in subsets.items():
        for drop in drops:
            sub = df[~df.dataset.isin(drop)].reset_index(drop=True)
            for xk in ["defect_area_median", "log10_pixel_ratio"]:
                for yk in ["dPI", "gap_F1"]:
                    rows.append(spearman_row(sub, xk, yk, subset=s,
                                             excluded="+".join(drop)))
    return pd.DataFrame(rows)


def _within_centered(values: np.ndarray, groups) -> np.ndarray:
    """Percentile rank within each dataset, centred per dataset."""
    s = pd.Series(values)
    pr = s.groupby(groups).rank(pct=True)
    return (pr - pr.groupby(groups).transform("mean")).to_numpy()


def a5_within_dataset(subsets):
    rows = []
    for s, df in subsets.items():
        groups = df.dataset.to_numpy()
        present = [d for d in DATASET_ORDER if (groups == d).any()]
        # Resample categories within each dataset.
        rng = np.random.default_rng(SEED)
        strata = {d: np.flatnonzero(groups == d) for d in present}
        boot_parts = {d: strata[d][rng.integers(0, len(strata[d]),
                                                size=(N_BOOT, len(strata[d])))]
                      for d in present}

        def boot_centered(v):
            parts = []
            for d in present:
                vv = v[boot_parts[d]]
                pr = rankdata(vv, axis=1) / vv.shape[1]
                parts.append(pr - pr.mean(axis=1, keepdims=True))
            return np.concatenate(parts, axis=1)

        for xk in X_VARS:
            for yk in ["dPI", "I_AUROC", "P_AUROC", "P_F1", "gap_F1"]:
                x, y = df[xk].to_numpy(float), df[yk].to_numpy(float)
                r = float(rowwise_pearson(_within_centered(x, groups),
                                          _within_centered(y, groups)))
                lo, hi, und = ci(rowwise_pearson(boot_centered(x), boot_centered(y)))
                rows.append({"subset": s, "X": xk, "Y": yk, "n": len(df),
                             "n_datasets": len(present), "within_r": r,
                             "ci95_low": lo, "ci95_high": hi, "n_boot": N_BOOT,
                             "n_boot_undefined": und})
    return pd.DataFrame(rows)


def a6_onpixel(df_all, mvtec_root: Path):
    from src.data_mvtec import MVTecAD

    mv = df_all[df_all.dataset == "MVTec"].set_index("category")
    rows, facts = [], []
    for cat, ref in ONPIXEL_TABLE1.items():
        ours = float(mv.loc[cat, "pixel_ratio"])
        row = {"category": cat, "onpixel_ratio": ref, "ratio_518": ours,
               "rel_diff_518_pct": (ours - ref) / ref * 100,
               "ratio_orig": np.nan, "rel_diff_orig_pct": np.nan}
        if cat in ORIG_RES_CATS:
            ds = MVTecAD(str(mvtec_root), cat, train=False, transform=lambda x: x)
            normal_px = defect_px = 0
            per_type = {}
            for i, smp in enumerate(ds.samples):
                m = ds.load_mask(i, size=None)  # original resolution
                d = int(m.sum())
                normal_px += m.size - d
                defect_px += d
                ft = per_type.setdefault(smp["defect_type"], {
                    "n_images": 0, "defect_px_orig": 0, "defect_px_518": 0,
                    "n_empty_mask_orig": 0, "shapes": set(), "mask_values": set(),
                    "mask_shape_ne_image": 0})
                ft["n_images"] += 1
                ft["defect_px_orig"] += d
                ft["shapes"].add(m.shape)
                if smp["mask_path"]:
                    from PIL import Image
                    raw = Image.open(smp["mask_path"])
                    img_size = Image.open(smp["path"]).size
                    ft["mask_values"].update(np.unique(np.array(raw.convert("L"))).tolist())
                    ft["mask_shape_ne_image"] += int(raw.size != img_size)
                    ft["defect_px_518"] += int(ds.load_mask(i, size=PIXEL_SIZE).sum())
                    ft["n_empty_mask_orig"] += int(d == 0)
            ratio = normal_px / defect_px
            row.update(ratio_orig=ratio, rel_diff_orig_pct=(ratio - ref) / ref * 100)
            for t_, ft in per_type.items():
                facts.append({"category": cat, "defect_type": t_, "n_images": ft["n_images"],
                              "defect_px_orig": ft["defect_px_orig"],
                              "defect_px_518": ft["defect_px_518"],
                              "n_empty_mask_orig": ft["n_empty_mask_orig"],
                              "mask_shape_ne_image": ft["mask_shape_ne_image"],
                              "array_shapes": ";".join(f"{h}x{w}" for h, w in sorted(ft["shapes"])),
                              "mask_values": ";".join(map(str, sorted(ft["mask_values"])))})
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(facts)


def main():
    from paths import DATA_DIR, OUT_DIR
    sys.path.insert(0, str(REPO / "radiology"))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT_DIR / "cross_dataset" / "dPI_stats")
    args = ap.parse_args()
    sup = args.out / "supplementary"
    sup.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.out / "category_stats.csv", dtype={"category": str})
    df["log10_pixel_ratio"] = np.log10(df.pixel_ratio)
    df["gap_F1"] = df.P_AUROC - df.P_F1
    df["gap_PRO"] = df.P_AUROC - df.AUPRO
    subsets = {"all": df,
               "no_ceiling": df[~is_ceiling(df.I_AUROC)].reset_index(drop=True)}
    print({k: len(v) for k, v in subsets.items()})

    pd.set_option("display.width", 220)
    a1_correlations_extra(subsets).to_csv(sup / "correlations_extra.csv", index=False)
    a2_x_correlation(subsets).to_csv(sup / "x_correlation.csv", index=False)
    pc = a3_partial(subsets)
    print("partial: undefined bootstrap resamples =", int(pc._n_boot_undefined.sum()))
    pc.drop(columns="_n_boot_undefined").to_csv(sup / "partial_correlations.csv", index=False)
    a4_leave_dataset_out(subsets).to_csv(sup / "leave_dataset_out.csv", index=False)
    a5_within_dataset(subsets).to_csv(sup / "within_dataset.csv", index=False)
    onp, facts = a6_onpixel(df, DATA_DIR / "mvtec_anomaly_detection")
    onp.to_csv(sup / "onpixel_table1_check.csv", index=False)
    facts.to_csv(sup / "onpixel_mask_facts.csv", index=False)

    for f in sorted(sup.glob("*.csv")):
        print(f"\n== {f.name}")
        print(pd.read_csv(f).round(4).to_string(index=False))


if __name__ == "__main__":
    main()

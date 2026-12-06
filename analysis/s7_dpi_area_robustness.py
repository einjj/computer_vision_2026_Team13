"""Does the defect-area / dPI association survive changes to the GT extent? (S7-a x dPI)

The report's main association is Spearman(defect area ratio, dPI) over the 58 categories,
dPI = pixel AUROC - image AUROC. Both pixel AUROC and the defect area come from the GT
masks, so a natural objection is that dPI depends on how wide the annotators drew them.
S7-a re-scored pixel AUROC with every GT dilated / eroded (model output untouched). This
script recomputes dPI under each S7-a condition and repeats the dPI_stats analysis:

  rho_area          Spearman(defect_area_median, dPI)               (Table 1, column 1)
  partial_area      partial Spearman of area, controlling log10(pixel_ratio)
  partial_ratio     partial Spearman of log10(pixel_ratio), controlling area
                    (partial = Pearson of the rank residuals; reproduces dPI_stats'
                    -0.433 / 0.049 at baseline, checked at run time)
  rank_vs_base      Spearman(dPI under the condition, dPI at baseline of the same subset)

dPI under a condition = pixel_auc_pct - image_auc_pct of the SAME S7 row, so every
condition uses its own subset's image AUROC (erosion_common drops defect images whose GT
vanishes at the largest radius; its baseline row is the matched baseline). The two
dataset properties are kept at their ORIGINAL-GT values from dPI_stats (they describe the
dataset; only the evaluation GT is perturbed). CIs: 10,000 bootstrap resamples of
categories (same resamples for every condition), percentile 95%.

Inputs (read only):
  OUT_DIR/cross_dataset/dPI_stats/category_stats.csv              (teammate's table)
  OUT_DIR/s7_gt_sensitivity/{s7a_v01,s7a_patch_v01}/s7a_by_category.csv
Output: OUT_DIR/cross_dataset/dPI_s7_robustness_v01/ (new folder; refuses to overwrite)
  summary.csv, per_category.csv, README_run.json

Usage (repo root, EWHACV_DRIVE set): python analysis/s7_dpi_area_robustness.py
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import OUT_DIR  # noqa: E402

S7_RUNS = ["s7a_v01", "s7a_patch_v01"]
SKIP_SUBSETS = {"erosion_all"}  # sensitivity-only subset in S7-a (vanished GT -> all-negative defect images)


def partial_spearman(x, y, z):
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    Z = np.column_stack([np.ones_like(rz), rz])
    res = [r - Z @ np.linalg.lstsq(Z, r, rcond=None)[0] for r in (rx, ry)]
    return float(np.corrcoef(*res)[0, 1])


def stats(d):
    a, r, y = d.defect_area_median.to_numpy(), d.log_ratio.to_numpy(), d.dPI.to_numpy()
    return dict(rho_area=spearmanr(a, y)[0], partial_area=partial_spearman(a, y, r),
                partial_ratio=partial_spearman(r, y, a))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-name", default="dPI_s7_robustness_v01")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = OUT_DIR / "cross_dataset" / args.out_name
    if out.exists():
        sys.exit(f"{out} exists; pick a new --out-name")

    cs_path = OUT_DIR / "cross_dataset/dPI_stats/category_stats.csv"
    # round_trip: VisA cashew and MPDD bracket_black have defect_area_median values that differ
    # only in the 17th significant digit; the default C parser can read them as equal (a tie)
    # depending on the pandas version, which moves rho_area by about 0.001.
    cs = pd.read_csv(cs_path, float_precision="round_trip")
    cs["log_ratio"] = np.log10(cs.pixel_ratio)
    props = cs[["dataset", "category", "defect_area_median", "log_ratio"]]

    # sanity: the teammate's numbers at the original GT (dPI_stats: -0.5289 / -0.4335 / 0.0494).
    s0 = stats(cs.assign(dPI=cs.P_AUROC - cs.I_AUROC))
    assert abs(s0["rho_area"] + 0.5289) < 1e-3 and abs(s0["partial_area"] + 0.4335) < 1e-3 \
        and abs(s0["partial_ratio"] - 0.0494) < 1e-3, s0

    rows, per = [], []
    inputs = {}
    for run in S7_RUNS:
        p = OUT_DIR / "s7_gt_sensitivity" / run / "s7a_by_category.csv"
        inputs[str(p.relative_to(OUT_DIR))] = sha(p)
        s7 = pd.read_csv(p)
        s7 = s7[~s7.subset_id.isin(SKIP_SUBSETS)]
        base = s7[s7.operation == "none"].drop_duplicates(["dataset", "category", "subset_id"])
        base = base.assign(dPI_base=base.pixel_auc_pct - base.image_auc_pct)[
            ["dataset", "category", "subset_id", "dPI_base"]]
        conds = [("none", 0.0, s) for s in sorted(base.subset_id.unique())] + \
            sorted({(o, r, s) for o, r, s in s7[s7.operation != "none"][["operation", "radius_px", "subset_id"]]
                    .itertuples(index=False)})
        for op, rad, sub in conds:
            g = s7[(s7.operation == op) & (s7.radius_px == rad) & (s7.subset_id == sub)]
            g = g.drop_duplicates(["dataset", "category"])
            d = (g.assign(dPI=g.pixel_auc_pct - g.image_auc_pct)
                 [["dataset", "category", "subset_id", "pixel_auc_pct", "image_auc_pct", "dPI"]]
                 .merge(props, on=["dataset", "category"]).merge(base, on=["dataset", "category", "subset_id"])
                 .dropna(subset=["dPI"]).reset_index(drop=True))
            st = stats(d)
            rng = np.random.default_rng(args.seed)
            boot = []
            for _ in range(args.n_boot):
                b = d.iloc[rng.integers(0, len(d), len(d))]
                if b.dPI.nunique() > 1:
                    boot.append(stats(b))
            boot = pd.DataFrame(boot)
            row = dict(s7_run=run, operation=op, radius_px=rad, subset_id=sub, n_categories=len(d),
                       mean_dPI=d.dPI.mean(), mean_dPI_change=(d.dPI - d.dPI_base).mean(),
                       rank_vs_base=spearmanr(d.dPI, d.dPI_base)[0], n_boot=len(boot))
            for k, v in st.items():
                row[k] = v
                row[f"{k}_ci_lo"], row[f"{k}_ci_hi"] = np.percentile(boot[k], [2.5, 97.5])
            rows.append(row)
            per.append(d.assign(s7_run=run, operation=op, radius_px=rad))
            print(f"{run:14s} {op:9s} r={rad:5.1f} {sub:22s} n={len(d):2d}  rho_area {st['rho_area']:+.2f} "
                  f"[{row['rho_area_ci_lo']:+.2f},{row['rho_area_ci_hi']:+.2f}]  partial area "
                  f"{st['partial_area']:+.2f} ratio {st['partial_ratio']:+.2f}  rank_vs_base {row['rank_vs_base']:.3f}")

    out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    pd.concat(per).to_csv(out / "per_category.csv", index=False)
    json.dump(dict(script="analysis/s7_dpi_area_robustness.py", args=vars(args),
                   inputs={str(cs_path.relative_to(OUT_DIR)): sha(cs_path), **inputs},
                   baseline_check=s0, skipped_subsets=sorted(SKIP_SUBSETS),
                   note="dataset properties at original GT; dPI per condition uses the same S7 row's "
                        "image AUROC (subset-matched)"),
              open(out / "README_run.json", "w"), indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()

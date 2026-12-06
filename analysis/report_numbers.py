"""Recompute the manipulation numbers quoted in the report from the saved per-category outputs.

No inference and no new metrics: this only aggregates the CSVs that the experiment scripts
already wrote, so every number in Sec. 4.2-4.3 and Table 2 can be traced to a file.

  Experiment A (Sec. 4.2)   OUT_DIR/cross_dataset/manipulation_A_normal_count/summary.csv
                            (analysis/manip_a_normal_count.py), scope "ALL", k = 4
  Mosaic (Sec. 4.3, Tab. 2) OUT_DIR/MPDD/E1/mosaic_2x2/eval_by_category.csv
                            OUT_DIR/MVTec/E1/mosaic_2x2_objects/eval_by_category.csv
                            (analysis/manip_c_mosaic.py); 6 + 10 = 16 object categories
  Resolution (Sec. 4.3)     OUT_DIR/MPDD/E4_resolution/896/e4_vs_E0_6cat/image_auroc_paired.csv
                            OUT_DIR/MPDD/E4_resolution/896_from448/e4_vs_E0_6cat/...  (grid effect)
                            OUT_DIR/MPDD/E4_resolution/896_from448/e4_vs_896_6cat/...  (detail effect)
                            (analysis/e4_resolution.py); total = 896 - 448, grid = control - 448,
                            detail = 896 - control; image score g (global_margin)
  Spread of dPI (Sec. 4.2)  OUT_DIR/cross_dataset/dPI_stats/category_stats.csv (teammate's table)

Output: OUT_DIR/cross_dataset/<--out-name>/report_numbers.csv (new folder; refuses to overwrite)
Usage (repo root, EWHACV_DRIVE set): python analysis/report_numbers.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import OUT_DIR  # noqa: E402

MOSAIC = {"MPDD": "MPDD/E1/mosaic_2x2", "MVTec AD objects": "MVTec/E1/mosaic_2x2_objects"}
E4 = OUT_DIR / "MPDD/E4_resolution"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-name", default="report_numbers_v01")
    args = ap.parse_args()
    out = OUT_DIR / "cross_dataset" / args.out_name
    if out.exists():
        sys.exit(f"{out} exists; pick a new --out-name")
    rows = []

    def put(section, name, value, note=""):
        rows.append(dict(section=section, quantity=name, value=value, note=note))
        print(f"{section:12s} {name:48s} {value:10.4g}  {note}")

    # ---- experiment A: four times as many normal images
    a = pd.read_csv(OUT_DIR / "cross_dataset/manipulation_A_normal_count/summary.csv")
    a = a[(a.scope == "ALL") & (a.k == 4)].iloc[0]
    put("A", "categories", a.n_categories)
    put("A", "d image F1 (pp)", a.d_img_f1)
    put("A", "d pixel AP (pp)", a.d_px_ap)
    put("A", "d dPI (pp)", a.d_dPI, "= d pixel AUROC; image AUROC is invariant to the normal-image count")
    put("A", "d image AUROC (pp)", a.d_img_auroc)
    cs = pd.read_csv(OUT_DIR / "cross_dataset/dPI_stats/category_stats.csv")
    put("A", "SD of dPI across the 58 categories (pp)", cs.dPI.std(ddof=0), "population SD (ddof=0)")
    put("A", "SD of dPI across the 58 categories (pp)", cs.dPI.std(ddof=1), "sample SD (ddof=1)")

    # ---- mosaic
    m = pd.concat([pd.read_csv(OUT_DIR / p / "eval_by_category.csv", dtype={"category": str}).assign(group=g)
                   for g, p in MOSAIC.items()], ignore_index=True)
    m["d_dPI"] = (m.px_auroc_mosaic - m.img_g_mosaic) - (m.px_auroc_single - m.img_g_single)
    m["d_px"] = m.px_auroc_mosaic - m.px_auroc_single
    put("mosaic", "categories", len(m))
    put("mosaic", "mean d image AUROC, g (pp)", m.img_g_delta.mean())
    put("mosaic", "categories where g AUROC went down", (m.img_g_delta < 0).sum())
    put("mosaic", "Wilcoxon p, g (one-sided, decrease)", wilcoxon(m.img_g_delta, alternative="less").pvalue,
        "value quoted in the report")
    put("mosaic", "Wilcoxon p, g (two-sided)", wilcoxon(m.img_g_delta).pvalue)
    put("mosaic", "mean d dPI (pp)", m.d_dPI.mean())
    put("mosaic", "Wilcoxon p, dPI (one-sided, increase)", wilcoxon(m.d_dPI, alternative="greater").pvalue,
        "value quoted in the report")
    put("mosaic", "Wilcoxon p, dPI (two-sided)", wilcoxon(m.d_dPI).pvalue)
    for g, d in m.groupby("group", sort=False):
        put("mosaic", f"{g}: mean d image AUROC, map max (pp)", d.img_map_max_delta.mean(),
            f"down in {(d.img_map_max_delta < 0).sum()}/{len(d)}")
        put("mosaic", f"{g}: mean d image AUROC, map top-1% (pp)", d.img_map_top1_delta.mean(),
            f"down in {(d.img_map_top1_delta < 0).sum()}/{len(d)}")
        put("mosaic", f"{g}: mean d pixel AUROC (pp)", d.d_px.mean())

    # ---- resolution (6 MPDD categories, g)
    def paired(path, sub):
        d = pd.read_csv(path)
        return d[(d.score == "g") & (d.subset == sub)].set_index("category").delta * 100
    for sub in ("all", "Q1"):
        tot = paired(E4 / "896/e4_vs_E0_6cat/image_auroc_paired.csv", sub)
        grid = paired(E4 / "896_from448/e4_vs_E0_6cat/image_auroc_paired.csv", sub)
        detail = -paired(E4 / "896_from448/e4_vs_896_6cat/image_auroc_paired.csv", sub)  # 896 - control
        note = f"{len(tot)} categories" + (", smallest-defect quartile (E1 bins)" if sub == "Q1" else "")
        put("resolution", f"{sub}: total 896 - 448 (pp)", tot.mean(), note)
        put("resolution", f"{sub}: grid control - 448 (pp)", grid.mean(), note)
        put("resolution", f"{sub}: detail 896 - control (pp)", detail.mean(), note)

    out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(out / "report_numbers.csv", index=False)
    print("wrote", out / "report_numbers.csv")


if __name__ == "__main__":
    main()

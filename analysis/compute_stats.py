"""Per-category defect statistics and RADIOlogy metrics -> category_stats.csv.

58 categories: MVTec 15, VisA 12, BTAD 3, MPDD 6, DAGM 10, DTD-Synthetic 12.

GT masks are read at the evaluation resolution (518x518) with the original
loader, ``MVTecAD.load_mask(i, size=518)``, the same way ``zs_combine.score()``
prepares them for the pixel metrics. Normal test images count as all-zero masks.
defect_area_median / defect_area_mean use defective images with a non-empty mask.

Metrics come from ``<OUT_DIR>/<DS>/E0_reproduce/paper_comparison.csv``
(E0 reproduction results).

Usage (from the repo root):  python analysis/compute_stats.py [--out DIR]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "radiology"))

from paths import DATA_DIR, OUT_DIR  # noqa: E402
from src.data_mvtec import MVTecAD  # noqa: E402

PIXEL_SIZE = 518  # --pixel-size used in E0
DEFAULT_OUT = OUT_DIR / "cross_dataset" / "dPI_stats"

# name -> (folder under DATA_DIR, folder under OUT_DIR, categories)
DATASETS = {
    "MVTec": ("mvtec_anomaly_detection", "MVTec",
              ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
               "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor",
               "wood", "zipper"]),
    "VisA": ("VisA", "VisA",
             ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1",
              "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]),
    "BTAD": ("BTAD", "BTAD", ["01", "02", "03"]),
    "MPDD": ("MPDD", "MPDD",
             ["bracket_black", "bracket_brown", "bracket_white", "connector",
              "metal_plate", "tubes"]),
    "DAGM": ("DAGM", "DAGM", [f"Class{i}" for i in range(1, 11)]),
    "DTD-Synthetic": ("DTD-Synthetic", "DTD-Synthetic",
                      ["Blotchy_099", "Fibrous_183", "Marbled_078", "Matted_069",
                       "Mesh_114", "Perforated_037", "Stratified_154", "Woven_001",
                       "Woven_068", "Woven_104", "Woven_125", "Woven_127"]),
}

METRICS = {  # paper_comparison.csv column -> output column
    "img_auroc": "I_AUROC", "img_f1": "I_F1", "img_ap": "I_AP",
    "px_auroc": "P_AUROC", "px_f1": "P_F1", "aupro": "AUPRO",
}

# RADIOlogy Table S12 (%): I_AUROC, I_F1, I_AP, P_AUROC, P_F1, AUPRO
S12 = {
    "bottle": (94.3, 93.6, 98.3, 93.2, 62.9, 86.9),
    "cable": (92.7, 89.5, 95.8, 88.2, 27.3, 73.2),
    "capsule": (92.4, 93.4, 98.5, 96.6, 35.7, 89.4),
    "carpet": (100.0, 100.0, 100.0, 98.9, 57.9, 93.4),
    "grid": (100.0, 100.0, 100.0, 96.8, 26.9, 86.0),
    "hazelnut": (94.4, 92.1, 97.4, 96.3, 45.0, 84.3),
    "leather": (99.9, 99.5, 100.0, 97.8, 25.2, 93.9),
    "metal_nut": (94.7, 94.7, 98.8, 75.9, 35.4, 69.3),
    "pill": (92.3, 96.1, 98.5, 91.1, 38.0, 83.3),
    "screw": (98.5, 97.1, 99.5, 96.0, 13.2, 84.1),
    "tile": (100.0, 100.0, 100.0, 93.7, 58.6, 86.9),
    "toothbrush": (95.6, 94.9, 98.5, 94.9, 39.5, 84.9),
    "transistor": (85.8, 77.7, 84.3, 71.3, 17.6, 47.2),
    "wood": (100.0, 100.0, 100.0, 96.4, 58.6, 93.5),
    "zipper": (99.5, 98.7, 99.9, 95.2, 42.9, 87.1),
    "candle": (97.5, 92.6, 97.8, 96.2, 22.0, 92.1),
    "capsules": (88.2, 84.4, 93.7, 96.0, 28.6, 76.3),
    "cashew": (95.7, 93.4, 98.2, 91.5, 16.7, 84.6),
    "chewinggum": (98.6, 96.0, 99.4, 97.4, 41.7, 79.6),
    "fryum": (86.6, 85.4, 94.0, 94.2, 29.3, 87.8),
    "macaroni1": (87.9, 80.9, 88.7, 97.9, 18.3, 89.7),
    "macaroni2": (70.8, 69.0, 74.6, 96.6, 5.3, 86.9),
    "pcb1": (65.1, 69.0, 69.0, 87.4, 5.1, 84.3),
    "pcb2": (75.7, 75.2, 74.5, 90.7, 11.4, 69.5),
    "pcb3": (68.4, 67.6, 71.2, 86.7, 6.0, 70.4),
    "pcb4": (92.9, 87.3, 93.0, 95.3, 37.3, 85.0),
    "pipe_fryum": (97.7, 96.6, 98.9, 94.7, 23.8, 90.9),
    "01": (98.9, 97.9, 99.6, 94.8, 56.6, 66.1),
    "02": (87.8, 94.3, 98.1, 95.0, 55.9, 69.4),
    "03": (96.3, 77.9, 83.5, 99.0, 46.3, 98.1),
    "bracket_black": (78.8, 81.1, 81.8, 96.5, 8.8, 90.1),
    "bracket_brown": (57.5, 79.7, 71.5, 88.8, 6.4, 80.3),
    "bracket_white": (55.9, 72.3, 56.0, 97.2, 1.2, 92.1),
    "connector": (78.1, 68.6, 67.7, 90.3, 10.0, 71.0),
    "metal_plate": (93.6, 93.4, 97.5, 97.5, 77.4, 92.9),
    "tubes": (97.8, 97.1, 99.2, 96.1, 44.7, 86.6),
    "Class1": (97.1, 81.6, 88.8, 86.4, 29.8, 72.0),
    "Class2": (100.0, 100.0, 100.0, 97.9, 37.9, 96.4),
    "Class3": (100.0, 100.0, 100.0, 96.7, 52.3, 94.7),
    "Class4": (99.4, 89.1, 96.0, 92.1, 6.8, 76.5),
    "Class5": (100.0, 100.0, 100.0, 98.1, 73.5, 95.6),
    "Class6": (100.0, 100.0, 100.0, 98.6, 77.3, 97.2),
    "Class7": (99.7, 94.5, 98.4, 87.5, 17.1, 63.9),
    "Class8": (99.9, 97.0, 99.6, 96.5, 52.6, 92.1),
    "Class9": (99.8, 96.4, 97.4, 99.6, 45.6, 98.8),
    "Class10": (100.0, 99.0, 99.8, 99.3, 44.4, 98.5),
    "Blotchy_099": (98.7, 97.5, 99.7, 96.0, 45.0, 84.7),
    "Fibrous_183": (99.6, 99.4, 99.9, 98.8, 53.6, 95.8),
    "Marbled_078": (97.4, 96.9, 99.4, 92.8, 26.4, 81.2),
    "Matted_069": (99.9, 99.4, 100.0, 99.2, 56.1, 83.8),
    "Mesh_114": (93.6, 90.5, 97.5, 95.9, 42.6, 84.9),
    "Perforated_037": (100.0, 100.0, 100.0, 97.4, 38.3, 94.7),
    "Stratified_154": (99.4, 98.7, 99.9, 99.6, 66.0, 97.6),
    "Woven_001": (99.6, 98.6, 99.9, 92.1, 34.9, 81.0),
    "Woven_068": (98.8, 96.9, 99.4, 98.3, 47.4, 94.3),
    "Woven_104": (98.9, 97.5, 99.8, 95.9, 46.5, 92.0),
    "Woven_125": (98.5, 97.5, 99.7, 96.2, 38.7, 90.0),
    "Woven_127": (99.1, 98.1, 99.3, 94.3, 46.0, 92.0),
}
S12_TOL = 0.1


def mask_stats(data_root: Path, category: str, size: int = PIXEL_SIZE) -> dict:
    """Count normal/defect pixels over the test set at ``size x size``."""
    # Only masks are read, so pass a dummy transform.
    ds = MVTecAD(str(data_root), category, train=False, transform=lambda x: x)
    n_px = size * size
    n_normal = n_anom = 0
    normal_px = defect_px = 0
    areas = []
    for i, s in enumerate(ds.samples):
        if s["label"] == 0:
            n_normal += 1
            normal_px += n_px
            continue
        m = ds.load_mask(i, size=size)
        d = int(m.sum())
        n_anom += 1
        defect_px += d
        normal_px += n_px - d
        areas.append(d / n_px)
    areas = np.asarray(areas, dtype=np.float64)
    # Some defective images have an empty GT mask (BTAD 02: 1, BTAD 03: 10).
    # They are excluded from the area statistics but kept in pixel_ratio.
    nonempty = areas[areas > 0]
    return {
        "n_normal": n_normal,
        "n_anomalous": n_anom,
        "n_normal_pixels": normal_px,
        "n_defect_pixels": defect_px,
        "pixel_ratio": normal_px / defect_px,
        "defect_area_median": float(np.median(nonempty)) if nonempty.size else float("nan"),
        "defect_area_mean": float(nonempty.mean()) if nonempty.size else float("nan"),
        "n_anomalous_empty_mask": int((areas == 0).sum()),
        "_labels": [s["label"] for s in ds.samples],
        "_names": [Path(s["path"]).name for s in ds.samples],
    }


def check_scores_npz(npz_path: Path, labels, names) -> str:
    """Check that the loader's test order matches the stored npz."""
    if not npz_path.exists():
        return "npz missing"
    with np.load(npz_path, allow_pickle=True) as d:
        lab = d["labels"].tolist()
        nm = [Path(str(p)).name for p in d["paths"]]
    if lab != list(labels):
        return "labels differ"
    if nm != list(names):
        return "paths differ"
    return "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows, checks = [], []
    for name in args.datasets:
        data_sub, res_sub, cats = DATASETS[name]
        pc = pd.read_csv(OUT_DIR / res_sub / "E0_reproduce" / "paper_comparison.csv",
                         dtype={"category": str}).set_index("category")
        for cat in cats:
            st = mask_stats(DATA_DIR / data_sub, cat)
            m = pc.loc[cat]
            row = {"dataset": name, "category": cat}
            row.update({k: v for k, v in st.items() if not k.startswith("_")})
            row.update({out: float(m[col]) for col, out in METRICS.items()})
            row["dPI"] = row["P_AUROC"] - row["I_AUROC"]
            rows.append(row)

            npz = check_scores_npz(OUT_DIR / res_sub / "E0_reproduce" / "scores" / f"{cat}.npz",
                                   st["_labels"], st["_names"])
            diffs = {out: row[out] - S12[cat][j] for j, out in enumerate(METRICS.values())}
            checks.append({
                "dataset": name, "category": cat,
                "csv_n_pos": int(m["n_pos"]), "csv_n_neg": int(m["n_neg"]),
                "counts_match_csv": (int(m["n_pos"]), int(m["n_neg"]))
                                    == (st["n_anomalous"], st["n_normal"]),
                "npz_order": npz,
                **{f"diff_{k}": v for k, v in diffs.items()},
                "max_abs_diff_vs_S12": max(abs(v) for v in diffs.values()),
            })
            print(f"{name:<14} {cat:<15} normal={st['n_normal']:>4} "
                  f"anom={st['n_anomalous']:>4} ratio={st['pixel_ratio']:>10.1f} "
                  f"area_med={st['defect_area_median']:.5f} npz={npz}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out / "category_stats.csv", index=False)
    ck = pd.DataFrame(checks)
    ck.to_csv(args.out / "category_stats_checks.csv", index=False)

    print(f"\n{len(df)} categories -> {args.out / 'category_stats.csv'}")
    bad = ck[ck.max_abs_diff_vs_S12 > S12_TOL]
    print(f"|stored - S12| > {S12_TOL}: {len(bad)} categories"
          + ("" if bad.empty else "\n" + bad[["dataset", "category", "max_abs_diff_vs_S12"]]
             .to_string(index=False)))
    print(f"count mismatch vs paper_comparison.csv: {int((~ck.counts_match_csv).sum())}")
    print(f"npz order not ok: {int((ck.npz_order != 'ok').sum())}")
    print(f"anomalous images with empty mask at {PIXEL_SIZE}px: "
          f"{int(df.n_anomalous_empty_mask.sum())}")


if __name__ == "__main__":
    main()

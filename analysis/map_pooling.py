"""Map-pooled image AUROC (report: Limitations, the "However, when image AUROC was
computed by pooling the anomaly map ..." sentence).

The report cites two results; each subcommand reproduces one of them.

  pool    For every one of the 58 categories, pool the final 518x518 anomaly map
          (the map used for pixel AUROC) into one image score per image:
            max    : maximum of the map
            top1   : mean of the top 1% pixels (ceil(0.01 * 518 * 518) = 2,684)
          and compute image AUROC (I_max, I_top1) and the gaps
          gap_max = P - I_max, gap_top1 = P - I_top1.  CPU only.
  corr    Spearman correlation between the defect area ratio and each gap over the
          58 categories, with a 95% percentile bootstrap CI (10,000 category
          resamples, seed 20261203)          -> r = -0.44 / -0.47 in the report
  mosaic  Mean change (mosaic - single) of the map-pooled image AUROC over the
          16 mosaic categories, from the outputs of manip_c_mosaic.py eval
                                             -> -7.5 / -6.9 pp in the report

Inputs (team Drive, under OUT_DIR = ewhacv/results):
  cross_dataset/dPI_stats/category_stats.csv         per-category P, I, mask statistics
  cross_dataset/s1s7_common_v01/<ds>/<cat>/common.npz  final patch maps, labels, GT counts
                                                        (all 58 categories; built by
                                                        analysis/common_eval.py)
  MPDD/E1/mosaic_2x2/eval_by_category.csv               manip_c_mosaic.py eval outputs
  MVTec/E1/mosaic_2x2_objects/eval_by_category.csv

The two halves pool different maps: `pool` uses the 518x518 smoothed map, while the
mosaic numbers come from manip_c_mosaic.py, which pools the 28x28 patch map
(top 1% = 8 patches).

Pixel AUROC P is taken from category_stats.csv (the validated reproduction);
it is not recomputed here.

Usage (repo root, paths.py configured):
  python analysis/map_pooling.py pool
  python analysis/map_pooling.py corr
  python analysis/map_pooling.py mosaic
Every input/output path can be overridden on the command line (see --help).
"""
import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

N_BOOT, SEED = 10000, 20261203


def out_dir():
    from paths import OUT_DIR          # imported lazily so --help works without Drive
    return OUT_DIR


def auroc(y, s):
    return 100.0 * roc_auc_score(y, s)


def final_map(patch, grid, size, sigma):
    """Patch map -> bilinear upsample to size x size -> Gaussian smoothing (pixel-AUROC map)."""
    img = Image.fromarray(np.asarray(patch, np.float32).reshape(grid))
    return gaussian_filter(np.asarray(img.resize((size, size), Image.Resampling.BILINEAR)), sigma)


def pooled_scores(F, grid, size, sigma):
    k = max(1, math.ceil(0.01 * size * size))
    mx, top = [], []
    for patch in F:
        U = final_map(patch, grid, size, sigma).ravel()
        mx.append(float(U.max()))
        top.append(float(np.partition(U, -k)[-k:].mean(dtype=np.float64)))
    return np.array(mx), np.array(top)


# ------------------------------------------------------------------ pool
def load_common(path, ref):
    """Validated S1/S7 common cache (s1s7-common-v0.1) of one category."""
    z = np.load(path, allow_pickle=False)
    y, g, F, cnt = z["labels"].astype(int), z["global_margin"], z["final_patch"], z["gt_count"]
    size = int(z["pixel_size"])
    assert len(y) == len(F) == len(cnt) == ref["n_normal"] + ref["n_anomalous"] and y.sum() == ref["n_anomalous"], path
    assert cnt.sum() == ref["n_defect_pixels"] and len(y) * size ** 2 - cnt.sum() == ref["n_normal_pixels"], path
    # defect area ratio = median over anomalous images with a non-empty mask (BTAD 02/03 have empty masks)
    assert abs(np.median(cnt[(y == 1) & (cnt > 0)] / size ** 2) - ref["defect_area_median"]) < 1e-10, path
    return y, g, F, tuple(z["grid"]), size, float(z["sigma"]), z["sample_ids"]


def pool_one(job):
    ref, src, score_dir = job
    y, g, F, grid, size, sigma, ids = load_common(src, ref)
    I = auroc(y, g)
    assert abs(I - ref["I_AUROC"]) < 1e-3, (ref["dataset"], ref["category"], I)   # same images as the report
    mx, top = pooled_scores(F, grid, size, sigma)
    pd.DataFrame(dict(sample_id=ids, label=y, global_score=g, map_max=mx, map_top1=top)).to_csv(
        score_dir / f"{ref['dataset']}__{ref['category']}.csv", index=False)
    P = ref["P_AUROC"]
    row = dict(dataset=ref["dataset"], category=ref["category"], defect_area_median=ref["defect_area_median"],
               P=P, I=I, I_max=auroc(y, mx), I_top1=auroc(y, top))
    row.update(gap_global=P - I, gap_max=P - row["I_max"], gap_top1=P - row["I_top1"])
    return row


def cmd_pool(a):
    if a.out.exists():
        sys.exit(f"{a.out} exists; pass a new --out")
    refs = pd.read_csv(a.stats, dtype={"category": str})
    jobs = []
    for ref in refs.to_dict("records"):
        path = a.cache / ref["dataset"] / ref["category"] / "common.npz"
        if not path.exists():
            sys.exit(f"missing cache: {path}")
        jobs.append((ref, path, a.out / "image_scores"))
    (a.out / "image_scores").mkdir(parents=True)
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(pool_one, jobs))
    df = pd.DataFrame(rows).sort_values(["dataset", "category"])
    assert len(df) == 58
    df.to_csv(a.out / "per_category.csv", index=False)
    print(f"58 categories -> {a.out / 'per_category.csv'}")
    print(df[["I", "I_max", "I_top1", "gap_global", "gap_max", "gap_top1"]].mean().round(3).to_string())


# ------------------------------------------------------------------ corr
def spearman_boot(x, cols, n_boot=N_BOOT, seed=SEED):
    """Spearman rho(x, col) with percentile bootstrap CIs over categories (ranks recomputed per draw)."""
    arr = np.column_stack([x] + cols)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n_boot, len(x)))
    R = rankdata(arr[idx], axis=1)
    R -= R.mean(1, keepdims=True)
    den = np.sqrt((R ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (R[:, :, :1] * R[:, :, 1:]).sum(1) / (den[:, :1] * den[:, 1:])
    point = [np.corrcoef(rankdata(x), rankdata(c))[0, 1] for c in cols]
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return point, lo, hi


def cmd_corr(a):
    df = pd.read_csv(a.per_category, dtype={"category": str})
    assert len(df) == 58
    gaps = ["gap_global", "gap_max", "gap_top1"]
    point, lo, hi = spearman_boot(df.defect_area_median.to_numpy(), [df[g].to_numpy() for g in gaps])
    res = pd.DataFrame(dict(gap=gaps, r=point, ci_lo=lo, ci_hi=hi, n=len(df)))
    res.to_csv(a.per_category.parent / "area_gap_correlations.csv", index=False)
    for _, r in res.iterrows():
        print(f"defect area ratio vs {r.gap:10s}: r = {r.r:+.2f}, [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]  (n = 58)")
    print("report (Limitations): gap_max -0.44 [-0.65, -0.18], gap_top1 -0.47 [-0.67, -0.22]")
    print("gap_global is printed for comparison only; Sec. 4.2 cites the dPI_stats analysis, "
          "whose bootstrap CI differs in the second decimal ([-0.73, -0.28]).")


# ------------------------------------------------------------------ mosaic
def cmd_mosaic(a):
    m = pd.concat([pd.read_csv(p) for p in a.eval_csv], ignore_index=True)
    assert len(m) == 16 and not m.category.duplicated().any(), "expected the 16 mosaic categories"
    rng = np.random.default_rng(0)
    rows = []
    for col, name in [("img_g_delta", "global score"), ("img_map_max_delta", "map max"),
                      ("img_map_top1_delta", "map top-1%")]:
        v = m[col].to_numpy(float)
        lo, hi = np.percentile(rng.choice(v, size=(N_BOOT, len(v))).mean(1), [2.5, 97.5])
        rows.append(dict(score=name, mean_delta_pp=v.mean(), ci_lo=lo, ci_hi=hi, n_decrease=int((v < 0).sum()), n=len(v)))
        print(f"{name:12s}: mean change {v.mean():+.2f} pp  [{lo:+.2f}, {hi:+.2f}]  decrease {int((v < 0).sum())}/16")
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(a.out / "mosaic_pooled_summary.csv", index=False)
    print("report: global score = Table 2 (-5.0, 13/16); map max, map top-1% = Limitations (-7.5, -6.9)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("pool")
    s.add_argument("--stats", type=Path, help="category_stats.csv")
    s.add_argument("--cache", type=Path, help="s1s7_common_v01 directory")
    s.add_argument("--out", type=Path)
    s.add_argument("--workers", type=int, default=4)
    c = sub.add_parser("corr")
    c.add_argument("--per-category", type=Path)
    m = sub.add_parser("mosaic")
    m.add_argument("--eval-csv", type=Path, nargs=2, metavar=("MPDD_CSV", "MVTEC_CSV"))
    m.add_argument("--out", type=Path)
    a = p.parse_args()

    need = {"pool": ["stats", "cache", "out"],
            "corr": ["per_category"], "mosaic": ["eval_csv"]}[a.cmd]
    if any(getattr(a, k) is None for k in need):            # fill defaults from paths.OUT_DIR
        o = out_dir()
        res = o / "cross_dataset" / "map_pooling"
        defaults = dict(stats=o / "cross_dataset" / "dPI_stats" / "category_stats.csv",
                        cache=o / "cross_dataset" / "s1s7_common_v01",
                        out=res, per_category=res / "per_category.csv",
                        eval_csv=[o / "MPDD" / "E1" / "mosaic_2x2" / "eval_by_category.csv",
                                  o / "MVTec" / "E1" / "mosaic_2x2_objects" / "eval_by_category.csv"])
        for k in need:
            if getattr(a, k) is None:
                setattr(a, k, defaults[k])
        if a.cmd == "mosaic" and a.out is None:
            a.out = res
    {"pool": cmd_pool, "corr": cmd_corr, "mosaic": cmd_mosaic}[a.cmd](a)


if __name__ == "__main__":
    main()

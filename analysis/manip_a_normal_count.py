"""Manipulation A: change only the normal:defect pixel ratio.

The team's dPI analysis correlates two dataset statistics with the gap
dPI = pixel AUROC - image AUROC: the defect area (defect pixels / image pixels,
per defect image) and the test-set normal:defect pixel ratio. The two move
together across categories. This script changes the ratio alone, on the same
E0 scores (no new inference): the number of GOOD test images is scaled by k
while the defect images, their masks and every score stay fixed.

  k < 1   random subsets of round(k * n_good) good images (R repeats, mean/sd)
  k > 1   every good image counted k times (exact replication, via weights)

Metrics per category and k (all computed with per-image weights, so nothing
is re-scored):
  image   AUROC, max-F1, AP of g (global_margin, the paper's image score)
  pixel   AUROC, max-F1, AP of the paper map (same recipe as
          e1_pixel_by_size.py: mean of reg8mix/reg32mix(+refined), background
          patches -> image minimum via the paper's colour mask and language
          gate, 256-px grid, sigma 4 at 518 px)

Prediction from the metric definitions: both AUROCs stay put (in expectation
for k < 1, exactly for k > 1); F1 and AP fall as the ratio grows. If so, the
ratio by itself does not move dPI, and the ratio-dPI correlation across
categories comes from what travels with it.

GT / colour masks are cached in OUT_DIR/<dataset>/E1/pixel_by_size/{gt,fg}/
(shared with e1_pixel_by_size.py).

Outputs:
  OUT_DIR/<dataset>/E1/normal_count/by_category.csv
  OUT_DIR/cross_dataset/manipulation_A_normal_count/{by_category,summary}.csv
    (written by --summary after all datasets)

Usage (repo root, EWHACV_DRIVE set):
    python analysis/manip_a_normal_count.py --dataset MPDD
    python analysis/manip_a_normal_count.py --dataset MVTec --folder mvtec_anomaly_detection
    python analysis/manip_a_normal_count.py --summary
"""
import argparse
import csv
import io
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e1_defect_size import load_gate, local_image_path  # noqa: E402
from e1_pixel_by_size import GATE, key, load_colour_fg, smooth_up  # noqa: E402
from e4_resolution import DEFAULT_MAP, PIX, gt_mask  # noqa: E402

KS = [0.25, 0.5, 1.0, 2.0, 4.0]
DATASETS = ["MVTec", "VisA", "BTAD", "MPDD", "DAGM", "DTD-Synthetic"]
FOLDER = {"MVTec": "mvtec_anomaly_detection"}
METRICS = ["img_auroc", "img_f1", "img_ap", "px_auroc", "px_f1", "px_ap"]


class Ranked:
    """Scores sorted once; metrics for any per-item weight vector."""

    def __init__(self, s, y, owner):
        order = np.argsort(-s, kind="mergesort")
        s = s[order]
        self.y = y[order].astype(bool)
        self.owner = owner[order]                       # image index of each item
        self.last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]

    def metrics(self, w_img):
        w = w_img[self.owner]
        tp = np.cumsum(np.where(self.y, w, 0.0))[self.last]
        fp = np.cumsum(np.where(self.y, 0.0, w))[self.last]
        P, N = tp[-1], fp[-1]
        tpr, fpr = np.r_[0, tp / P], np.r_[0, fp / N]
        au = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
        prec, rec = tp / np.maximum(tp + fp, 1e-12), tp / P
        ap = float(np.sum(np.diff(np.r_[0, rec]) * prec))
        f1 = float(np.max(2 * prec * rec / np.maximum(prec + rec, 1e-12)))
        return au, f1, ap, N / P


def load_npz(path, tries=5):
    """Read a whole npz into memory; retry on the occasional bad read over the Drive mount."""
    for t in range(tries):
        try:
            with np.load(io.BytesIO(Path(path).read_bytes()), allow_pickle=False) as z:
                return {k: z[k] for k in z.files}
        except (zipfile.BadZipFile, OSError) as e:
            print(f"[retry {t + 1}] {path}: {e}", flush=True)
            time.sleep(5)
    raise SystemExit(f"cannot read {path}")


def load_masks(cat, z, data_root, cache_dir, workers):
    paths = [key(x) for x in z["paths"]]
    grid = tuple(int(v) for v in z["grid"])
    out = {}
    for kind in ("gt", "fg"):
        f = cache_dir / kind / f"{cat}.npz"
        if f.is_file():
            c = load_npz(f)
            if [key(x) for x in c["path"]] == paths:
                out[kind] = (np.unpackbits(c["bits"], axis=1)[:, :PIX * PIX].reshape(-1, PIX, PIX).astype(bool)
                             if kind == "gt" else c["fg"])
    if "fg" not in out:
        print(f"[{cat}] colour masks for {len(paths)} images ...", flush=True)
        colour_fg = load_colour_fg()
        with ThreadPoolExecutor(workers) as ex:
            out["fg"] = np.stack(list(ex.map(
                lambda x: colour_fg(str(local_image_path(data_root, cat, str(x))), grid)[0], z["paths"])))
        (cache_dir / "fg").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_dir / "fg" / f"{cat}.npz", path=np.array(paths), fg=out["fg"])
    if "gt" not in out:
        print(f"[{cat}] GT masks ...", flush=True)
        with ThreadPoolExecutor(workers) as ex:
            out["gt"] = np.stack(list(ex.map(lambda i: gt_mask(data_root, cat, z, i, PIX), range(len(paths)))))
        (cache_dir / "gt").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_dir / "gt" / f"{cat}.npz", path=np.array(paths),
                            bits=np.packbits(out["gt"].reshape(len(paths), -1), axis=1))
    return out["gt"], out["fg"]


def run_dataset(args):
    from paths import DATA_DIR, OUT_DIR
    ds = args.dataset
    data_root = DATA_DIR / (args.folder or FOLDER.get(ds, ds))
    e0 = OUT_DIR / ds / "E0_reproduce"
    cache_dir = OUT_DIR / ds / "E1" / "pixel_by_size"
    out = OUT_DIR / ds / "E1" / "normal_count"
    out.mkdir(parents=True, exist_ok=True)
    ref = {r["category"]: r for r in csv.DictReader(open(e0 / "paper_comparison.csv"))}
    rng = np.random.default_rng(args.seed)

    rows = []
    for npz in sorted((e0 / "scores").glob("*.npz")):
        cat = npz.stem
        z = load_npz(npz)
        grid = tuple(int(v) for v in z["grid"])
        lab = z["labels"].astype(int)
        gt, fg = load_masks(cat, z, data_root, cache_dir, args.workers)
        ex = load_gate(e0 / "foreground_gate_cache", cat, z["paths"], GATE)
        if ex is not None:
            fg = fg | ex[:, None]
        dfl = np.mean([z[k].astype(np.float64) for k in DEFAULT_MAP], 0)
        paper = np.where(fg, dfl, dfl.min(1, keepdims=True))
        U = smooth_up(paper, grid)

        n = len(lab)
        img = Ranked(z["global_margin"].astype(np.float64), lab == 1, np.arange(n))
        px = Ranked(U.reshape(-1), gt.reshape(-1), np.repeat(np.arange(n), PIX * PIX))
        good = np.where(lab == 0)[0]

        base = None
        for k in KS:
            if k < 1:
                m = max(2, int(round(k * len(good))))
                ws = []
                for _ in range(args.repeats):
                    w = (lab == 1).astype(np.float64)
                    w[rng.choice(good, m, replace=False)] = 1.0
                    ws.append(w)
            else:
                ws = [np.where(lab == 1, 1.0, k)]
            vals = np.array([[*img.metrics(w)[:3], *px.metrics(w)] for w in ws])  # 7 cols, last = px ratio
            mean, sd = vals.mean(0), vals.std(0)
            row = dict(dataset=ds, category=cat, k=k, n_good=int(round(sum(ws[0][good]))), n_defect=int((lab == 1).sum()),
                       repeats=len(ws), pixel_ratio=float(mean[6]))
            for j, mname in enumerate(METRICS):
                row[mname] = 100 * mean[j]
                row[f"{mname}_sd"] = 100 * sd[j]
            if k == 1.0:
                base = row
            rows.append(row)
        r = ref.get(cat, {})
        print(f"[{cat}] k=1: img AUROC {base['img_auroc']:.2f} (E0 {float(r.get('img_auroc', 'nan')):.2f}), "
              f"px AUROC {base['px_auroc']:.2f} (E0 {float(r.get('px_auroc', 'nan')):.2f}, 518 px)", flush=True)

    with open(out / "by_category.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"saved to {out / 'by_category.csv'}")


def summary():
    from paths import OUT_DIR
    rows = []
    for ds in DATASETS:
        f = OUT_DIR / ds / "E1" / "normal_count" / "by_category.csv"
        if f.is_file():
            rows += list(csv.DictReader(open(f)))
        else:
            print(f"[warn] missing {f}")
    for r in rows:
        for k, v in r.items():
            if k not in ("dataset", "category"):
                r[k] = float(v)
    out = OUT_DIR / "cross_dataset" / "manipulation_A_normal_count"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "by_category.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    base = {(r["dataset"], r["category"]): r for r in rows if r["k"] == 1.0}
    summ = []
    for scope in DATASETS + ["ALL"]:
        for k in KS:
            sel = [r for r in rows if r["k"] == k and (scope == "ALL" or r["dataset"] == scope)]
            if not sel:
                continue
            row = dict(scope=scope, k=k, n_categories=len(sel),
                       median_pixel_ratio=float(np.median([r["pixel_ratio"] for r in sel])))
            for m in METRICS + ["dPI"]:
                get = (lambda r: r["px_auroc"] - r["img_auroc"]) if m == "dPI" else (lambda r, m=m: r[m])
                d = [get(r) - get(base[(r["dataset"], r["category"])]) for r in sel]
                row[f"{m}"] = float(np.mean([get(r) for r in sel]))
                row[f"d_{m}"] = float(np.mean(d))
                row[f"max_abs_d_{m}"] = float(np.max(np.abs(d)))
            summ.append(row)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(summ[0]))
        w.writeheader()
        w.writerows(summ)

    print("ALL categories: mean change vs k=1 (percentage points); max |change| in brackets")
    print(f"{'k':>5}{'ratio':>8}" + "".join(f"{m:>18}" for m in METRICS + ["dPI"]))
    for s in summ:
        if s["scope"] == "ALL":
            print(f"{s['k']:5}{s['median_pixel_ratio']:8.0f}" + "".join(
                f"{s['d_' + m]:+8.2f} [{s['max_abs_d_' + m]:5.2f}]" for m in METRICS + ["dPI"]))
    print(f"saved to {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--folder", default=None, help="Folder under DATA_DIR (default per dataset)")
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--summary", action="store_true", help="Combine all datasets into cross_dataset/")
    args = p.parse_args()
    if args.summary:
        summary()
    elif args.dataset:
        run_dataset(args)
    else:
        p.error("give --dataset or --summary")


if __name__ == "__main__":
    main()

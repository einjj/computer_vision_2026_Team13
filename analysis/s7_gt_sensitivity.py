"""S7-a: sensitivity of the pixel AUROC to the extent of the GT annotation.

Built on the team's S1/S7 common evaluation cache (common_eval.py,
protocol s1s7-common-v0.1): the final map, image labels, global_margin and the
518x518 GT come from a validated common.npz (load_validated / iter_maps), so
S1 and S7 evaluate exactly the same model output. Nothing is re-inferred, and
labels, global_margin and score maps are never changed; only copies of the GT
are grown or shrunk.

Operations (518-px evaluation grid, Euclidean disk via distance_transform_edt):
  dilation r   GT | {pixels within r of the GT}        (empty GT stays empty)
  erosion  r   {GT pixels farther than r from a non-GT pixel}
               (the image border is not a GT boundary, so a GT touching the
               border is not eroded from that side)
Radii: --radii, default 1 2 4 8 (the team's initial levels; 0 = baseline).
One map patch is 518/28 = 18.5 px, so these radii are all below one patch.

Subsets (every delta is against the baseline of the SAME subset):
  all              every image. Dilation. Its baseline is E0's set.
  erosion_common   normal images + defect images whose (non-empty) GT survives
                   erosion by the LARGEST radius; matched baseline.
  erosion_all      every image; a GT that vanishes leaves an all-negative
                   defect image (label unchanged). Sensitivity check only.
  Defect images with an empty original GT keep label 1 and an empty GT; they
  are in "all"/"erosion_all" (as in E0) and never in "erosion_common".

Metrics: exact pixel AUROC with ties = 0.5 (one global sort per subset; the
same quantity as common_eval.exact_auc, checked against validation.json at
radius 0), plus pixel AP and max-F1 as extras. Image AUROC = AUROC of
global_margin on the subset (fixed by design).
Optional paired image bootstrap (--n-boot, stratified normal/defect) of the
AUROC delta for --boot-radii, exact under image weights via the image-pair
concordance matrix.

Output (a NEW folder; nothing is overwritten): <out>/s7a_by_category.csv with
the team's minimum columns + operation, radius_px, mask_area_ratio,
mean_gt_share, n_masks_vanished, n_excluded_images, added_bg_share, AP/F1,
CI; <out>/run_config.json (code and cache SHA-256, software); status.json.

Usage:
    python analysis/s7_gt_sensitivity.py --common-code ~/Downloads/s1s7_common \
        --cache-root ~/Downloads/s1s7_common/demo --out <new folder>
    # full run, once the common cache exists:
    python analysis/s7_gt_sensitivity.py --common-code <dir with common_eval.py> \
        --cache-root $EWHACV_DRIVE/results/cross_dataset/s1s7_common_v01 \
        --out $EWHACV_DRIVE/results/s7_gt_sensitivity/s7a_v01
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

SIZE = 518
GRID = (28, 28)
COLUMNS = ["dataset", "category", "map", "cache_sha256", "condition", "subset_id", "n_images", "n_pos_images",
           "n_neg_images", "n_positive_pixels", "n_negative_pixels", "image_auc_pct", "pixel_auc_pct",
           "baseline_pixel_auc_pct", "delta_pp", "notes",
           "operation", "radius_px", "mask_area_ratio", "mean_gt_share", "n_masks_vanished", "n_excluded_images",
           "added_bg_share", "pixel_ap_pct", "delta_ap_pp", "pixel_f1_pct", "delta_f1_pp",
           "delta_ci_lo_pp", "delta_ci_hi_pp", "n_boot"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- GT operations
def dilate(m, r):
    return m.copy() if r == 0 or not m.any() else distance_transform_edt(~m) <= r


def erode(m, r):
    return m.copy() if r == 0 or not m.any() else distance_transform_edt(m) > r


# ---------------------------------------------------------------- metrics
class Sorted:
    """All pixels of a subset sorted once (descending); metrics for any GT variant."""

    def __init__(self, S):
        s = S.reshape(-1)
        self.order = np.argsort(-s, kind="stable")
        ss = s[self.order]
        self.last = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(ss) - 1]   # end of each tie group

    def metrics(self, Y):
        y = Y.reshape(-1)[self.order]
        tp = np.cumsum(y, dtype=np.int64)[self.last].astype(np.float64)
        fp = (self.last + 1) - tp
        P, N = tp[-1], fp[-1]
        tpr, fpr = np.r_[0, tp / P], np.r_[0, fp / N]
        au = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))      # trapezoid = ties counted 0.5
        prec, rec = tp / (tp + fp), tp / P
        ap = float(np.sum(np.diff(np.r_[0, rec]) * prec))
        f1 = float(np.max(2 * prec * rec / np.maximum(prec + rec, 1e-12)))
        return au, ap, f1, int(P), int(N)


def concordance(S, Y):
    """C[i, j] = #(pos pixel of image i > neg pixel of image j) + 0.5 ties.
    Weighted AUROC = w C w / ((w.P)(w.N))."""
    n = len(S)
    pos = [S[i][Y[i]] for i in range(n)]
    owner = np.concatenate([np.full(len(p), i) for i, p in enumerate(pos)])
    allpos = np.concatenate(pos)
    C, Nn = np.zeros((n, n)), np.zeros(n)
    for j in range(n):
        neg = np.sort(S[j][~Y[j]])
        Nn[j] = len(neg)
        if len(neg):
            lo, hi = np.searchsorted(neg, allpos, "left"), np.searchsorted(neg, allpos, "right")
            C[:, j] = np.bincount(owner, lo + 0.5 * (hi - lo), minlength=n)
    return C, np.array([len(p) for p in pos], float), Nn


def w_auc(C, P, N, w):
    return float(w @ C @ w / ((w @ P) * (w @ N)))


def image_auc(g, lab):
    from sklearn.metrics import roc_auc_score
    return 100 * roc_auc_score(lab, g)


# ---------------------------------------------------------------- one category
def run_category(ce, cdir, ds, cat, args, rng):
    rep = json.loads((cdir / "validation.json").read_text(encoding="utf-8"))
    rows = []
    with ce.load_validated(cdir) as cache:
        n = len(cache["labels"])
        S = np.empty((n, SIZE, SIZE), np.float32)
        G = np.empty((n, SIZE, SIZE), bool)
        lab = np.empty(n, int)
        g = np.empty(n)
        for i, (_, l, gm, s, m) in enumerate(ce.iter_maps(cache, "final")):
            S[i], G[i], lab[i], g[i] = s, m, l, gm
        eff = np.asarray(cache["effective_fg"]).reshape(-1, *GRID)
    r_idx = np.floor(np.arange(SIZE) * GRID[0] / SIZE).astype(int)
    bg = ~eff[:, r_idx][:, :, r_idx]                     # pixels on patches filled with the image minimum
    nonempty = G.reshape(n, -1).any(1)
    radii = sorted(set(args.radii) - {0})
    rmax = max(radii)

    variants = {("dilation", r): np.stack([dilate(G[i], r) if lab[i] else G[i] for i in range(n)]) for r in radii}
    variants.update({("erosion", r): np.stack([erode(G[i], r) if lab[i] else G[i] for i in range(n)]) for r in radii})
    survive = np.array([bool(lab[i]) and variants[("erosion", rmax)][i].any() for i in range(n)])

    subsets = [("all", np.ones(n, bool), "dilation", "every image (E0 set)"),
               (f"erosion_common_r{rmax:g}", (lab == 0) | survive, "erosion",
                f"normal + defect images whose non-empty GT survives erosion by {rmax:g} px"),
               ("erosion_all", np.ones(n, bool), "erosion", "every image; vanished GT -> all-negative defect image")]
    base_cache = {}
    for sid, keep, op, note in subsets:
        idx = np.flatnonzero(keep)
        if lab[idx].sum() == 0:
            print(f"[{cat}] {sid}: no defect image left, skipped", flush=True)
            continue
        if sid not in base_cache:
            srt = Sorted(S[idx])
            base = srt.metrics(G[idx])
            base_cache[sid] = (srt, base)
        srt, base = base_cache[sid]
        img = image_auc(g[idx], lab[idx])
        n_excl = int(((lab == 1) & ~keep).sum())
        boot0 = concordance(S[idx], G[idx]) if args.n_boot and any(r in args.boot_radii for r in radii) else None
        for r in [0] + radii:
            Y = G[idx] if r == 0 else variants[(op, r)][idx]
            au, ap, f1, P, N = (base if r == 0 else srt.metrics(Y))
            orig_ne = [i for i in idx if lab[i] and nonempty[i]]
            added = (Y & ~G[idx]) if op == "dilation" and r else None
            row = dict(dataset=ds, category=cat, map="final", cache_sha256=rep["common_sha256"],
                       condition="baseline" if r == 0 else f"{op}_r{r:g}", subset_id=sid, n_images=len(idx),
                       n_pos_images=int(lab[idx].sum()), n_neg_images=int((lab[idx] == 0).sum()),
                       n_positive_pixels=P, n_negative_pixels=N, image_auc_pct=img, pixel_auc_pct=100 * au,
                       baseline_pixel_auc_pct=100 * base[0], delta_pp=100 * (au - base[0]), notes=note,
                       operation="none" if r == 0 else op, radius_px=r, mask_area_ratio=P / base[3],
                       mean_gt_share=float(Y[lab[idx] == 1].mean()),
                       n_masks_vanished=int(sum(not Y[k].any() for k, i in enumerate(idx) if i in orig_ne)),
                       n_excluded_images=n_excl,
                       added_bg_share=float((added & bg[idx]).sum() / max(added.sum(), 1)) if added is not None else "",
                       pixel_ap_pct=100 * ap, delta_ap_pp=100 * (ap - base[1]), pixel_f1_pct=100 * f1,
                       delta_f1_pp=100 * (f1 - base[2]), delta_ci_lo_pp="", delta_ci_hi_pp="", n_boot=0)
            if r == 0 and abs(100 * au - rep["computed"]["px_auroc"]) > 1e-6 and sid == "all":
                raise SystemExit(f"{cat}: baseline {100 * au} != validated {rep['computed']['px_auroc']}")
            if boot0 is not None and r in args.boot_radii:
                C0, P0, N0 = boot0
                if abs(w_auc(C0, P0, N0, np.ones(len(idx))) - base[0]) > 1e-9:
                    raise SystemExit(f"{cat}: concordance AUROC disagrees with the sorted AUROC")
                C1, P1, N1 = concordance(S[idx], Y)
                li = lab[idx]
                gi, di = np.flatnonzero(li == 0), np.flatnonzero(li == 1)
                d = []
                for _ in range(args.n_boot):
                    w = np.bincount(np.r_[rng.choice(gi, len(gi)), rng.choice(di, len(di))],
                                    minlength=len(idx)).astype(float)
                    d.append(w_auc(C1, P1, N1, w) - w_auc(C0, P0, N0, w))
                row["delta_ci_lo_pp"], row["delta_ci_hi_pp"] = (100 * v for v in np.percentile(d, [2.5, 97.5]))
                row["n_boot"] = args.n_boot
            rows.append(row)
    b = rows[0]
    print(f"[{ds}/{cat}] baseline px {b['pixel_auc_pct']:.10f} (validated {rep['computed']['px_auroc']:.10f}), "
          f"img {b['image_auc_pct']:.4f} | erosion common set keeps {int(survive.sum())}/{int(nonempty[lab == 1].sum())} "
          f"non-empty defect GT", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--common-code", type=Path, required=True, help="Folder with the team's common_eval.py")
    p.add_argument("--cache-root", type=Path, required=True, help="<root>/<dataset>/<category>/common.npz")
    p.add_argument("--out", type=Path, required=True, help="New output folder (must not exist)")
    p.add_argument("--datasets", nargs="*", default=None)
    p.add_argument("--categories", nargs="*", default=None)
    p.add_argument("--radii", type=float, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--n-boot", type=int, default=0)
    p.add_argument("--boot-radii", type=float, nargs="*", default=[8])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    sys.path.insert(0, str(args.common_code.resolve()))
    import common_eval as ce
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; choose a new output folder")
    args.out.mkdir(parents=True)
    import scipy
    import sklearn
    cfg = dict(script=Path(__file__).name, script_sha256=sha(__file__),
               common_code_sha256=sha(Path(ce.__file__)), protocol_version=ce.VERSION,
               cache_root=str(args.cache_root), radii=args.radii, n_boot=args.n_boot, boot_radii=args.boot_radii,
               seed=args.seed, map="final",
               software=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                             sklearn=sklearn.__version__))
    (args.out / "run_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    rng = np.random.default_rng(args.seed)
    rows, status = [], []
    dsets = args.datasets or sorted(d.name for d in args.cache_root.iterdir() if d.is_dir())
    for ds in dsets:
        cats = args.categories or sorted(c.name for c in (args.cache_root / ds).iterdir()
                                         if (c / "common.npz").is_file())
        for cat in cats:
            t0 = time.time()
            try:
                rows += run_category(ce, args.cache_root / ds / cat, ds, cat, args, rng)
                status.append(dict(dataset=ds, category=cat, ok=True, seconds=round(time.time() - t0, 1)))
            except Exception as exc:          # keep going; record the failure
                status.append(dict(dataset=ds, category=cat, ok=False, error=f"{type(exc).__name__}: {exc}"))
                print(f"[{ds}/{cat}] FAILED: {exc}", flush=True)
            (args.out / "status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
            if rows:
                with open(args.out / "s7a_by_category.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, COLUMNS)
                    w.writeheader()
                    w.writerows(rows)
    print(f"saved to {args.out}")
    return 0 if all(s["ok"] for s in status) else 1


if __name__ == "__main__":
    sys.exit(main())

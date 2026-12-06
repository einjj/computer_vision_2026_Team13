"""E4: compare a higher-resolution run against the 448 baseline (E0).

Needs both runs' ``scores/{category}.npz`` and their E1 output
(``analysis/e1_defect_size.py --run <run>``), i.e. no GPU.

Writes to OUT_DIR/<run>/e4_vs_<base>/:
  image_auroc_paired.csv  image AUROC per category x subset (all, Q1-Q4, sub-patch) x score,
                          base vs run on the same images, paired stratified bootstrap
                          (Delta = run - base, 95% CI, two-sided bootstrap p). Bins come
                          from the base run so both use identical defect groups.
  pixel_metrics.csv       pixel AUROC / AP / max-F1 of the raw and default maps; both
                          resolutions upsampled (bilinear) to a common 256x256 grid, GT
                          resized (nearest). Exact over all pixels, no CI.
  raw_map_probe.csv       where the raw map's top-1% patches sit (GT, background, border)
                          and AUROC with defect patches removed / defect-patch max vs the
                          good images' top-1% (the analysis in docs/e4_resolution.md 5.1).
  top_patches_{cat}.png   top-1% raw-map patches, base (left) vs run (right), for the 4
                          good images scoring highest and 4 defects scoring lowest in <run>.

Usage (from the repo root, EWHACV_DRIVE set):
    python analysis/e4_resolution.py --run MPDD_896
    python analysis/e4_resolution.py --run MPDD_896_from448
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e1_defect_size import PATCH, auroc, find_mask, local_image_path  # noqa: E402

SCORES = ["g", "raw_max", "raw_top1", "raw_max_fg", "raw_top1_fg",
          "default_max", "default_top1", "default_top1_fg",
          "default_max_gate", "default_top1_gate"]
DEFAULT_MAP = ["field_class_reg8mix", "field_class_reg8mix_refined",
               "field_class_reg32mix", "field_class_reg32mix_refined"]
PIX = 256          # common grid for pixel metrics
TOP_FRAC = 0.01


def write_csv(path: Path, rows, keys):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys, restval="")
        w.writeheader()
        w.writerows(rows)


def load_npz(run_dir: Path, cat: str):
    return np.load(run_dir / "scores" / f"{cat}.npz", allow_pickle=False)


def gt_mask(data_root: Path, cat: str, z, i: int, size: int) -> np.ndarray:
    if not z["labels"][i]:
        return np.zeros((size, size), bool)
    stem = Path(str(z["paths"][i])).stem
    m = find_mask(data_root, cat, str(z["defect_types"][i]), stem)
    if m is None:
        raise SystemExit(f"{cat}: no GT mask for {z['paths'][i]}")
    return np.asarray(Image.open(m).convert("L").resize((size, size), Image.NEAREST)) > 0


# ---------------------------------------------------------------- image AUROC
def image_paired(base_dir, run_dir, cats, n_boot, seed):
    def load(d):
        with open(d / "e1_defect_size" / "per_image.csv") as f:
            return {r["path"]: r for r in csv.DictReader(f) if r["category"] in cats}
    a, b = load(base_dir), load(run_dir)
    if set(a) != set(b):
        raise SystemExit("base and run have different test images")
    scores = [s for s in SCORES if s in next(iter(a.values())) and s in next(iter(b.values()))]
    sub_patch = 1 / 784          # one 16-px patch at 448

    rng = np.random.default_rng(seed)
    rows = []
    for c in cats:
        neg = [k for k, r in a.items() if r["category"] == c and r["label"] == "0"]
        pos = [k for k, r in a.items() if r["category"] == c and r["label"] == "1"]
        subsets = [("all", pos)] + \
                  [(f"Q{q + 1}", [k for k in pos if a[k]["bin_image"] == str(q)]) for q in range(4)] + \
                  [("sub-patch", [k for k in pos if float(a[k]["defect_img_ratio"]) < sub_patch])]
        for name, p in subsets:
            if len(p) < 3:
                rows.append(dict(category=c, subset=name, n_pos=len(p), n_neg=len(neg)))
                continue
            bp = rng.integers(0, len(p), (n_boot, len(p)))
            bn = rng.integers(0, len(neg), (n_boot, len(neg)))
            for s in scores:
                P = [np.array([float(d[x][s]) for x in p]) for d in (a, b)]
                N = [np.array([float(d[x][s]) for x in neg]) for d in (a, b)]
                v0, v1 = auroc(P[0], N[0]), auroc(P[1], N[1])
                diffs = np.array([auroc(P[1][i], N[1][j]) - auroc(P[0][i], N[0][j])
                                  for i, j in zip(bp, bn)])
                lo, hi = np.percentile(diffs, [2.5, 97.5])
                rows.append(dict(category=c, subset=name, score=s, n_pos=len(p), n_neg=len(neg),
                                 auroc_base=v0, auroc_run=v1, delta=v1 - v0, ci_lo=lo, ci_hi=hi,
                                 p_boot=min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))))
    return rows


# ---------------------------------------------------------------- pixel metrics
def upsample(x, grid):
    a = x.reshape(-1, *grid).astype(np.float32)
    return np.stack([np.asarray(Image.fromarray(m).resize((PIX, PIX), Image.BILINEAR)) for m in a])


def pixel_metrics(score: np.ndarray, gt: np.ndarray):
    """Exact pixel AUROC (ties averaged), AP and max-F1 over all pixels."""
    s, g = score.ravel().astype(np.float64), gt.ravel()
    npos, nneg = int(g.sum()), int((~g).sum())
    order = np.argsort(-s, kind="mergesort")
    s, g = s[order], g[order]
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]       # end of each tie group
    tp = np.cumsum(g)[last].astype(np.float64)
    fp = (last + 1) - tp
    tpr, fpr = np.r_[0, tp / npos], np.r_[0, fp / nneg]
    au = float((getattr(np, "trapezoid", None) or np.trapz)(tpr, fpr))
    prec, rec = tp / (tp + fp), tp / npos
    ap = float(np.sum(np.diff(np.r_[0, rec]) * prec))
    f1 = float(np.max(2 * prec * rec / np.maximum(prec + rec, 1e-12)))
    return au, ap, f1


def pixel_table(base_dir, run_dir, data_root, cats, labels):
    rows = []
    for c in cats:
        gt = None
        for tag, d in zip(labels, (base_dir, run_dir)):
            z = load_npz(d, c)
            grid = tuple(int(v) for v in z["grid"])
            if gt is None:
                gt = np.stack([gt_mask(data_root, c, z, i, PIX) for i in range(len(z["labels"]))])
            maps = {"raw": upsample(z["field_class"], grid),
                    "default": np.mean([upsample(z[k], grid) for k in DEFAULT_MAP], 0)}
            for name, m in maps.items():
                au, ap, f1 = pixel_metrics(m, gt)
                rows.append(dict(category=c, map=name, run=tag, grid=f"{grid[0]}x{grid[1]}",
                                 pixel_auroc=au, pixel_ap=ap, pixel_max_f1=f1))
    return rows


# ---------------------------------------------------------------- raw-map probe
def probe(base_dir, run_dir, data_root, cats, labels):
    rows, cache = [], {}
    for c in cats:
        for tag, d in zip(labels, (base_dir, run_dir)):
            z = load_npz(d, c)
            geo = np.load(d / "e1_defect_size" / "geometry" / f"{c}.npz", allow_pickle=False)
            gh = int(z["grid"][0]); P = gh * gh; K = max(1, int(round(TOP_FRAC * P)))
            F = z["field_class"].astype(float); lab = z["labels"].astype(int)
            fgp = geo["fg_patch"]
            D, G = np.where(lab == 1)[0], np.where(lab == 0)[0]
            gtp = np.stack([gt_mask(data_root, c, z, i, gh * PATCH)
                            .reshape(gh, PATCH, gh, PATCH).any(axis=(1, 3)).ravel()
                            for i in range(len(lab))])
            ring = max(1, gh // 28)                       # same physical ring as 1 patch at 448
            dil = np.stack([ndi.binary_dilation(x.reshape(gh, gh), iterations=ring).ravel() for x in gtp])
            border = np.zeros((gh, gh), bool)
            border[:ring] = border[-ring:] = border[:, :ring] = border[:, -ring:] = True
            border = border.ravel()
            order = np.argsort(-F, 1)[:, :K]
            top1 = np.take_along_axis(F, order, 1).mean(1)
            excl = np.array([np.sort(F[i][~dil[i]])[-K:].mean() for i in range(len(lab))])
            gtmax = np.array([F[i, gtp[i]].max() for i in D])
            share = lambda mask, idx: float(np.mean([mask[i][order[i]].mean() for i in idx]))
            rows.append(dict(
                category=c, run=tag, grid=f"{gh}x{gh}", top_k=K,
                auroc_raw_top1=auroc(top1[D], top1[G]),
                auroc_defect_patches_removed=auroc(excl[D], excl[G]),
                auroc_gt_max_vs_good_top1=auroc(gtmax, top1[G]),
                defect_topk_touch_gt=float(np.mean([dil[i, order[i]].any() for i in D])),
                good_topk_on_background=share(~fgp, G), defect_topk_on_background=share(~fgp, D),
                good_topk_on_border=share(np.broadcast_to(border, F.shape), G),
                defect_topk_on_border=share(np.broadcast_to(border, F.shape), D)))
            cache[(c, tag)] = (z, F, K, gh)
    return rows, cache


def figure(cache, data_root, cat, labels, out_path, size=448):
    zb, Fb, Kb, gb = cache[(cat, labels[0])]
    zr, Fr, Kr, gr = cache[(cat, labels[1])]
    lab = zb["labels"]
    s_run = np.sort(Fr, 1)[:, -Kr:].mean(1)
    G, D = np.where(lab == 0)[0], np.where(lab == 1)[0]
    pick = list(G[np.argsort(-s_run[G])[:4]]) + list(D[np.argsort(s_run[D])[:4]])

    def panel(i, z, F, K, gh, tag):
        img = Image.open(local_image_path(data_root, cat, str(z["paths"][i]))).convert("RGB")
        a = np.asarray(img.resize((size, size))).astype(float)
        m = np.zeros(gh * gh, bool); m[np.argsort(-F[i])[:K]] = True
        big = np.kron(m.reshape(gh, gh), np.ones((size // gh, size // gh), bool))
        a[big] = a[big] * 0.3 + np.array([255, 0, 0]) * 0.7
        if lab[i]:
            g = gt_mask(data_root, cat, z, i, size)
            edge = (g ^ np.pad(g, 1)[2:, 1:-1]) | (g ^ np.pad(g, 1)[1:-1, 2:])
            a[edge] = [0, 255, 0]
        out = Image.fromarray(a.astype(np.uint8)); d = ImageDraw.Draw(out)
        p = Path(str(z["paths"][i]))
        d.rectangle([0, 0, size, 22], fill=(0, 0, 0))
        d.text((4, 4), f"{p.parts[-2]} {p.name}  {tag}", fill=(255, 255, 255))
        return np.asarray(out)

    rows = [np.hstack([panel(i, zb, Fb, Kb, gb, labels[0]), panel(i, zr, Fr, Kr, gr, labels[1])])
            for i in pick]
    Image.fromarray(np.vstack([np.hstack(rows[k:k + 2]) for k in range(0, len(rows), 2)])).save(out_path)


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="High-resolution run folder under OUT_DIR, e.g. MPDD_896.")
    p.add_argument("--base", default="MPDD", help="Baseline run folder (default: E0 448 run MPDD).")
    p.add_argument("--dataset", default="MPDD", help="Folder under DATA_DIR (GT masks, images).")
    p.add_argument("--categories", nargs="+",
                   default=["bracket_black", "bracket_white", "bracket_brown"])
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-figure", action="store_true", help="Skip the overlay figures (reads images).")
    p.add_argument("--out", default=None, help="Default: OUT_DIR/<run>/e4_vs_<base>")
    args = p.parse_args()

    from paths import DATA_DIR, OUT_DIR
    base_dir, run_dir = OUT_DIR / args.base, OUT_DIR / args.run
    data_root = DATA_DIR / args.dataset
    out = Path(args.out) if args.out else run_dir / f"e4_vs_{args.base}"
    out.mkdir(parents=True, exist_ok=True)
    labels = (args.base, args.run)
    cats = args.categories

    rows = image_paired(base_dir, run_dir, cats, args.n_boot, args.seed)
    write_csv(out / "image_auroc_paired.csv", rows,
              ["category", "subset", "score", "n_pos", "n_neg", "auroc_base", "auroc_run",
               "delta", "ci_lo", "ci_hi", "p_boot"])
    print(f"image AUROC (%) {args.base} -> {args.run}, all defects; * = paired 95% CI excludes 0")
    for r in rows:
        if r.get("subset") == "all" and "score" in r:
            star = "*" if r["ci_lo"] > 0 or r["ci_hi"] < 0 else " "
            print(f"  {r['category']:14}{r['score']:18}{r['auroc_base']*100:5.1f} -> {r['auroc_run']*100:5.1f}"
                  f" ({r['delta']*100:+5.1f} [{r['ci_lo']*100:+5.1f},{r['ci_hi']*100:+5.1f}]){star}")

    px = pixel_table(base_dir, run_dir, data_root, cats, labels)
    write_csv(out / "pixel_metrics.csv", px, list(px[0]))
    print(f"\npixel metrics (%), maps upsampled to {PIX}x{PIX}")
    for r in px:
        print(f"  {r['category']:14}{r['map']:8}{r['run']:18}AUROC {r['pixel_auroc']*100:5.1f}"
              f"  AP {r['pixel_ap']*100:5.1f}  maxF1 {r['pixel_max_f1']*100:5.1f}")

    pr, cache = probe(base_dir, run_dir, data_root, cats, labels)
    write_csv(out / "raw_map_probe.csv", pr, list(pr[0]))
    print("\nraw-map probe (%)")
    for r in pr:
        print(f"  {r['category']:14}{r['run']:18}top1 {r['auroc_raw_top1']*100:5.1f} | defect removed "
              f"{r['auroc_defect_patches_removed']*100:5.1f} | GT max vs good {r['auroc_gt_max_vs_good_top1']*100:5.1f}"
              f" | touch GT {r['defect_topk_touch_gt']*100:3.0f} | good top-k on bg {r['good_topk_on_background']*100:3.0f}")

    if not args.no_figure:
        for c in cats:
            figure(cache, data_root, c, labels, out / f"top_patches_{c}.png")
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()

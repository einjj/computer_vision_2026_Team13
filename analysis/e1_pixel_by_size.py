"""E1 follow-up: image vs pixel AUROC by defect size, WITHIN each category.

Question: does the gap "pixel AUROC high, image AUROC low" grow as defects get
smaller? Comparing categories (n = 18) mixes size with everything else that
differs between categories, so here the category is held fixed: for each
category and each E1 defect-size bin (within-category quartiles of the defect
area, ``bin_image``), the subset = all good images + the defect images of that
bin, and on that same subset we compute

  image AUROC   g (the paper's image score), and the max / top-1% of the map
  pixel AUROC   all pixels of the subset pooled (as the paper does), plus
  pixel AP and max-F1 (imbalance-sensitive, for contrast)

Maps (28x28, upsampled bilinearly to 256x256 and blurred with sigma 4*256/518,
the paper's sigma 4 at 518 px; GT resized nearest):
  raw    field_class
  paper  mean of reg8mix, reg32mix and their _refined; background patches
         (the paper's colour mask, scripts/zs_combine.py:_colour_fg; images the
         language gate exempts keep all patches) take the image's minimum.
         Same recipe as reproduce_mvtec.sh stage 3, except the 256-px grid
         (sigma scaled accordingly); the all-image pixel AUROC is printed as a
         check against E0.

Summary: per bin, the mean over categories, and per category the change of
the gap (pixel - image) from Q4 (large) to Q1 (small), with a Wilcoxon
signed-rank test over categories.

GT masks and colour masks are cached in <out>/gt/ and <out>/fg/ (the first
run reads the images over the Drive mount).

Usage (repo root, EWHACV_DRIVE set):
    python analysis/e1_pixel_by_size.py --run VisA --dataset VisA
    python analysis/e1_pixel_by_size.py --run MPDD --dataset MPDD
    # -> OUT_DIR/<run>/e1_pixel_by_size/
"""
import argparse
import ast
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e1_defect_size import auroc, load_gate, local_image_path, write_csv  # noqa: E402
from e4_resolution import DEFAULT_MAP, PIX, gt_mask, pixel_metrics, upsample  # noqa: E402

GATE = SimpleNamespace(gate_vocab="objsurf", gate_threshold=0.016)
SIGMA = 4.0 * PIX / 518      # the paper blurs with sigma 4 at 518 px; same blur relative to the image


def load_colour_fg():
    """The paper's colour foreground mask, scripts/zs_combine.py:_colour_fg,
    taken verbatim from the source (importing zs_combine pulls in torchvision)."""
    src = Path(__file__).resolve().parents[1] / "radiology" / "scripts" / "zs_combine.py"
    fn = next(n for n in ast.parse(src.read_text()).body
              if isinstance(n, ast.FunctionDef) and n.name == "_colour_fg")
    ns = {"np": np}
    exec(compile(ast.Module([fn], []), str(src), "exec"), ns)
    return ns["_colour_fg"]


def smooth_up(F, grid):
    return np.stack([gaussian_filter(m, SIGMA) for m in upsample(F, grid)])


def key(p) -> str:
    return "/".join(Path(str(p)).parts[-2:])


def top_mean(F, frac):
    k = max(1, int(np.ceil(frac * F.shape[1])))
    return np.sort(F, 1)[:, -k:].mean(1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", default=None, help="Default: OUT_DIR/<run>/e1_pixel_by_size")
    args = p.parse_args()

    from paths import DATA_DIR, OUT_DIR
    run, data_root = OUT_DIR / args.run, DATA_DIR / args.dataset
    out = Path(args.out) if args.out else run / "e1_pixel_by_size"
    (out / "gt").mkdir(parents=True, exist_ok=True)
    (out / "fg").mkdir(parents=True, exist_ok=True)
    colour_fg = load_colour_fg()
    with open(run / "e1_defect_size" / "per_image.csv") as f:
        e1 = {(r["category"], key(r["path"])): r for r in csv.DictReader(f)}

    rows = []
    for npz in sorted((run / "scores").glob("*.npz")):
        cat = npz.stem
        z = np.load(npz, allow_pickle=False)
        paths = [key(x) for x in z["paths"]]
        grid = tuple(int(v) for v in z["grid"])
        lab = z["labels"].astype(int)
        ex = load_gate(run / "foreground_gate_cache", cat, z["paths"], GATE)
        fcache = out / "fg" / f"{cat}.npz"
        fg = None
        if fcache.is_file():
            c = np.load(fcache, allow_pickle=False)
            if [key(x) for x in c["path"]] == paths:
                fg = c["fg"]
        if fg is None:
            print(f"[{cat}] colour foreground masks ...", flush=True)
            fg = np.stack([colour_fg(str(local_image_path(data_root, cat, str(x))), grid)[0] for x in z["paths"]])
            np.savez_compressed(fcache, path=np.array(paths), fg=fg)
        if ex is not None:
            fg = fg | ex[:, None]
        bins = np.array([int(e1[(cat, x)]["bin_image"]) for x in paths])
        g = np.array([float(e1[(cat, x)]["g"]) for x in paths])

        cache = out / "gt" / f"{cat}.npz"
        gt = None
        if cache.is_file():
            c = np.load(cache, allow_pickle=False)
            if [key(x) for x in c["path"]] == paths:
                gt = np.unpackbits(c["bits"], axis=1)[:, :PIX * PIX].reshape(-1, PIX, PIX).astype(bool)
        if gt is None:
            print(f"[{cat}] reading {len(paths)} GT masks ...", flush=True)
            gt = np.stack([gt_mask(data_root, cat, z, i, PIX) for i in range(len(lab))])
            np.savez_compressed(cache, path=np.array(paths),
                                bits=np.packbits(gt.reshape(len(gt), -1), axis=1))

        raw = z["field_class"].astype(np.float64)
        dfl = np.mean([z[k].astype(np.float64) for k in DEFAULT_MAP], 0)
        paper = np.where(fg, dfl, dfl.min(1, keepdims=True))     # background -> the image's minimum
        maps = {"raw": raw, "paper": paper}
        up = {m: smooth_up(F, grid) for m, F in maps.items()}
        img_scores = {"g": g}
        for m, F in maps.items():
            img_scores[f"{m}_max"] = F.max(1)
            img_scores[f"{m}_k1"] = top_mean(F, 0.01)

        good = lab == 0
        for b in ["all"] + sorted(set(bins[lab == 1])):
            sel = good | ((lab == 1) & ((bins == b) if b != "all" else True))
            pos, neg = sel & (lab == 1), good
            area = np.median(gt[pos].reshape(pos.sum(), -1).mean(1)) if pos.any() else np.nan
            row = dict(category=cat, bin=b if b == "all" else int(b), n_pos=int(pos.sum()), n_neg=int(neg.sum()),
                       median_defect_area=float(area), defect_pixel_share=float(gt[sel].mean()))
            for s, v in img_scores.items():
                row[f"img_{s}"] = auroc(v[pos], v[neg])
            for m, U in up.items():
                au, ap, f1 = pixel_metrics(U[sel], gt[sel])
                row.update({f"px_auroc_{m}": au, f"px_ap_{m}": ap, f"px_f1_{m}": f1})
            rows.append(row)
        print(f"[{cat}] done", flush=True)

    write_csv(out / "by_bin.csv", rows)

    cats = sorted({r["category"] for r in rows})
    R = {(r["category"], str(r["bin"])): r for r in rows}
    blist = ["0", "1", "2", "3", "all"]
    bname = {"0": "Q1(small)", "1": "Q2", "2": "Q3", "3": "Q4(large)", "all": "all"}
    print(f"\n{args.run}: mean over {len(cats)} categories (%). subset = all good images + defect images of the bin")
    cols = [("defect px share", "defect_pixel_share", 100), ("img g", "img_g", 100),
            ("img paper max", "img_paper_max", 100), ("img raw k1", "img_raw_k1", 100),
            ("px AUROC paper", "px_auroc_paper", 100), ("px AUROC raw", "px_auroc_raw", 100),
            ("px AP paper", "px_ap_paper", 100), ("px F1 paper", "px_f1_paper", 100)]
    print(f"{'':11}" + "".join(f"{c:>16}" for c, *_ in cols) + f"{'gap px-g':>12}")
    for b in blist:
        v = {k: np.mean([R[(c, b)][k] for c in cats if (c, b) in R]) for _, k, _ in cols}
        print(f"{bname[b]:11}" + "".join(f"{v[k]*s:16.{3 if 'share' in k else 1}f}" for _, k, s in cols)
              + f"{(v['px_auroc_paper'] - v['img_g'])*100:12.1f}")

    print(f"\n{args.run}: per category, gap = pixel AUROC (paper) - image AUROC (g), Q4 -> Q1")
    d_gap, d_img, d_px = [], [], []
    for c in cats:
        if (c, "0") not in R or (c, "3") not in R:
            continue
        q1, q4 = R[(c, "0")], R[(c, "3")]
        gap = lambda r: r["px_auroc_paper"] - r["img_g"]
        d_gap.append(gap(q1) - gap(q4)); d_img.append(q1["img_g"] - q4["img_g"])
        d_px.append(q1["px_auroc_paper"] - q4["px_auroc_paper"])
        print(f"  {c:14} img g {q4['img_g']*100:5.1f} -> {q1['img_g']*100:5.1f} | "
              f"px {q4['px_auroc_paper']*100:5.1f} -> {q1['px_auroc_paper']*100:5.1f} | "
              f"gap {gap(q4)*100:+5.1f} -> {gap(q1)*100:+5.1f}  "
              f"(all-image px AUROC paper {R[(c, 'all')]['px_auroc_paper']*100:5.1f})")
    for name, d in [("gap", d_gap), ("img g", d_img), ("px paper", d_px)]:
        d = np.array(d)
        pval = wilcoxon(d).pvalue if len(d) >= 5 and np.any(d != 0) else np.nan
        print(f"  Q1 - Q4 {name:9}: mean {d.mean()*100:+5.1f}, {int((d > 0).sum())}/{len(d)} categories > 0, "
              f"Wilcoxon p = {pval:.3f}")
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()

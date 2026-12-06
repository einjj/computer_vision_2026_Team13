"""Manipulation C: shrink the defect's share of the image without touching the defect.

Each test image (defect or good) becomes the "anchor" tile of an n x n mosaic;
the other n*n - 1 tiles are random TRAIN good images of the same category
(zero-shot is kept: they are pixels in the input, never a reference). Every
tile is resized to --tile px (448 = the E0 input), so with --img-size n*tile
each tile is seen at exactly the E0 scale:

  kept       the anchor image, its defect, the patch scale of the defect
  changed    relative defect area (x 1/n^2) and the normal:defect pixel ratio
  control    good-image mosaics are built the same way (anchor = test good),
             so positives and negatives share size, seams and filler source

The anchor's position is random (seeded); manifest.csv records it and the
fillers.

  make   build the MVTec-layout mosaic dataset (test/<type>/<stem>.png,
         ground_truth/<type>/<stem>_mask.png) under --dst
  eval   compare the mosaic run with E0 (single image at 448), paired by image:
           image   AUROC of g and of the paper map's max / top-1%
           pixel   AUROC / AP / max-F1 of the paper map over all mosaic pixels,
                   and over the anchor tile only (same pixels as E0: does the
                   map inside the tile change when context is added?)
           seams   share of tile-boundary patches among the top-1% patches of
                   good mosaics vs their share of all patches (1 = no seam bias)
           noseam  eval_noseam.csv: the same image (map max / top-1%) and pixel
                   metrics with a band of m patches around every internal tile
                   boundary removed (--seam-margins); E0 drops the same anchor
                   pixels, so single / anchor / mosaic stay paired
         Paper map = same recipe as e1_pixel_by_size.py / manip_a_normal_count.py
         (256 px per tile, sigma 4 at 518 px per tile).

Usage (repo root):
    python analysis/manip_c_mosaic.py make --src <MVTec root> --dst /content/mosaic_2x2 \
        --categories carpet grid leather tile wood --n 2
    # run main_zeroshot.py / zs_text_mask.py on --dst with --img-size 896 (notebook)
    python analysis/manip_c_mosaic.py eval --run OUT_DIR/MVTec/E1/mosaic_2x2 \
        --mosaic-root /content/mosaic_2x2 --dataset MVTec --n 2
"""
import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TILE_PIX = 256


# ---------------------------------------------------------------- make
def make(args):
    src, dst = Path(args.src), Path(args.dst)
    rng = np.random.default_rng(args.seed)
    n, T = args.n, args.tile
    rows = []
    for cat in args.categories:
        train = sorted((src / cat / "train" / "good").glob("*.png"))
        if len(train) < n * n - 1:
            raise SystemExit(f"{cat}: only {len(train)} train good images")
        tests = [(t.name, f) for t in sorted((src / cat / "test").iterdir()) if t.is_dir()
                 for f in sorted(t.iterdir()) if f.suffix.lower() in (".png", ".jpg", ".bmp")]
        missing = [str(src / cat / "ground_truth" / t / f"{f.stem}_mask.png") for t, f in tests
                   if t != "good" and not (src / cat / "ground_truth" / t / f"{f.stem}_mask.png").is_file()]
        if missing:
            raise SystemExit(f"{cat}: {len(missing)} GT masks missing (incomplete copy?), e.g. {missing[:3]}")
        load = lambda p, mode="RGB", res=Image.BICUBIC: Image.open(p).convert(mode).resize((T, T), res)

        def build(job):
            typ, f, pos, fillers = job
            canvas = Image.new("RGB", (n * T, n * T))
            mask = Image.new("L", (n * T, n * T))
            k = 0
            for r in range(n):
                for c in range(n):
                    if (r, c) == pos:
                        canvas.paste(load(f), (c * T, r * T))
                        if typ != "good":
                            m = src / cat / "ground_truth" / typ / f"{f.stem}_mask.png"
                            mask.paste(load(m, "L", Image.NEAREST), (c * T, r * T))
                    else:
                        canvas.paste(load(fillers[k]), (c * T, r * T))
                        k += 1
            (dst / cat / "test" / typ).mkdir(parents=True, exist_ok=True)
            canvas.save(dst / cat / "test" / typ / f"{f.stem}.png")
            if typ != "good":
                (dst / cat / "ground_truth" / typ).mkdir(parents=True, exist_ok=True)
                mask.point(lambda v: 255 if v > 127 else 0).save(dst / cat / "ground_truth" / typ / f"{f.stem}_mask.png")

        jobs = []
        for typ, f in tests:
            pos = (int(rng.integers(n)), int(rng.integers(n)))
            fillers = [train[i] for i in rng.choice(len(train), n * n - 1, replace=False)]
            jobs.append((typ, f, pos, fillers))
            rows.append(dict(category=cat, defect_type=typ, stem=f.stem, anchor_row=pos[0], anchor_col=pos[1],
                             **{f"filler{i + 1}": p.name for i, p in enumerate(fillers)}))
        with ThreadPoolExecutor(args.workers) as ex:
            list(ex.map(build, jobs))
        print(f"[{cat}] {len(jobs)} mosaics", flush=True)
    dst.mkdir(parents=True, exist_ok=True)
    with open(dst / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"manifest -> {dst / 'manifest.csv'}")


# ---------------------------------------------------------------- eval
def boot_delta(s0, s1, lab, n_boot, rng):
    """Paired bootstrap of AUROC(s1) - AUROC(s0) over images."""
    from e1_defect_size import auroc
    pos, neg = np.where(lab == 1)[0], np.where(lab == 0)[0]
    d0 = auroc(s0[pos], s0[neg]); d1 = auroc(s1[pos], s1[neg])
    ds = []
    for _ in range(n_boot):
        p, q = rng.choice(pos, len(pos)), rng.choice(neg, len(neg))
        ds.append(auroc(s1[p], s1[q]) - auroc(s0[p], s0[q]))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return d0, d1, lo, hi


def top_mean(F, frac):
    k = max(1, int(np.ceil(frac * F.shape[1])))
    return np.sort(F, 1)[:, -k:].mean(1)


def paper_map(z, fg, gate):
    from e4_resolution import DEFAULT_MAP
    if gate is not None:
        fg = fg | gate[:, None]
    dfl = np.mean([z[k].astype(np.float64) for k in DEFAULT_MAP], 0)
    return np.where(fg, dfl, dfl.min(1, keepdims=True))


def up(F, grid, size, sigma):
    a = F.reshape(-1, *grid).astype(np.float32)
    return np.stack([gaussian_filter(np.asarray(Image.fromarray(m).resize((size, size), Image.BILINEAR)), sigma)
                     for m in a])


def evaluate(args):
    from paths import DATA_DIR, OUT_DIR
    from e1_defect_size import auroc, load_gate
    from e1_pixel_by_size import GATE, SIGMA, key, load_colour_fg
    from e4_resolution import pixel_metrics
    from manip_a_normal_count import FOLDER, load_masks, load_npz

    run, mroot, n = Path(args.run), Path(args.mosaic_root), args.n
    e0 = OUT_DIR / args.dataset / "E0_reproduce"
    data_root = DATA_DIR / FOLDER.get(args.dataset, args.dataset)
    man = {(r["category"], r["defect_type"], r["stem"]): r for r in csv.DictReader(open(run / "manifest.csv"))}
    colour_fg = load_colour_fg()
    rng = np.random.default_rng(0)
    rows, ns_rows = [], []
    for npz in sorted((run / "scores").glob("*.npz")):
        cat = npz.stem
        z1 = load_npz(npz)
        z0 = load_npz(e0 / "scores" / f"{cat}.npz")
        k1 = [key(p) for p in z1["paths"]]
        idx0 = {key(p): i for i, p in enumerate(z0["paths"])}
        order0 = np.array([idx0[k] for k in k1])            # E0 rows in mosaic order
        lab = z1["labels"].astype(int)
        g1 = tuple(int(v) for v in z1["grid"]); g0 = tuple(int(v) for v in z0["grid"])

        # E0 (single image) paper map, cached masks shared with manip A
        gt0, fg0 = load_masks(cat, z0, data_root, OUT_DIR / args.dataset / "E1" / "pixel_by_size", args.workers)
        P0 = paper_map(z0, fg0, load_gate(e0 / "foreground_gate_cache", cat, z0["paths"], GATE))[order0]
        gt0 = gt0[order0]

        # mosaic paper map
        mpaths = [mroot / cat / "test" / Path(str(p)).parts[-2] / Path(str(p)).parts[-1] for p in z1["paths"]]
        with ThreadPoolExecutor(args.workers) as ex:
            fg1 = np.stack(list(ex.map(lambda p: colour_fg(str(p), g1)[0], mpaths)))
        P1 = paper_map(z1, fg1, load_gate(run / "foreground_gate_cache", cat, z1["paths"], GATE))
        S = n * TILE_PIX
        gt1 = np.stack([np.zeros((S, S), bool) if not lab[i] else
                        np.asarray(Image.open(mroot / cat / "ground_truth" / mpaths[i].parts[-2]
                                              / f"{mpaths[i].stem}_mask.png").convert("L")
                                   .resize((S, S), Image.NEAREST)) > 0 for i in range(len(lab))])
        U1 = up(P1, g1, S, SIGMA)
        U0 = up(P0, g0, TILE_PIX, SIGMA)
        pos = [(int(man[(cat, Path(str(p)).parts[-2], Path(str(p)).stem)]["anchor_row"]),
                int(man[(cat, Path(str(p)).parts[-2], Path(str(p)).stem)]["anchor_col"])) for p in z1["paths"]]
        A1 = np.stack([U1[i, r * TILE_PIX:(r + 1) * TILE_PIX, c * TILE_PIX:(c + 1) * TILE_PIX]
                       for i, (r, c) in enumerate(pos)])
        in_anchor = sum(gt1[i, r * TILE_PIX:(r + 1) * TILE_PIX, c * TILE_PIX:(c + 1) * TILE_PIX].sum()
                        for i, (r, c) in enumerate(pos))
        if in_anchor != gt1.sum():
            raise SystemExit(f"{cat}: mosaic GT outside the anchor tile; manifest and mosaics disagree")

        row = dict(category=cat, n_pos=int(lab.sum()), n_neg=int((lab == 0).sum()),
                   defect_px_share_single=float(gt0[lab == 1].mean()), defect_px_share_mosaic=float(gt1[lab == 1].mean()))
        for name, s0, s1 in [("g", z0["global_margin"][order0], z1["global_margin"]),
                             ("map_max", P0.max(1), P1.max(1)),
                             ("map_top1", top_mean(P0, 0.01), top_mean(P1, 0.01))]:
            a0, a1, lo, hi = boot_delta(np.asarray(s0, float), np.asarray(s1, float), lab, args.n_boot, rng)
            row.update({f"img_{name}_single": 100 * a0, f"img_{name}_mosaic": 100 * a1,
                        f"img_{name}_delta": 100 * (a1 - a0), f"img_{name}_ci_lo": 100 * lo, f"img_{name}_ci_hi": 100 * hi})
        for tag, U, G in [("single", U0, gt0), ("mosaic", U1, gt1), ("mosaic_anchor", A1, gt0)]:
            au, ap, f1 = pixel_metrics(U, G)
            row.update({f"px_auroc_{tag}": 100 * au, f"px_ap_{tag}": 100 * ap, f"px_f1_{tag}": 100 * f1})

        # seam bias in good mosaics (patch grid)
        gh, gw = g1
        rr, cc = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
        th, tw = gh // n, gw // n
        seam = (((rr % th == 0) | (rr % th == th - 1)) & (rr > 0) & (rr < gh - 1)) | \
               (((cc % tw == 0) | (cc % tw == tw - 1)) & (cc > 0) & (cc < gw - 1))
        seam = seam.ravel()
        neg = P1[lab == 0]
        k = max(1, int(np.ceil(0.01 * neg.shape[1])))
        top = np.argsort(neg, 1)[:, -k:]
        row["seam_share_all"] = float(seam.mean())
        row["seam_share_top1"] = float(seam[top].mean())
        row["seam_bias"] = row["seam_share_top1"] / row["seam_share_all"]
        rows.append(row)

        # seam-excluded re-evaluation: drop a band of m patches on each side of every
        # internal tile boundary; the single image (E0) drops the same pixels of the
        # anchor tile, so single vs anchor vs mosaic stay paired on identical content
        if g0[0] == th and g0[1] == tw:
            for m in args.seam_margins:
                ns_rows.append(seam_excluded(cat, m, n, lab, pos, P0, P1, U0, U1, A1, gt0, gt1, g1,
                                             args.n_boot, np.random.default_rng(1000 + m)))
        else:
            print(f"[{cat}] E0 grid {g0} != tile grid {(th, tw)}: seam-excluded eval skipped", flush=True)
        print(f"[{cat}] g {row['img_g_single']:.1f} -> {row['img_g_mosaic']:.1f} | max {row['img_map_max_single']:.1f}"
              f" -> {row['img_map_max_mosaic']:.1f} | px AUROC {row['px_auroc_single']:.1f} -> {row['px_auroc_mosaic']:.1f}"
              f" (anchor {row['px_auroc_mosaic_anchor']:.1f}) | seam bias {row['seam_bias']:.2f}", flush=True)

    with open(run / "eval_by_category.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = [k for k in rows[0] if k.endswith(("_single", "_mosaic", "_anchor", "_delta")) or k == "seam_bias"]
    print("\nmean over categories:")
    for k in keys:
        print(f"  {k:28} {np.mean([r[k] for r in rows]):8.2f}")
    print(f"saved to {run / 'eval_by_category.csv'}")

    if ns_rows:
        with open(run / "eval_noseam.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, list(ns_rows[0]))
            w.writeheader()
            w.writerows(ns_rows)
        print("\nseam-excluded (m = band in patches on each side of a tile boundary):")
        print(f"{'category':10}{'m':>3}{'px_lost':>8} | {'img max s/a/mos':>20} | {'px AUROC s/a/mos':>20}"
              f" | {'px AP s/a/mos':>20}")
        for r in ns_rows:
            print(f"{r['category']:10}{r['margin']:3d}{100 * r['defect_px_lost']:7.1f}% | "
                  f"{r['img_map_max_single']:6.1f}{r['img_map_max_anchor']:7.1f}{r['img_map_max_mosaic']:7.1f} | "
                  f"{r['px_auroc_single']:6.1f}{r['px_auroc_anchor']:7.1f}{r['px_auroc_mosaic']:7.1f} | "
                  f"{r['px_ap_single']:6.1f}{r['px_ap_anchor']:7.1f}{r['px_ap_mosaic']:7.1f}")
        print(f"saved to {run / 'eval_noseam.csv'}")


def seam_excluded(cat, m, n, lab, pos, P0, P1, U0, U1, A1, gt0, gt1, g1, n_boot, rng):
    """Metrics with a band of m patches around internal tile boundaries removed.

    single  E0 map, minus the anchor tile's band (same pixels / patches as anchor)
    anchor  mosaic map inside the anchor tile, minus the band
    mosaic  whole mosaic map, minus every internal band (fillers included)
    Image scores are the map max / top-1% over the kept patches.
    """
    from e1_defect_size import auroc
    from e4_resolution import pixel_metrics
    gh, gw = g1
    th, tw = gh // n, gw // n
    S, T = n * TILE_PIX, TILE_PIX

    def band(L, t, k):                    # 1-D: positions within k units of an internal boundary
        x = np.arange(L)
        return ((x % t < k) & (x >= t)) | ((x % t >= t - k) & (x < L - t))

    # patch level (mosaic grid) and the anchor tile's share of it (= E0 grid)
    keep_p = ~(band(gh, th, m)[:, None] | band(gw, tw, m)[None, :])
    keep_tile_p = [keep_p[r * th:(r + 1) * th, c * tw:(c + 1) * tw].ravel() for r, c in pos]
    # pixel level (256 px per tile)
    bw = int(round(m * T / th))
    keep_x = ~(band(S, T, bw)[:, None] | band(S, T, bw)[None, :])
    keep_tile_x = np.stack([keep_x[r * T:(r + 1) * T, c * T:(c + 1) * T] for r, c in pos])

    P1t = P1.reshape(-1, gh, gw)
    PA = np.stack([P1t[i, r * th:(r + 1) * th, c * tw:(c + 1) * tw].ravel() for i, (r, c) in enumerate(pos)])
    imgs = {
        "single": [P0[i][keep_tile_p[i]] for i in range(len(lab))],
        "anchor": [PA[i][keep_tile_p[i]] for i in range(len(lab))],
        "mosaic": [P1[i][keep_p.ravel()] for i in range(len(lab))],
    }
    row = dict(category=cat, margin=m, band_px=bw, kept_share_mosaic=float(keep_x.mean()),
               defect_px_lost=float(1 - gt1[:, keep_x].sum() / max(gt1.sum(), 1)))
    pidx, nidx = np.where(lab == 1)[0], np.where(lab == 0)[0]
    for name, f in [("map_max", np.max), ("map_top1", lambda v: np.sort(v)[-max(1, int(np.ceil(0.01 * len(v)))):].mean())]:
        sc = {t: np.array([f(v) for v in vs]) for t, vs in imgs.items()}
        for t in sc:
            row[f"img_{name}_{t}"] = 100 * auroc(sc[t][pidx], sc[t][nidx])
        ds = []
        for _ in range(n_boot):
            p, q = rng.choice(pidx, len(pidx)), rng.choice(nidx, len(nidx))
            ds.append(auroc(sc["mosaic"][p], sc["mosaic"][q]) - auroc(sc["single"][p], sc["single"][q]))
        row[f"img_{name}_delta"] = row[f"img_{name}_mosaic"] - row[f"img_{name}_single"]
        row[f"img_{name}_ci_lo"], row[f"img_{name}_ci_hi"] = (100 * v for v in np.percentile(ds, [2.5, 97.5]))
    for t, U, G, K in [("single", U0, gt0, keep_tile_x), ("anchor", A1, gt0, keep_tile_x),
                       ("mosaic", U1, gt1, np.broadcast_to(keep_x, gt1.shape))]:
        au, ap, f1 = pixel_metrics(U[K], G[K])
        row.update({f"px_auroc_{t}": 100 * au, f"px_ap_{t}": 100 * ap, f"px_f1_{t}": 100 * f1})
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--src", required=True)
    m.add_argument("--dst", required=True)
    m.add_argument("--categories", nargs="+", required=True)
    m.add_argument("--n", type=int, default=2)
    m.add_argument("--tile", type=int, default=448)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--workers", type=int, default=8)
    e = sub.add_parser("eval")
    e.add_argument("--run", required=True, help="Folder with scores/, foreground_gate_cache/, manifest.csv")
    e.add_argument("--mosaic-root", required=True)
    e.add_argument("--dataset", default="MVTec")
    e.add_argument("--n", type=int, default=2)
    e.add_argument("--n-boot", type=int, default=2000)
    e.add_argument("--workers", type=int, default=8)
    e.add_argument("--seam-margins", type=int, nargs="*", default=[1, 2, 4],
                   help="Seam bands (patches per side) for eval_noseam.csv; empty to skip")
    args = p.parse_args()
    make(args) if args.cmd == "make" else evaluate(args)


if __name__ == "__main__":
    main()

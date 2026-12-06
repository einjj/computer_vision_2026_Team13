"""E1: image AUROC by defect size, for the global score vs anomaly-map scores.

Reads the per-category ``scores/{category}.npz`` written by
``radiology/main_zeroshot.py`` plus the GT masks, and needs no GPU.

For each test image it records
  * defect size: GT area / image area, and GT area / foreground area
  * scores: g = global_margin (the paper's image score), and for every map in
    ``--maps``: max, top-1% mean, and both restricted to foreground patches
Defect images are split into size bins (quantiles of the defect sizes, so
each bin holds about the same number of defect images; thresholds are saved).
Each bin is scored as [defect images in the bin + all good images of the
category], with a stratified bootstrap 95% CI.

Foreground: per image, distance of each pixel's colour from the median border
colour, thresholded with Otsu (MPDD: part in front of a plain green backdrop).

Reading the images is the slow part (minutes to an hour over the Drive mount),
so the image-derived values (defect sizes, foreground patch masks) are cached
in ``<out>/geometry/{category}.npz``. Later runs with other maps, bins or
bootstrap settings only read the score npz files and take seconds.

Usage (from the repo root):
    python analysis/e1_defect_size.py --run MPDD --dataset MPDD
    # -> OUT_DIR/MPDD/e1_defect_size/

Outputs:
    geometry/{category}.npz   cached sizes + foreground patch masks
    per_image.csv      one row per test image: sizes, bins, all scores
    bins.json          bin thresholds and counts per size reference
    auroc_by_bin.csv   AUROC + CI per (category | ALL, size ref, bin, score)
    auroc_by_bin_{ref}.png    the key figure (ALL = categories pooled)
    fg_preview/        a few foreground-mask overlays, to sanity check them
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import rankdata

# 'default' = the four fields the paper's recipe averages (reproduce_mvtec.sh
# --combo), before its background suppression / language gate.
# 'raw' = the plain patch-text margin, no context or region pooling.
DEFAULT_MAPS = ["raw=class",
                "default=class_reg8mix+class_reg32mix"
                "+class_reg8mix_refined+class_reg32mix_refined"]
MAP_SCORES = ["max", "top1", "max_fg", "top1_fg"]
# Paper's final map (needs the language-gate cache): _fg score unless the gate
# exempts the image from background suppression, then the plain score.
GATE_SCORES = ["max_gate", "top1_gate"]
SIZE_REFS = {"image": "defect_img_ratio", "fg": "defect_fg_ratio"}
PATCH = 16           # backbone patch size; masks are compared at the model input size
                     # (grid * PATCH: 448 for the E0 run, 896 for a --img-size 896 run)
GEOMETRY_VERSION = 1


def parse_maps(specs):
    """['raw=class', 'default=a+b'] -> {'raw': ['class'], 'default': ['a', 'b']}"""
    maps = {}
    for s in specs:
        name, _, fields = s.partition("=")
        if not fields:
            raise SystemExit(f"--maps entry '{s}' must look like name=field[+field...]")
        maps[name] = fields.split("+")
    return maps


# --------------------------------------------------------------------------
# GT masks and foreground
# --------------------------------------------------------------------------
def find_mask(data_root: Path, category: str, defect: str, stem: str):
    """Same lookup as radiology/src/data_mvtec.py (MVTec and VisA naming)."""
    gt = data_root / category / "ground_truth" / defect
    for cand in (f"{stem}_mask.png", f"{stem}.png", f"{stem}.bmp"):
        if (gt / cand).is_file():
            return gt / cand
    return None


def local_image_path(data_root: Path, category: str, stored: str) -> Path:
    """npz paths are absolute on the machine that ran the encoding (Colab);
    rebuild them under ``data_root`` from the trailing test/<type>/<file>."""
    parts = Path(stored).parts
    return data_root / category / "test" / parts[-2] / parts[-1]


def otsu_threshold(x: np.ndarray, bins: int = 256) -> float:
    hist, edges = np.histogram(x, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers)
    mu0 = m0 / np.maximum(w0, 1)
    mu1 = (m0[-1] - m0) / np.maximum(w1, 1)
    between = w0 * w1 * (mu0 - mu1) ** 2
    return float(centers[np.argmax(between)])


def colour_foreground(img: np.ndarray, border_frac: float = 0.05) -> np.ndarray:
    """True on pixels whose colour is far from the (median) border colour."""
    h, w, _ = img.shape
    b = max(1, int(round(border_frac * min(h, w))))
    border = np.concatenate([img[:b].reshape(-1, 3), img[-b:].reshape(-1, 3),
                             img[:, :b].reshape(-1, 3), img[:, -b:].reshape(-1, 3)])
    dist = np.linalg.norm(img.astype(np.float32) - np.median(border, 0), axis=2)
    return dist > otsu_threshold(dist)


def patch_mask(pixel_mask: np.ndarray, grid) -> np.ndarray:
    """Pixel foreground -> patch foreground (patch counts if >= 50% fg)."""
    gh, gw = grid
    h, w = pixel_mask.shape
    m = pixel_mask[: h - h % gh, : w - w % gw].astype(np.float32)
    frac = m.reshape(gh, m.shape[0] // gh, gw, m.shape[1] // gw).mean((1, 3))
    return (frac >= 0.5).reshape(-1)


def work_size(z) -> int:
    """The model input size of this run, recovered from the saved patch grid."""
    gh, gw = (int(x) for x in z["grid"])
    if gh != gw:
        raise SystemExit(f"non-square grid {gh}x{gw} is not supported")
    return gh * PATCH


def compute_geometry(z, cat: str, data_root: Path, args, prev_dir: Path) -> dict:
    """Per-image defect sizes and foreground patch masks (reads every image)."""
    grid = tuple(int(x) for x in z["grid"])
    ws = work_size(z)
    labels, dtypes, paths = z["labels"], z["defect_types"], z["paths"]
    keys = ["defect_img_ratio", "defect_fg_ratio", "defect_in_fg", "fg_frac", "fg_ok"]
    out = {k: [] for k in keys}
    out["path"], out["fg_patch"] = [], []
    n_prev = 0
    for i in range(len(labels)):
        img_path = local_image_path(data_root, cat, str(paths[i]))
        img = np.asarray(Image.open(img_path).convert("RGB")
                         .resize((ws, ws), Image.BICUBIC))
        fg = colour_foreground(img, args.border_frac)
        fg_frac = float(fg.mean())
        fg_ok = fg_frac >= args.min_fg
        if not fg_ok:                   # failed mask: fall back to the full image
            fg = np.ones_like(fg)

        if labels[i]:
            mpath = find_mask(data_root, cat, str(dtypes[i]), img_path.stem)
            if mpath is None:
                raise SystemExit(f"No GT mask for {img_path}")
            gt = np.asarray(Image.open(mpath).convert("L")
                            .resize((ws, ws), Image.NEAREST)) > 0
        else:
            gt = np.zeros(fg.shape, bool)
        area = float(gt.sum())

        pfg = patch_mask(fg, grid)
        if not pfg.any():
            pfg[:] = True
        out["path"].append(str(img_path.relative_to(data_root)))
        out["fg_patch"].append(pfg)
        out["defect_img_ratio"].append(area / gt.size)
        out["defect_fg_ratio"].append(area / float(fg.sum()))
        out["defect_in_fg"].append(float((gt & fg).sum()) / area if area else np.nan)
        out["fg_frac"].append(fg_frac)
        out["fg_ok"].append(int(fg_ok))

        if n_prev < args.fg_preview and (labels[i] or n_prev == 0):
            ov = img.copy()
            ov[~fg] = (ov[~fg] * 0.3).astype(np.uint8)
            ov[gt] = [255, 0, 0]
            Image.fromarray(ov).save(prev_dir / f"{cat}_{i:03d}_{dtypes[i]}.png")
            n_prev += 1
    return {k: np.asarray(v) for k, v in out.items()}


def load_geometry(z, cat: str, data_root: Path, args, out_dir: Path) -> dict:
    """Cached geometry for one category, computed on first use."""
    gdir = out_dir / "geometry"
    gdir.mkdir(parents=True, exist_ok=True)
    cache = gdir / f"{cat}.npz"
    settings = np.array([GEOMETRY_VERSION, work_size(z), args.border_frac, args.min_fg])
    expect = [str(local_image_path(data_root, cat, str(p)).relative_to(data_root))
              for p in z["paths"]]
    if cache.is_file() and not args.refresh_geometry:
        g = dict(np.load(cache, allow_pickle=False))
        if (np.array_equal(g.pop("settings"), settings)
                and list(g["path"]) == expect):
            return g
        print(f"[{cat}] geometry cache is stale, recomputing")
    prev_dir = out_dir / "fg_preview"
    prev_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{cat}] reading {len(expect)} images (cached afterwards)")
    g = compute_geometry(z, cat, data_root, args, prev_dir)
    np.savez_compressed(cache, settings=settings, **g)
    return g


# --------------------------------------------------------------------------
# Scores
# --------------------------------------------------------------------------
def map_scores(field: np.ndarray, fg_patch: np.ndarray, top_frac: float) -> dict:
    """(n_img, N) field -> per-image max and top-k mean, all and fg-only."""
    def top(x):
        k = max(1, int(np.ceil(top_frac * x.size)))
        return float(np.sort(x)[-k:].mean())
    out = {s: [] for s in MAP_SCORES}
    for f, m in zip(field, fg_patch):
        out["max"].append(float(f.max()))
        out["top1"].append(top(f))
        out["max_fg"].append(float(f[m].max()))
        out["top1_fg"].append(top(f[m]))
    return out


# --------------------------------------------------------------------------
# AUROC with a stratified bootstrap
# --------------------------------------------------------------------------
def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    r = rankdata(np.concatenate([pos, neg]))
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bootstrap_auroc(strata, n_boot: int, rng, chunk: int = 200):
    """strata: list of (pos_scores, neg_scores), one per category. Resamples
    positives and negatives within each stratum, then computes one AUROC over
    the pooled resample. Returns the array of bootstrap AUROCs."""
    out = []
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        P = np.concatenate([p[rng.integers(0, len(p), (b, len(p)))] for p, _ in strata], 1)
        N = np.concatenate([n[rng.integers(0, len(n), (b, len(n)))] for _, n in strata], 1)
        r = rankdata(np.concatenate([P, N], 1), axis=1)
        n1, n0 = P.shape[1], N.shape[1]
        out.append((r[:, :n1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0))
    return np.concatenate(out)


def zscore_by_good(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Put categories on one scale before pooling: z w.r.t. the good images."""
    g = scores[labels == 0]
    return (scores - g.mean()) / max(g.std(), 1e-12)


# --------------------------------------------------------------------------
def load_gate(gate_dir: Path, cat: str, score_paths, args):
    """Per-image language-gate exemption, as in the paper's recipe
    (reproduce_mvtec.sh: zs_combine.py --text-gate 0.016 --text-vocab objsurf).

    ``glob_<vocab>`` is the object-minus-surface margin of the MAP-pooled
    embedding (cached by scripts/zs_text_mask.py). Images below the threshold
    read as background-free textures and skip background suppression.
    Returns a bool array (True = exempt), or None if no cache for ``cat``.
    """
    path = gate_dir / f"{cat}.npz"
    if not path.is_file():
        return None
    t = np.load(path, allow_pickle=False)
    tail = lambda ps: ["/".join(Path(str(p)).parts[-3:]) for p in ps]
    if tail(t["paths"]) != tail(score_paths):
        raise SystemExit(f"{cat}: gate cache and score npz disagree on image order")
    return t[f"glob_{args.gate_vocab}"] < args.gate_threshold


def collect(args, maps, data_root: Path, scores_dir: Path, out_dir: Path,
            gate_dir):
    rows = []
    categories = args.categories or sorted(p.stem for p in scores_dir.glob("*.npz"))
    if not categories:
        raise SystemExit(f"No npz files in {scores_dir}")
    use_gate = bool(gate_dir) and any((gate_dir / f"{c}.npz").is_file() for c in categories)
    if gate_dir and not use_gate:
        print(f"[warn] no language-gate cache in {gate_dir}; skipping *_gate scores")
    for cat in categories:
        z = np.load(scores_dir / f"{cat}.npz", allow_pickle=False)
        avail = sorted(k[len("field_"):] for k in z.files if k.startswith("field_"))
        missing = sorted({f for fs in maps.values() for f in fs} - set(avail))
        if missing:
            raise SystemExit(f"{cat}: fields {missing} not in npz. Available: {avail}")
        labels, dtypes = z["labels"], z["defect_types"]
        print(f"[{cat}] {len(labels)} images ({int(labels.sum())} defective)")
        geo = load_geometry(z, cat, data_root, args, out_dir)

        exempt = load_gate(gate_dir, cat, z["paths"], args) if gate_dir else None
        if (exempt is not None) != use_gate:
            raise SystemExit(f"{cat}: language-gate cache missing in {gate_dir}, "
                             f"but other categories have one. Pass --no-gate to skip it.")

        scores = {"g": z["global_margin"].astype(float)}
        for name, fields in maps.items():
            field = np.mean([z[f"field_{f}"] for f in fields], 0)       # (n_img, N)
            ms = {s: np.asarray(v) for s, v in
                  map_scores(field, geo["fg_patch"], args.top_frac).items()}
            if use_gate:
                # The paper's final map: background suppressed, except on images
                # the language gate calls background-free (see load_gate).
                ms["max_gate"] = np.where(exempt, ms["max"], ms["max_fg"])
                ms["top1_gate"] = np.where(exempt, ms["top1"], ms["top1_fg"])
            for s, v in ms.items():
                scores[f"{name}_{s}"] = v

        for i in range(len(labels)):
            row = dict(category=cat, path=str(geo["path"][i]),
                       defect_type=str(dtypes[i]), label=int(labels[i]))
            for k in ["defect_img_ratio", "defect_fg_ratio", "defect_in_fg", "fg_frac"]:
                row[k] = float(geo[k][i])
            row["fg_ok"] = int(geo["fg_ok"][i])
            row["gate_exempt"] = int(exempt[i]) if use_gate else -1
            row.update({s: float(v[i]) for s, v in scores.items()})
            rows.append(row)
    kinds = MAP_SCORES + (GATE_SCORES if use_gate else [])
    return rows, ["g"] + [f"{m}_{s}" for m in maps for s in kinds]


def assign_bins(rows, n_bins: int, scope: str):
    """Quantile thresholds over defect images. ``scope='category'`` (default)
    bins within each category, so bins are not just a proxy for the category;
    'global' uses one set of thresholds for all categories, so a bin means the
    same absolute size everywhere. Returns the thresholds."""
    thresholds = {}
    for ref, col in SIZE_REFS.items():
        groups = ({"ALL": [r for r in rows if r["label"]]} if scope == "global" else
                  {c: [r for r in rows if r["label"] and r["category"] == c]
                   for c in sorted({r["category"] for r in rows})})
        thresholds[ref] = {}
        for key, defect_rows in groups.items():
            vals = np.array([r[col] for r in defect_rows])
            edges = np.quantile(vals, np.linspace(0, 1, n_bins + 1)[1:-1])
            thresholds[ref][key] = edges.tolist()
            for r in defect_rows:
                r[f"bin_{ref}"] = int(np.searchsorted(edges, r[col], side="right"))
        for r in rows:
            if not r["label"]:
                r[f"bin_{ref}"] = -1
    return thresholds


def evaluate(rows, score_names, n_bins: int, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    cats = sorted({r["category"] for r in rows})
    out = []
    # Raw scores per category, and good-image z-scores for the pooled ALL row.
    data = {}
    for c in cats:
        rc = [r for r in rows if r["category"] == c]
        lab = np.array([r["label"] for r in rc])
        raw = {s: np.array([r[s] for r in rc]) for s in score_names}
        data[c] = dict(rows=rc, label=lab, raw=raw,
                       z={s: zscore_by_good(v, lab) for s, v in raw.items()})

    def row(cat, ref, b, s, pos, neg, strata):
        boots = bootstrap_auroc(strata, n_boot, rng)
        return dict(category=cat, size_ref=ref, bin=b, score=s, auroc=auroc(pos, neg),
                    ci_lo=float(np.percentile(boots, 2.5)),
                    ci_hi=float(np.percentile(boots, 97.5)),
                    n_pos=len(pos), n_neg=len(neg))

    for ref in SIZE_REFS:
        for b in list(range(n_bins)) + ["all"]:
            for s in score_names:
                strata = []
                for c in cats:
                    d = data[c]
                    bins = np.array([r[f"bin_{ref}"] for r in d["rows"]])
                    sel = (d["label"] == 1) & ((bins == b) if b != "all" else True)
                    pos, neg = d["raw"][s][sel], d["raw"][s][d["label"] == 0]
                    if len(pos) and len(neg):
                        strata.append((d["z"][s][sel], d["z"][s][d["label"] == 0]))
                        out.append(row(c, ref, b, s, pos, neg, [(pos, neg)]))
                if strata:
                    P = np.concatenate([p for p, _ in strata])
                    N = np.concatenate([n for _, n in strata])
                    out.append(row("ALL", ref, b, s, P, N, strata))
    return out


def plot(results, thresholds, maps, n_bins: int, out_dir: Path, scope: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    have = {x["score"] for x in results}
    lines = ["g"] + [f"{m}_{s}" for m in maps for s in ("top1", "top1_gate")
                     if f"{m}_{s}" in have]
    labels = {"g": "μ(g) (global)"}
    labels.update({f"{m}_top1": f"{m} map, top-1%" for m in maps})
    labels.update({f"{m}_top1_gate": f"{m} map + fg/gate (paper), top-1%" for m in maps})
    for ref in SIZE_REFS:
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        xs = np.arange(n_bins)
        for k, s in enumerate(lines):
            r = sorted((x for x in results if x["category"] == "ALL" and x["size_ref"] == ref
                        and x["score"] == s and x["bin"] != "all"), key=lambda x: x["bin"])
            if not r:
                continue
            y = np.array([x["auroc"] for x in r])
            lo = y - np.array([x["ci_lo"] for x in r])
            hi = np.array([x["ci_hi"] for x in r]) - y
            ax.errorbar(xs + (k - (len(lines) - 1) / 2) * 0.07, y, yerr=[lo, hi],
                        marker="o", capsize=3, label=labels[s])
        if scope == "global":
            e = [f"{t*100:.2g}%" for t in thresholds[ref]["ALL"]]
            names = ([f"Q1\n<{e[0]}"]
                     + [f"Q{i+1}\n{e[i-1]}–{e[i]}" for i in range(1, n_bins - 1)]
                     + [f"Q{n_bins}\n≥{e[-1]}"])
            xlabel = "defect size bin, thresholds over all categories"
        else:
            names = [f"Q{i+1}" for i in range(n_bins)]
            names[0] += "\n(smallest)"
            names[-1] += "\n(largest)"
            xlabel = "defect size quartile within each category"
        ax.set_xticks(xs, names)
        ax.axhline(0.5, color="grey", lw=0.8, ls=":")
        ax.set_xlabel(f"{xlabel} (GT area / {'image' if ref == 'image' else 'foreground'})")
        ax.set_ylabel("image AUROC (categories pooled, 95% CI)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"auroc_by_bin_{ref}.png", dpi=150)
        plt.close(fig)


def write_csv(path: Path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True,
                   help="Run folder under OUT_DIR (the main_zeroshot --output-dir), "
                        "or an absolute path to it.")
    p.add_argument("--dataset", required=True, help="Folder under DATA_DIR, e.g. MPDD.")
    p.add_argument("--categories", nargs="+", default=None,
                   help="Default: every scores/*.npz in the run.")
    p.add_argument("--maps", nargs="+", default=DEFAULT_MAPS,
                   help="Anomaly maps to score, each name=field[+field...] using the "
                        "npz field_<name> arrays; several fields are averaged.")
    p.add_argument("--n-bins", type=int, default=4)
    p.add_argument("--bin-scope", default="category", choices=["category", "global"])
    p.add_argument("--top-frac", type=float, default=0.01)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--border-frac", type=float, default=0.05,
                   help="Border strip (fraction of side) that defines the background colour.")
    p.add_argument("--min-fg", type=float, default=0.005,
                   help="Foreground below this image fraction counts as a failed mask.")
    p.add_argument("--fg-preview", type=int, default=3,
                   help="Foreground overlays saved per category (when reading images).")
    p.add_argument("--gate-cache", default=None,
                   help="Language-gate cache dir (zs_text_mask.py output). Default: "
                        "<run>/foreground_gate_cache if present.")
    p.add_argument("--no-gate", action="store_true", help="Skip the *_gate scores.")
    p.add_argument("--gate-threshold", type=float, default=0.016,
                   help="Paper's --text-gate value.")
    p.add_argument("--gate-vocab", default="objsurf", help="Paper's --text-vocab value.")
    p.add_argument("--refresh-geometry", action="store_true",
                   help="Re-read the images even if a geometry cache exists.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="Default: <run>/e1_defect_size")
    args = p.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from paths import DATA_DIR, OUT_DIR

    maps = parse_maps(args.maps)
    run_dir = Path(args.run) if os.path.isabs(args.run) else OUT_DIR / args.run
    data_root = DATA_DIR / args.dataset
    out_dir = Path(args.out) if args.out else run_dir / "e1_defect_size"
    out_dir.mkdir(parents=True, exist_ok=True)

    gate_dir = (None if args.no_gate else
                Path(args.gate_cache) if args.gate_cache else run_dir / "foreground_gate_cache")
    rows, score_names = collect(args, maps, data_root, run_dir / "scores", out_dir,
                                gate_dir)
    thresholds = assign_bins(rows, args.n_bins, args.bin_scope)
    write_csv(out_dir / "per_image.csv", rows)

    counts = {ref: {c: np.bincount([r[f"bin_{ref}"] for r in rows
                                    if r["label"] and (c == "ALL" or r["category"] == c)],
                                   minlength=args.n_bins).tolist()
                    for c in ["ALL"] + sorted({r["category"] for r in rows})}
              for ref in SIZE_REFS}
    n_fail = sum(1 for r in rows if not r["fg_ok"])
    with open(out_dir / "bins.json", "w") as f:
        json.dump({"n_bins": args.n_bins, "scope": args.bin_scope,
                   "thresholds": thresholds,
                   "defect_counts_per_bin": counts,
                   "maps": maps, "top_frac": args.top_frac,
                   "gate": (None if not any(r["gate_exempt"] >= 0 for r in rows) else
                            {"cache": str(gate_dir), "threshold": args.gate_threshold,
                             "vocab": args.gate_vocab,
                             "exempt_images": sum(r["gate_exempt"] == 1 for r in rows)}),
                   "n_boot": args.n_boot, "seed": args.seed,
                   "fg_failed_images": n_fail}, f, indent=2)

    results = evaluate(rows, score_names, args.n_bins, args.n_boot, args.seed)
    write_csv(out_dir / "auroc_by_bin.csv", results)
    plot(results, thresholds, maps, args.n_bins, out_dir, args.bin_scope)

    # Console summary: pooled ALL, image-area bins, g vs every map's top-1%.
    show = ["g"] + [f"{m}_{s}" for m in maps for s in ("top1", "top1_gate")
                    if f"{m}_{s}" in score_names]
    for ref in SIZE_REFS:
        print(f"\nALL categories pooled, size ref = {ref}, bins = {args.bin_scope} quantiles")
        print(f"{'bin':>4} " + " ".join(f"{s:>20}" for s in show))
        for b in list(range(args.n_bins)) + ["all"]:
            cells = []
            for s in show:
                m = next((x for x in results if x["category"] == "ALL" and x["size_ref"] == ref
                          and x["bin"] == b and x["score"] == s), None)
                cells.append(f"{m['auroc']:.3f} [{m['ci_lo']:.2f},{m['ci_hi']:.2f}]"
                             if m else "-")
            print(f"{str(b):>4} " + " ".join(f"{c:>20}" for c in cells))
    if n_fail:
        print(f"\n[warn] foreground mask failed on {n_fail} images (used the full image).")
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()

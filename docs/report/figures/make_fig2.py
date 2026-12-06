"""Figure 2 of the report: mosaic construction and example anomaly maps.

For two categories without a context effect (pixel AUROC of the anchor tile within ~1 pp of the
single image) and with the same language-gate decision in single and mosaic runs (MPDD
bracket_black: never exempt; MVTec AD cable: always exempt; screw was not used because the
mosaic flips its gate from 2% to 100% exempt),
one defective test image is shown as
    single image + GT | its paper anomaly map | 2x2 mosaic + GT | the mosaic's paper map
with the share of normal test images whose image score g is above it, single vs. mosaic.

Example selection (fixed rule, applied per category): among defective images whose defect
area is at least the category median (so the defect is visible at print size), the one whose
increase in that share is the median of the candidates (a typical case, not the largest).

Reads (read only): OUT_DIR/{MPDD,MVTec}/E0_reproduce, the mosaic runs under OUT_DIR/.../E1/,
DATA_DIR for the single images, and the local mosaic images (MOSAIC_ROOT below).
Writes fig2_mosaic.pdf / .png next to this script.

Usage (repo root, EWHACV_DRIVE set): python docs/report/figures/make_fig2.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "analysis"))
from paths import DATA_DIR, OUT_DIR  # noqa: E402
from e1_defect_size import load_gate  # noqa: E402
from e1_pixel_by_size import GATE, SIGMA, key, load_colour_fg  # noqa: E402
from manip_a_normal_count import FOLDER, load_masks, load_npz  # noqa: E402
from manip_c_mosaic import TILE_PIX, paper_map, up  # noqa: E402

LOCAL = Path.home() / "ewhacv_dev/data_local/mosaic"
EXAMPLES = [  # dataset, category, mosaic run (Drive), local mosaic images
    ("MPDD", "bracket_black", OUT_DIR / "MPDD/E1/mosaic_2x2", LOCAL / "mosaic_mpdd"),
    ("MVTec", "cable", OUT_DIR / "MVTec/E1/mosaic_2x2_objects", LOCAL / "mosaic_mvtec_obj"),
]
NAME = {"MPDD": "MPDD", "MVTec": "MVTec AD"}
GT_COLOR, TILE_COLOR = "#00e5ff", "#ffffff"


def manifest(run):
    import csv
    return {(r["category"], r["defect_type"], r["stem"]): r for r in csv.DictReader(open(run / "manifest.csv"))}


def share_above(g, lab, i):
    return float(np.mean(g[lab == 0] > g[i]))


def example(ds, cat, run, mroot):
    e0 = OUT_DIR / ds / "E0_reproduce"
    data_root = DATA_DIR / FOLDER.get(ds, ds)
    z0, z1 = load_npz(e0 / "scores" / f"{cat}.npz"), load_npz(run / "scores" / f"{cat}.npz")
    k0 = [key(p) for p in z0["paths"]]; k1 = [key(p) for p in z1["paths"]]
    assert sorted(k0) == sorted(k1)
    lab0, lab1 = z0["labels"].astype(int), z1["labels"].astype(int)
    g0, g1 = z0["global_margin"].astype(float), z1["global_margin"].astype(float)
    gt0, fg0 = load_masks(cat, z0, data_root, OUT_DIR / ds / "E1" / "pixel_by_size", 4)
    area = gt0.reshape(len(gt0), -1).mean(1)

    idx1 = {k: j for j, k in enumerate(k1)}
    cand = [i for i in np.where(lab0 == 1)[0] if area[i] >= np.median(area[lab0 == 1])]
    gain = {i: share_above(g1, lab1, idx1[k0[i]]) - share_above(g0, lab0, i) for i in cand}
    med = np.median(list(gain.values()))
    i = min(gain, key=lambda c: (abs(gain[c] - med), c)); j = idx1[k0[i]]
    s0, s1 = share_above(g0, lab0, i), share_above(g1, lab1, j)

    # single image: paper map (same recipe as the evaluation), image, GT
    P0 = paper_map(z0, fg0, load_gate(e0 / "foreground_gate_cache", cat, z0["paths"], GATE))[i:i + 1]
    U0 = up(P0, tuple(int(v) for v in z0["grid"]), TILE_PIX, SIGMA)[0]
    dtype, fname = k0[i].split("/")
    img0 = Image.open(data_root / cat / "test" / dtype / fname).convert("RGB").resize((TILE_PIX, TILE_PIX))
    G0 = gt0[i]

    # mosaic: paper map with its own colour foreground and gate
    grid1 = tuple(int(v) for v in z1["grid"])
    mpath = mroot / cat / "test" / dtype / fname
    fg1 = load_colour_fg()(str(mpath), grid1)[0][None]
    gate1 = load_gate(run / "foreground_gate_cache", cat, z1["paths"], GATE)
    P1 = paper_map({k: z1[k][j:j + 1] for k in z1 if k.startswith("field_")}, fg1,
                   None if gate1 is None else gate1[j:j + 1])
    S = 2 * TILE_PIX
    U1 = up(P1, grid1, S, SIGMA)[0]
    img1 = Image.open(mpath).convert("RGB").resize((S, S))
    stem = Path(fname).stem
    G1 = np.asarray(Image.open(mroot / cat / "ground_truth" / dtype / f"{stem}_mask.png").convert("L")
                    .resize((S, S), Image.NEAREST)) > 0
    m = manifest(run)[(cat, dtype, stem)]
    tile = (int(m["anchor_row"]), int(m["anchor_col"]))
    print(f"{ds}/{cat}: {k0[i]} area {100 * area[i]:.2f}% | normals above g: {100 * s0:.0f}% -> {100 * s1:.0f}%"
          f" | candidates {len(cand)}")
    return dict(ds=ds, cat=cat, img0=img0, U0=U0, G0=G0, img1=img1, U1=U1, G1=G1, tile=tile, s0=s0, s1=s1)


def show(ax, img=None, heat=None, gt=None, tile=None):
    if img is not None:
        ax.imshow(img)
    if heat is not None:
        # contrast inside the scored region: the paper map sets suppressed background to the
        # image minimum, so stretch between the median of the remaining pixels and the 99.9th pct
        vals = heat[heat > heat.min() + 1e-9]
        lo = np.percentile(vals if vals.size else heat, 50); hi = np.percentile(heat, 99.9)
        ax.imshow(np.clip((heat - lo) / (hi - lo + 1e-12), 0, 1), cmap="inferno", vmin=0, vmax=1)
    if gt is not None and gt.any():
        ax.contour(gt, levels=[0.5], colors=GT_COLOR, linewidths=0.7)
    if tile is not None:
        r, c = tile
        ax.add_patch(plt.Rectangle((c * TILE_PIX - 0.5, r * TILE_PIX - 0.5), TILE_PIX, TILE_PIX,
                                   fill=False, ec=TILE_COLOR, lw=1.0, ls="--"))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 8, "pdf.fonttype": 42, "mathtext.fontset": "stix"})
    ex = [example(*e) for e in EXAMPLES]
    cols = ["Single image", "Anomaly map", r"$2\times2$ mosaic", "Anomaly map"]
    fig, axes = plt.subplots(len(ex), 4, figsize=(6.875, 1.95 * len(ex)))
    for r, e in enumerate(ex):
        show(axes[r, 0], img=e["img0"], gt=e["G0"])
        show(axes[r, 1], heat=e["U0"], gt=e["G0"])
        show(axes[r, 2], img=e["img1"], gt=e["G1"], tile=e["tile"])
        show(axes[r, 3], heat=e["U1"], gt=e["G1"], tile=e["tile"])
        axes[r, 0].set_ylabel(f"{NAME[e['ds']]}\n{e['cat']}", fontsize=8)
        axes[r, 1].set_xlabel(f"normal images above: {100 * e['s0']:.0f}%", fontsize=7)
        axes[r, 3].set_xlabel(f"normal images above: {100 * e['s1']:.0f}%", fontsize=7)
    for c, t in enumerate(cols):
        axes[0, c].set_title(t, fontsize=8)
    fig.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.6)
    fig.savefig(HERE / "fig2_mosaic.pdf")
    fig.savefig(HERE / "fig2_mosaic.png", dpi=300)


if __name__ == "__main__":
    main()

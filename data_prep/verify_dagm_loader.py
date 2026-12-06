"""Load every DAGM test image and mask through RADIOlogy's unmodified MVTecAD
loader and cross-check against manifest.csv.

Usage: python -I verify_dagm_loader.py <radiology_dir> <dataset_root> <manifest.csv> <out.json>
"""
import csv
import json
import os
import sys

import numpy as np
from PIL import Image


def main(radiology_dir, root, manifest_path, out_path):
    sys.path.insert(0, radiology_dir)
    from src.data_mvtec import DAGM_CLASS_NAMES, MVTecAD

    man = {}
    with open(manifest_path) as f:
        for r in csv.DictReader(f):
            man[os.path.normpath(os.path.join(root, r["dst_image"]))] = r
    res, ok_all, seen = {}, True, set()
    for cat in DAGM_CLASS_NAMES:
        ds = MVTecAD(root, cat, train=False, require_masks=True)
        errs, n = [], dict(good=0, bad=0, masks_loaded=0)
        for i, s in enumerate(ds.samples):
            item = ds[i]
            p = os.path.normpath(s["path"])
            seen.add(p)
            r = man.get(p)
            if r is None:
                errs.append(f"not in manifest: {p}")
                continue
            if item["label"] != int(r["label"]):
                errs.append(f"label mismatch {p}")
            if tuple(item["image"].shape) != (3, 448, 448):
                errs.append(f"tensor shape {tuple(item['image'].shape)} {p}")
            if item["orig_size"] != (int(r["width"]), int(r["height"])):
                errs.append(f"orig_size {item['orig_size']} {p}")
            m = ds.load_mask(i)
            if m.shape != (int(r["height"]), int(r["width"])):
                errs.append(f"mask shape {m.shape} {p}")
            if s["label"] == 1:
                n["bad"] += 1
                exp = os.path.normpath(os.path.join(root, r["dst_mask"]))
                if os.path.normpath(s["mask_path"]) != exp:
                    errs.append(f"mask pairing {s['mask_path']} != {exp}")
                if int(m.sum()) != int(r["mask_area"]) or m.sum() == 0:
                    errs.append(f"mask area {int(m.sum())} vs {r['mask_area']} {p}")
                n["masks_loaded"] += 1
            else:
                n["good"] += 1
                if m.any():
                    errs.append(f"good with nonzero mask {p}")
        res[cat] = dict(len=len(ds), **n, errors=errs[:20], n_errors=len(errs))
        ok_all &= not errs
        print(cat, res[cat]["len"], n, "errors", len(errs), flush=True)
    missing = set(man) - seen
    if missing:
        ok_all = False
    out = dict(per_class=res, total=sum(v["len"] for v in res.values()),
               manifest_rows=len(man), manifest_rows_not_loaded=len(missing), all_ok=ok_all)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print("TOTAL", out["total"], "manifest", len(man), "unloaded", len(missing), "ALL_OK", ok_all)


if __name__ == "__main__":
    main(*sys.argv[1:5])

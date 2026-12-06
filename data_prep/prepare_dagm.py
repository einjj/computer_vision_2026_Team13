"""Convert the official DAGM 2007 (Zenodo 10.5281/zenodo.12750201) Test split
into the MVTec layout read by RADIOlogy's MVTecAD loader (same as datasets/VisA):

    <dst>/ClassN/test/good/<orig name>
    <dst>/ClassN/test/bad/<orig name>
    <dst>/ClassN/ground_truth/bad/<image stem>.png

Only members under ClassN/Test/ are read. Train members are never extracted
(only their central-directory CRC32 is read, to check that no Test image is
duplicated in Train). Image and mask bytes are copied verbatim from the ZIP:
no decoding/re-encoding, resize, RGB conversion or mask binarisation.
Classification and image-mask pairing come solely from Test/Label/Labels.txt.

Usage: python -I prepare_dagm.py <zip_dir> <dst_dataset_dir> <meta_dir>
"""
import csv
import hashlib
import json
import os
import sys
import zipfile

import numpy as np
from PIL import Image

PNG_SIG = b"\x89PNG\r\n\x1a\n"
ZENODO_MD5 = {  # from https://zenodo.org/api/records/12750201
    "Class1": "9ed7f0480aea9bd0a83b429a17e3e750",
    "Class2": "024f1f6c6d11d72ee12f19dcc98aa3d8",
    "Class3": "57a337e93e38c71e01d15770e252f46d",
    "Class4": "d6852ae3667db59e6a4d586d98633540",
    "Class5": "463a932d87a5c0e02ee10cdb3265c318",
    "Class6": "40ba70f232fe1cb891a46c1b77dc4940",
    "Class7": "67571381c8aa5f82d5180e6e8838f735",
    "Class8": "d02a892a8b6180893c8ea018848606cb",
    "Class9": "083d8da49d46614202a332f9e9dd1bca",
    "Class10": "2743ebc79cb91551b51599a67f0e7528",
}
CLASSES = [f"Class{i}" for i in range(1, 11)]  # == RADIOlogy DAGM_CLASS_NAMES


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_labels(text):
    lines = [l for l in text.splitlines() if l.strip()]
    header, rows = lines[0].strip(), []
    for l in lines[1:]:
        p = l.rstrip("\r\n").split("\t")
        p = [x.strip() for x in p]
        p = [x for x in p if x != ""] if len(p) > 5 else p
        if len(p) < 5:
            raise ValueError(f"bad Labels.txt row: {l!r}")
        rows.append(dict(id=p[0], label=int(p[1]), image=p[2], col4=p[3], mask=p[4]))
    return header, rows


def main(zip_dir, dst, meta):
    if os.path.exists(dst):
        raise SystemExit(f"{dst} already exists; refusing to overwrite")
    os.makedirs(meta, exist_ok=True)
    os.makedirs(os.path.join(meta, "official_test_labels"), exist_ok=True)
    manifest, summary, problems = [], {}, []

    for cls in CLASSES:
        zp = os.path.join(zip_dir, f"{cls}.zip")
        md5 = file_md5(zp)
        if md5 != ZENODO_MD5[cls]:
            raise SystemExit(f"{cls}: MD5 mismatch {md5} != {ZENODO_MD5[cls]}")
        z = zipfile.ZipFile(zp)
        infos = {i.filename: i for i in z.infolist()}
        tpre, lpre = f"{cls}/Test/", f"{cls}/Test/Label/"
        test_imgs = {n[len(tpre):] for n in infos
                     if n.startswith(tpre) and "/" not in n[len(tpre):]
                     and n.upper().endswith(".PNG")}
        test_masks = {n[len(lpre):] for n in infos
                      if n.startswith(lpre) and n.upper().endswith(".PNG")}
        train_crc = {(i.CRC, i.file_size) for n, i in infos.items()
                     if n.startswith(f"{cls}/Train/") and n.upper().endswith(".PNG")}
        n_train_imgs = sum(1 for n in infos if n.startswith(f"{cls}/Train/")
                           and "/" not in n[len(cls) + 7:] and n.upper().endswith(".PNG"))

        raw_labels = z.read(lpre + "Labels.txt")
        with open(os.path.join(meta, "official_test_labels", f"{cls}_Test_Labels.txt"), "wb") as f:
            f.write(raw_labels)
        header, rows = parse_labels(raw_labels.decode("ascii"))
        if int(header) != 1:
            problems.append(f"{cls}: Labels.txt header {header!r}")
        if len(rows) != len(test_imgs):
            problems.append(f"{cls}: {len(rows)} label rows vs {len(test_imgs)} Test PNGs")
        listed = {r["image"] for r in rows}
        if listed != test_imgs:
            problems.append(f"{cls}: Labels.txt images != Test PNGs "
                            f"(missing {sorted(test_imgs - listed)[:5]}, extra {sorted(listed - test_imgs)[:5]})")
        listed_masks = {r["mask"] for r in rows if r["label"] == 1}
        if listed_masks != test_masks:
            problems.append(f"{cls}: listed masks != Test/Label PNGs "
                            f"(unlisted {sorted(test_masks - listed_masks)[:5]}, absent {sorted(listed_masks - test_masks)[:5]})")

        cnt = dict(good=0, bad=0, mask=0)
        sizes, mask_vals = set(), set()
        for r in rows:
            if r["label"] not in (0, 1):
                problems.append(f"{cls}/{r['image']}: label {r['label']}")
                continue
            if r["label"] == 0 and r["mask"] != "0":
                problems.append(f"{cls}/{r['image']}: normal but mask {r['mask']}")
            sub = "bad" if r["label"] == 1 else "good"
            info = infos[tpre + r["image"]]
            data = z.read(info)  # CRC-checked by zipfile
            if not data.startswith(PNG_SIG):
                problems.append(f"{cls}/{r['image']}: not PNG")
            if (info.CRC, info.file_size) in train_crc:
                problems.append(f"{cls}/{r['image']}: identical bytes found in Train")
            out = os.path.join(dst, cls, "test", sub, r["image"])
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, "wb") as f:
                f.write(data)
            with Image.open(out) as im:
                im.load()
                isize, imode = im.size, im.mode
            sizes.add((isize, imode))
            rec = dict(category=cls, id=r["id"], label=r["label"], split_dir=sub,
                       src_image=tpre + r["image"],
                       dst_image=f"{cls}/test/{sub}/{r['image']}",
                       image_sha256=hashlib.sha256(data).hexdigest(),
                       width=isize[0], height=isize[1], mode=imode,
                       src_mask="", dst_mask="", mask_sha256="", mask_values="", mask_area=0)
            cnt[sub] += 1
            if r["label"] == 1:
                mdata = z.read(infos[lpre + r["mask"]])
                if not mdata.startswith(PNG_SIG):
                    problems.append(f"{cls}/{r['mask']}: mask not PNG")
                stem = os.path.splitext(r["image"])[0]
                mout = os.path.join(dst, cls, "ground_truth", "bad", f"{stem}.png")
                os.makedirs(os.path.dirname(mout), exist_ok=True)
                with open(mout, "wb") as f:
                    f.write(mdata)
                with Image.open(mout) as m:
                    m.load()
                    arr = np.array(m)
                    msize, mmode = m.size, m.mode
                if msize != isize:
                    problems.append(f"{cls}/{r['mask']}: size {msize} != image {isize}")
                vals = sorted(int(v) for v in np.unique(arr))
                mask_vals.update(vals)
                if not (arr > 0).any():
                    problems.append(f"{cls}/{r['mask']}: empty mask")
                rec.update(src_mask=lpre + r["mask"], dst_mask=f"{cls}/ground_truth/bad/{stem}.png",
                           mask_sha256=hashlib.sha256(mdata).hexdigest(),
                           mask_values=" ".join(map(str, vals)), mask_area=int((arr > 0).sum()),
                           mask_mode=mmode)
                cnt["mask"] += 1
            manifest.append(rec)

        summary[cls] = dict(zip_md5=md5, zip_md5_ok=True, test_images=cnt["good"] + cnt["bad"],
                            good=cnt["good"], bad=cnt["bad"], masks=cnt["mask"],
                            train_images_in_zip_not_extracted=n_train_imgs,
                            image_size_mode=sorted(f"{w}x{h} {m}" for (w, h), m in sizes),
                            mask_pixel_values=sorted(mask_vals))
        print(cls, summary[cls], flush=True)

    keys = ["category", "id", "label", "split_dir", "src_image", "dst_image", "image_sha256",
            "width", "height", "mode", "src_mask", "dst_mask", "mask_sha256", "mask_mode",
            "mask_values", "mask_area"]
    with open(os.path.join(meta, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in manifest:
            w.writerow({k: r.get(k, "") for k in keys})
    tot = {k: sum(v[k] for v in summary.values()) for k in ("test_images", "good", "bad", "masks")}
    with open(os.path.join(meta, "conversion_summary.json"), "w") as f:
        json.dump(dict(per_class=summary, total=tot, problems=problems), f, indent=1)
    print("TOTAL", tot)
    print("PROBLEMS", len(problems))
    for p in problems:
        print("  ", p)


if __name__ == "__main__":
    main(*sys.argv[1:4])

"""Merge per-dataset (and per-radius) s7_gt_sensitivity.py outputs into one s7a_by_category.csv.

s7_gt_sensitivity.py is run once per dataset (and, for the patch-scale radii, once per radius),
each into its own --out folder. This concatenates their s7a_by_category.csv files row by row
(header once, rows in the order of the given folders) without changing any value. Each part keeps
its own baseline rows, so a patch-scale merge holds one baseline per radius run; downstream code
de-duplicates them.

Usage:
    python analysis/s7_merge.py --out <merged.csv> <part folder> [<part folder> ...]
    # e.g. the 1-8 px run:
    python analysis/s7_merge.py --out s7a_v01/s7a_by_category.csv \
        s7a_v01_parts/{MVTec,VisA,BTAD,MPDD,DAGM,DTD-Synthetic}
"""
import argparse
import csv
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="Merged CSV (must not exist)")
    ap.add_argument("parts", type=Path, nargs="+", help="Folders holding s7a_by_category.csv")
    args = ap.parse_args()
    if args.out.exists():
        sys.exit(f"{args.out} exists")
    header, rows = None, []
    for d in args.parts:
        with open(d / "s7a_by_category.csv", newline="", encoding="utf-8") as f:
            r = csv.reader(f)
            h = next(r)
            if header is None:
                header = h
            elif h != header:
                sys.exit(f"column mismatch in {d}")
            rows += list(r)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"{len(args.parts)} parts, {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()

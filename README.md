# Interpreting Pixel AUROC Through Defect Area Ratio

Code for the course project report *Interpreting Pixel AUROC Through Defect Area Ratio*.

We run RADIOlogy, a training-free zero-shot anomaly detector, on 58 categories from six industrial benchmarks and study the gap between its pixel and image AUROC:

ΔPI = AUROC<sub>pixel</sub> − AUROC<sub>image</sub> (in percentage points).

The analysis does not modify RADIOlogy. It relates RADIOlogy's outputs to dataset statistics computed from the ground-truth masks, and re-runs RADIOlogy on manipulated versions of the same images.

## Contents

1. [Repository layout](#1-repository-layout)
2. [Setup](#2-setup)
3. [Data](#3-data)
4. [Quick reproduction from stored results (CPU)](#4-quick-reproduction-from-stored-results-cpu)
5. [Full reproduction](#5-full-reproduction)
6. [Map from the report to code and outputs](#6-map-from-the-report-to-code-and-outputs)
7. [Known differences](#7-known-differences)
8. [License and citation](#8-license-and-citation)

## 1. Repository layout

| Path | Contents |
|---|---|
| `radiology/` | Copy of the RADIOlogy code ([jacomof/RADIOlogy](https://github.com/jacomof/RADIOlogy), Apache-2.0). Not changed since it was added to this repository. Its scripts import `src.*`, so run them from inside this folder. |
| `paths.py` | Data and output locations: `DATA_DIR` (`datasets/`) and `OUT_DIR` (`results/`). |
| `notebooks/` | Colab notebooks for the GPU steps (reproduction, mosaic, resolution), for VisA preparation, and for the statistics. |
| `analysis/` | Analysis scripts (CPU): statistics, correlations, manipulations, robustness checks, report numbers. |
| `data_prep/` | DAGM conversion and loader check. |
| `docs/` | Run records (`e0_dagm.md`, `map_pooling.md`) and the figure scripts (`docs/report/figures/`). |
| `stored_results/results/` | Our result tables (CSV), in the same layout as `results/`. Used in [Section 4](#4-quick-reproduction-from-stored-results-cpu). |
| `requirements.txt` | Python dependencies of the GPU and CPU steps. |

File and folder names use internal experiment IDs. The report does not use them.

| ID | Experiment |
|---|---|
| E0 | Reproduction of RADIOlogy |
| E1 | Defect-size bins (used by the resolution analysis) |
| E4 | Resolution |
| S7 | Robustness to GT extent |
| A | Number of normal images (imbalance alone) |
| C | Mosaic |

## 2. Setup

```bash
pip install -r requirements.txt
export EWHACV_DRIVE=/path/to/ewhacv_root   # must contain datasets/ and results/
```

- **Paths.** `paths.py` sets `DATA_DIR = $EWHACV_DRIVE/datasets` and `OUT_DIR = $EWHACV_DRIVE/results`. On Colab (when `/content` exists) it ignores the variable and uses `/content/drive/MyDrive/ewhacv`; put the same folder structure there in your Google Drive. `common_eval.py` and `s7_gt_sensitivity.py` take their paths as arguments instead.
- **Backbone.** RADIOlogy loads the C-RADIOv4-H backbone through `torch.hub` (`NVlabs/RADIO`). The first GPU run needs network access.
- **GPU steps** run in the notebooks on Colab. Open a notebook and run the cells from top to bottom. The clone cell clones this repository (`REPO`, branch `BRANCH = 'submission-readme'`) without a token. Each GPU step logs wall time and peak GPU memory to `<run>/logs/`.
- **CPU steps** run from the repository root. The shell snippets are written for bash.
- **Existing outputs.** Some scripts refuse to write into an existing folder; others overwrite their outputs. Work on a copy of `results/` if you want to keep the stored files.

  | Behaviour | Scripts |
  |---|---|
  | Stop if the output folder exists | `common_eval.py`, `s7_gt_sensitivity.py`, `s7_merge.py`, `s7_dpi_area_robustness.py`, `report_numbers.py`, `map_pooling.py pool`, `data_prep/prepare_dagm.py` |
  | Overwrite; `--out <new folder>` keeps the old files | `compute_stats.py`, `analyze.py`, `supplementary.py`, `e1_defect_size.py`, `e4_resolution.py` |
  | Overwrite fixed locations | `manip_a_normal_count.py`, `manip_c_mosaic.py eval`, `map_pooling.py corr`, `map_pooling.py mosaic` |

- **Tested environments.**
  - GPU: Colab T4 (15,360 MiB), Python 3.13.16, CUDA 13.0, torch 2.14.1+cu130, torchvision 0.29.1, timm 1.0.31, open_clip_torch 4.2.2, transformers 5.22.1 (recorded in `results/DAGM/E0_reproduce/logs/environment_*.json`).
  - CPU: Python 3.12.2, numpy 2.4.6, scipy 1.16.3, pandas 3.1.2, scikit-learn 1.9.1, Pillow 13.0.0, matplotlib 3.11.2, torch 2.14.1 (CPU).
  - `requirements.txt` gives lower bounds only, and `torch.hub` loads `NVlabs/RADIO` from its `main` branch.

## 3. Data

The datasets are not redistributed here. Download each benchmark from its source and place it under `$EWHACV_DRIVE/datasets/` in MVTec layout:

```text
datasets/<dataset folder>/<category>/
    train/good/*                       only needed for MPDD and MVTec AD (mosaic fill images)
    test/good/*
    test/<defect type>/*
    ground_truth/<defect type>/<mask>
```

| Dataset (categories) | Folder | Source | Preparation |
|---|---|---|---|
| MVTec AD (15) | `mvtec_anomaly_detection/` | [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) | Used as downloaded. `e0_reproduce_all.ipynb` can also read the archive `mvtec_anomaly_detection.tar.xz` placed in `datasets/`. |
| VisA (12) | `VisA/` | [amazon-science/spot-diff](https://github.com/amazon-science/spot-diff) | Run `notebooks/prepare_visa.ipynb` once (CPU runtime). It downloads the archive and converts the official `1cls` split to MVTec layout. |
| BTAD (3) | `BTAD/` | [btad.zip](http://avires.dimi.uniud.it/papers/btad/btad.zip) | Unzip, delete `train/`, rename `test/ok` to `test/good`. |
| MPDD (6) | `MPDD/` | [stepanje/MPDD](https://github.com/stepanje/MPDD) | Used as downloaded. Keep `train/good` for the mosaic. |
| DAGM (10) | `DAGM/` | DAGM 2007, [Zenodo 12750201](https://doi.org/10.5281/zenodo.12750201) | Official Test split only. Convert with `data_prep/prepare_dagm.py` (below). |
| DTD-Synthetic (12) | `DTD-Synthetic/` | [Kaggle: thtuan/dtdsynthetic](https://www.kaggle.com/datasets/thtuan/dtdsynthetic) | Delete `train/`. |

RADIOlogy's loader (`radiology/src/data_mvtec.py`) reads `.png`, `.jpg`, `.jpeg` and `.bmp` images and accepts masks named `<stem>_mask.png`, `<stem>.png` or `<stem>.bmp`. Normal test images must be in a folder named `good`.

**DAGM.** `prepare_dagm.py` checks each ZIP against the Zenodo MD5, reads only `ClassN/Test/`, copies image and mask bytes unchanged, renames masks to `<stem>.png`, and writes `_meta/manifest.csv` with a SHA-256 per file. `verify_dagm_loader.py` loads every image through RADIOlogy's loader and checks it against the manifest.

```bash
Z=dagm_zips; mkdir -p $Z
for i in $(seq 1 10); do
  curl -L -o $Z/Class$i.zip "https://zenodo.org/api/records/12750201/files/Class$i.zip/content"
done
python -I data_prep/prepare_dagm.py $Z $EWHACV_DRIVE/datasets/DAGM $EWHACV_DRIVE/datasets/DAGM/_meta
python -I data_prep/verify_dagm_loader.py radiology $EWHACV_DRIVE/datasets/DAGM \
    $EWHACV_DRIVE/datasets/DAGM/_meta/manifest.csv dagm_loader_check.json
```

**Splits.**
- Every experiment is zero-shot and evaluated on the full official test split of each benchmark.
- The mosaic fills three of the four cells with training normal images of the same category. They are input pixels only, never references. The cell position and fill images are drawn with seed 0 and recorded in each run's `manifest.csv`.
- Mask statistics are computed at the 518×518 evaluation resolution.

## 4. Quick reproduction from stored results (CPU)

`stored_results/results/` holds the result tables behind the report's tables, figures and numbers (CSV, about 1 MB). The commands below recompute them on a CPU without the datasets or a GPU. Work on a copy, because some scripts overwrite their outputs.

```bash
pip install -r requirements.txt
cp -r stored_results /tmp/ewhacv_check
export EWHACV_DRIVE=/tmp/ewhacv_check          # paths.py now reads results/ from the copy
R=$EWHACV_DRIVE/results/cross_dataset

python analysis/analyze.py                                                    # Table 2 (first column), Fig. 3 CIs
python analysis/report_numbers.py --out-name report_numbers_check             # Sec. 4.2-4.5, Table 3, Limitations
python analysis/map_pooling.py corr                                           # Sec. 4.4, map-pooled correlations
python analysis/map_pooling.py mosaic                                         # Sec. 4.4, map-pooled mosaic drop
python analysis/s7_dpi_area_robustness.py --out-name dPI_s7_robustness_check  # Sec. 4.3, robustness to GT extent (about 15 min)
python docs/report/figures/make_fig1.py                                       # Fig. 1
python docs/report/figures/make_fig_area.py                                   # Fig. 3

# Table 1: per-dataset summary
python - "$R/dPI_stats/category_stats.csv" <<'EOF'
import sys, pandas as pd
c = pd.read_csv(sys.argv[1]); g = c.groupby("dataset", sort=False)
t = pd.DataFrame({"cat": g.size(), "image": g.I_AUROC.mean(), "pixel": g.P_AUROC.mean(),
                  "dPI": g.dPI.mean(), "n_dPI>0": g.dPI.apply(lambda s: (s > 0).sum()),
                  "area_%": g.defect_area_median.median() * 100, "imbalance": g.pixel_ratio.median()})
t.loc["All"] = [len(c), c.I_AUROC.mean(), c.P_AUROC.mean(), c.dPI.mean(), (c.dPI > 0).sum(),
                c.defect_area_median.median() * 100, c.pixel_ratio.median()]
print(t.round(2).to_string())
EOF
```

Compare each output with the file of the same name in `stored_results/results/`. `report_numbers.csv` holds 27 of the numbers quoted in Sec. 4.2–4.5, Table 3 and the Limitations paragraph, grouped by experiment (`A`, `mosaic`, `resolution`). The figure scripts write their PDF and PNG next to themselves.

Not covered by the stored tables:
- `supplementary.py` (partial correlations, leave-dataset-out, within-dataset) also reads the MVTec AD masks. Its outputs are included in `cross_dataset/dPI_stats/supplementary/` for comparison.
- `compute_stats.py`, Fig. 2 and every GPU step need the datasets ([Section 5](#5-full-reproduction)).
- Model outputs (image scores, anomaly maps, mosaic images) are not included because of their size.

**Evaluation code test.** The unit tests of `common_eval.py` run on a small cache for one category (`analysis/demo/MPDD/connector/`) that ships with the repository, with no dataset and no GPU. `test_demo` recomputes that category's pixel and image AUROC from the cache and checks them against fixed reference values (90.3198 and 78.0952).

```bash
(cd analysis && python -m unittest -v test_common_eval)   # 7 tests, a few seconds
```

## 5. Full reproduction

The steps depend on each other in this order. Every later step reads the E0 outputs.

| Step | Report | Hardware | Time / memory (from our logs) |
|---|---|---|---|
| [5.1 E0 reproduction](#51-e0-reproduction) | Sec. 4.1 | Colab T4 | stages 1–2 for 58 categories: 4.8 h in total (159 + 131 min), peak 7,823 MiB GPU memory |
| [5.2 Statistics and correlations](#52-statistics-and-correlations) | Sec. 3.1, 4.2, 4.3; Tables 1–2; Figs. 1, 3 | CPU | `analyze.py`: about 1 min |
| [5.3 Imbalance alone](#53-imbalance-alone-number-of-normal-images) | Sec. 4.3 | CPU | — |
| [5.4 Robustness to GT extent](#54-robustness-to-gt-extent) | Sec. 3.2, 4.3 | CPU | step 4: about 15 min |
| [5.5 Mosaic](#55-mosaic) | Sec. 3.3, 4.4, 4.5; Table 3; Fig. 2 | Colab T4 + CPU | peak 6,705 MiB GPU memory |
| [5.6 Resolution](#56-resolution) | Sec. 3.3, 4.4; Table 3 | Colab T4 / Apple MPS + CPU | peak 7,765 MiB GPU memory (T4) |
| [5.7 Map-pooled image AUROC](#57-map-pooled-image-auroc) | Sec. 4.4 | CPU | `corr`, `mosaic`: under 20 s each |
| [5.8 Report numbers and figures](#58-report-numbers-and-figures) | all | CPU | `report_numbers.py`, `make_fig1.py`, `make_fig_area.py`: under 20 s each |

GPU numbers come from the run logs (`<run>/logs/`). CPU times were measured on the stored results ([Section 4](#4-quick-reproduction-from-stored-results-cpu)) and only for the commands listed; "—" means not measured.

E0 on all 58 categories needs several Colab sessions. The notebooks skip finished categories, so a run resumes where it stopped.

### 5.1 E0 reproduction

Each notebook runs RADIOlogy's three stages with the settings of `radiology/reproduce_mvtec.sh`, one category at a time:
1. `main_zeroshot.py` (GPU): image score and anomaly fields → `scores/<category>.npz`
2. `scripts/zs_text_mask.py` (GPU): language-gate inputs → `foreground_gate_cache/`
3. `zs_combine.score()` (CPU): final anomaly map and pixel metrics

| Dataset | Notebook | Setting |
|---|---|---|
| MPDD, VisA, BTAD, DTD-Synthetic | `notebooks/e0_reproduce.ipynb` | `DATASET = '<dataset>'` |
| MVTec AD | `notebooks/e0_reproduce_all.ipynb` | `DATASET = 'MVTec'` |
| DAGM | `notebooks/e0_reproduce_dagm_v2.ipynb` | see `docs/e0_dagm.md` |

- Output: `results/<dataset>/E0_reproduce/`. `paper_comparison.csv` holds our image and pixel metrics per category.
- `e0_reproduce_dagm_v2.ipynb` clones this repository in its own setup cell. Our DAGM run used commit `2841fa5` of the team's private development repository, whose `radiology/` is identical to the one here. DAGM uses `--prompt-name object` in stage 1, following the RADIOlogy README; other details are in `docs/e0_dagm.md`.

### 5.2 Statistics and correlations

No new inference. These scripts read the GT masks and the E0 outputs.

```bash
O=$EWHACV_DRIVE/results/cross_dataset/dPI_stats_rerun   # default: cross_dataset/dPI_stats
python analysis/compute_stats.py --out $O    # per-category mask statistics + E0 metrics -> category_stats.csv
python analysis/analyze.py --out $O          # Spearman, 10,000 bootstrap resamples (seed 0); ceiling exclusion
python analysis/supplementary.py --out $O    # partial correlations, leave-dataset-out, within-dataset -> supplementary/
```

`notebooks/dpi_stats.ipynb` runs `compute_stats.py` and `analyze.py` on Colab. Table 1 is computed from `category_stats.csv` as in [Section 4](#4-quick-reproduction-from-stored-results-cpu).

### 5.3 Imbalance alone: number of normal images

Re-weights the normal test images of the stored E0 outputs (k = 0.25, 0.5, 1, 2, 4; the report quotes k = 4). No new inference.

```bash
for ds in MVTec VisA BTAD MPDD DAGM DTD-Synthetic; do
  python analysis/manip_a_normal_count.py --dataset $ds
done
python analysis/manip_a_normal_count.py --summary   # -> results/cross_dataset/manipulation_A_normal_count/
```

### 5.4 Robustness to GT extent

1. **Common evaluation cache.** `common_eval.py` stores, per category, the final anomaly map and the 518×518 GT. It writes `common.npz` only if the recomputed image and pixel AUROC match E0's `paper_comparison.csv` within 0.001 pp. `common_eval.py` is kept byte-for-byte as it was when the cache was built (each `validation.json` records its SHA-256).
   ```bash
   python analysis/common_eval.py --drive-root $EWHACV_DRIVE --out $EWHACV_DRIVE/results/cross_dataset/s1s7_common_v01
   ```
2. **Dilate or erode the GT** and re-score pixel AUROC, once per dataset. The model outputs are not changed.
   ```bash
   S=parts   # any new local folder
   C=$EWHACV_DRIVE/results/cross_dataset/s1s7_common_v01
   for ds in MVTec VisA BTAD MPDD DAGM DTD-Synthetic; do
     python analysis/s7_gt_sensitivity.py --common-code analysis --cache-root $C \
         --datasets $ds --radii 1 2 4 8 --n-boot 1000 --boot-radii 8 --out $S/v01/$ds
     for r in 18.5 37; do
       python analysis/s7_gt_sensitivity.py --common-code analysis --cache-root $C \
           --datasets $ds --radii $r --n-boot 1000 --boot-radii $r --out $S/patch/r$r/$ds
     done
   done
   ```
3. **Merge** the parts.
   ```bash
   DS="MVTec VisA BTAD MPDD DAGM DTD-Synthetic"
   python analysis/s7_merge.py --out s7a_v01/s7a_by_category.csv $(for d in $DS; do echo $S/v01/$d; done)
   python analysis/s7_merge.py --out s7a_patch_v01/s7a_by_category.csv \
       $(for r in 18.5 37; do for d in $DS; do echo $S/patch/r$r/$d; done; done)
   ```
4. **Correlation under each condition.** The script reads `results/s7_gt_sensitivity/{s7a_v01,s7a_patch_v01}/s7a_by_category.csv` and `results/cross_dataset/dPI_stats/category_stats.csv`. Copy the merged files from step 3 there (this replaces any existing files, so do it in a copy of `results/`):
   ```bash
   G=$EWHACV_DRIVE/results/s7_gt_sensitivity
   mkdir -p $G/s7a_v01 $G/s7a_patch_v01
   cp s7a_v01/s7a_by_category.csv $G/s7a_v01/
   cp s7a_patch_v01/s7a_by_category.csv $G/s7a_patch_v01/
   python analysis/s7_dpi_area_robustness.py --out-name dPI_s7_robustness_check
   ```

### 5.5 Mosaic

Run `notebooks/manip_c_mosaic.ipynb` twice: with `DATASET = 'MPDD'`, and with `DATASET = 'MVTec'` and `GROUP = 'objects'`. Each run
1. builds the 2×2 mosaics (448 px per cell, 896 px input),
2. runs RADIOlogy's two GPU stages at `--img-size 896` with the other settings unchanged,
3. evaluates against E0 by calling
   ```bash
   python analysis/manip_c_mosaic.py eval --run <OUT> --mosaic-root <mosaic folder> --dataset <DATASET> --n 2
   ```

Outputs (`results/MPDD/E1/mosaic_2x2/`, `results/MVTec/E1/mosaic_2x2_objects/`): `eval_by_category.csv`, `manifest.csv`, and the mosaic images as `mosaic_images_2x2*.zip`.

### 5.6 Resolution

1. **Inference.** Run `notebooks/e4_resolution.ipynb` twice: `VARIANT = 'native'` (896 px input) and `VARIANT = 'from448'` (control input: downsampled to 448, upsampled back, encoded at 896). Outputs: `results/MPDD/E4_resolution/{896,896_from448}/`. In our runs, the three bracket categories ran on a Colab T4 and connector, metal_plate and tubes ran with the same arguments on an Apple-silicon Mac (`--device mps`); see `logs/run_config_rest.json`.
2. **Analysis (CPU).** `e4_resolution.py` expects each run folder to contain `scores/`, `foreground_gate_cache/` and `e1_defect_size/`. The block below assembles them with links (Linux, macOS or Colab; `ln -s` in Git Bash on Windows copies instead).
   ```bash
   (
   D=$EWHACV_DRIVE; M=$D/results/MPDD; W=$PWD/e4_ws
   mkdir -p $W/results/base $W/results/r896 $W/results/rctl
   ln -s $D/datasets $W/datasets
   ln -s $M/E0_reproduce/scores $M/E0_reproduce/foreground_gate_cache $W/results/base/
   ln -s $M/E1/defect_size $W/results/base/e1_defect_size
   for x in scores foreground_gate_cache; do
     ln -s $M/E4_resolution/896/$x $W/results/r896/$x
     ln -s $M/E4_resolution/896_from448/$x $W/results/rctl/$x
   done
   export EWHACV_DRIVE=$W
   C="bracket_black bracket_brown bracket_white connector metal_plate tubes"
   python analysis/e1_defect_size.py --run r896 --dataset MPDD
   python analysis/e1_defect_size.py --run rctl --dataset MPDD
   python analysis/e4_resolution.py --run r896 --base base --dataset MPDD --categories $C --out $W/out_896_vs_448   # total
   python analysis/e4_resolution.py --run rctl --base base --dataset MPDD --categories $C --out $W/out_ctl_vs_448   # grid
   python analysis/e4_resolution.py --run rctl --base r896 --dataset MPDD --categories $C --out $W/out_ctl_vs_896   # detail
   )
   ```
   The "smallest quarter" in Sec. 4.4 is the smallest within-category defect-size quartile from `e1_defect_size.py`, taken from the `--base` run: the 448 run for the total and grid effects, and the 896 run for the detail effect (−0.85 pp).

### 5.7 Map-pooled image AUROC

Recomputes image AUROC from the anomaly map (max, top-1% mean) instead of RADIOlogy's global score. Method and checks: `docs/map_pooling.md`.

```bash
python analysis/map_pooling.py pool     # 58 categories (reads cross_dataset/s1s7_common_v01) -> results/cross_dataset/map_pooling/
python analysis/map_pooling.py corr     # area-gap correlations -> area_gap_correlations.csv
python analysis/map_pooling.py mosaic   # 16 mosaic categories (reads the two eval_by_category.csv) -> mosaic_pooled_summary.csv
```

`pool` stops if its folder exists. To rerun, pass `pool --out <new folder>`, then `corr --per-category <new folder>/per_category.csv` and `mosaic --out <new folder>`.

### 5.8 Report numbers and figures

```bash
python analysis/report_numbers.py --out-name report_numbers_check   # -> results/cross_dataset/report_numbers_check/
python docs/report/figures/make_fig1.py       # Fig. 1
python docs/report/figures/make_fig2.py       # Fig. 2 (also prints the "normal images above" shares)
python docs/report/figures/make_fig_area.py   # Fig. 3
```

`make_fig2.py` reads the mosaic images from a fixed folder, `~/ewhacv_dev/data_local/mosaic/{mosaic_mpdd,mosaic_mvtec_obj}`. Unzip the mosaic images saved by [5.5](#55-mosaic) there before running it:
```bash
L=~/ewhacv_dev/data_local/mosaic
unzip -q $EWHACV_DRIVE/results/MPDD/E1/mosaic_2x2/mosaic_images_2x2.zip -d $L/mosaic_mpdd
unzip -q $EWHACV_DRIVE/results/MVTec/E1/mosaic_2x2_objects/mosaic_images_2x2_objects.zip -d $L/mosaic_mvtec_obj
python docs/report/figures/make_fig2.py
```

## 6. Map from the report to code and outputs

Output paths are under `results/`. The CSV tables are also in `stored_results/results/`.

| Report | Code | Output |
|---|---|---|
| Sec. 4.1 reproduction | `notebooks/e0_reproduce.ipynb`, `e0_reproduce_all.ipynb`, `e0_reproduce_dagm_v2.ipynb` | `<dataset>/E0_reproduce/paper_comparison.csv` |
| Sec. 1 (bracket_white, metal_plate), Sec. 4.2, Fig. 1: per-category AUROC and ΔPI; Table 1 | `analysis/compute_stats.py` (+ Table 1 snippet in [Section 4](#4-quick-reproduction-from-stored-results-cpu)) | `cross_dataset/dPI_stats/category_stats.csv` |
| Sec. 3.1: correlation between the two properties (ρ = −0.58) | `analysis/supplementary.py` | `cross_dataset/dPI_stats/supplementary/x_correlation.csv` |
| Table 2 (first column), Fig. 3 | `analysis/analyze.py`, `docs/report/figures/make_fig_area.py` | `cross_dataset/dPI_stats/correlations.csv` |
| Table 2 (partial ρ) | `analysis/supplementary.py` | `cross_dataset/dPI_stats/supplementary/partial_correlations.csv` |
| Sec. 4.3 robustness: ceiling exclusion, leave-dataset-out, within-dataset | `analysis/analyze.py`, `analysis/supplementary.py` | `cross_dataset/dPI_stats/correlations_no_ceiling.csv`, `supplementary/leave_dataset_out.csv`, `supplementary/within_dataset.csv` |
| Sec. 4.3 robustness: GT dilation and erosion | `analysis/common_eval.py`, `s7_gt_sensitivity.py`, `s7_merge.py`, `s7_dpi_area_robustness.py` | `s7_gt_sensitivity/`, `cross_dataset/dPI_s7_robustness_v01/summary.csv` |
| Sec. 4.2 (SD of ΔPI), Sec. 4.3 *Manipulating imbalance alone* | `analysis/manip_a_normal_count.py`, `report_numbers.py` | `cross_dataset/manipulation_A_normal_count/`, `cross_dataset/report_numbers_v01/report_numbers.csv` |
| Sec. 4.4, Table 3: mosaic; Limitations (ΔPI p = 0.096) | `notebooks/manip_c_mosaic.ipynb`, `analysis/manip_c_mosaic.py`, `report_numbers.py` | `MPDD/E1/mosaic_2x2/`, `MVTec/E1/mosaic_2x2_objects/`, `report_numbers.csv` |
| Sec. 4.4, Table 3: resolution | `notebooks/e4_resolution.ipynb`, `analysis/e1_defect_size.py`, `e4_resolution.py`, `report_numbers.py` | `MPDD/E4_resolution/`, `report_numbers.csv` |
| Sec. 4.4: map-pooled correlations and mosaic drop | `analysis/map_pooling.py` | `cross_dataset/map_pooling/area_gap_correlations.csv`, `mosaic_pooled_summary.csv` |
| Sec. 4.5: MPDD pixel AUROC under the mosaic | `analysis/report_numbers.py` | `report_numbers.csv` |
| Sec. 4.5 and Limitations: pixel AUROC within the test-image cell (bracket_black, cable; pill, transistor, metal_nut) | `analysis/manip_c_mosaic.py eval` (`px_auroc_mosaic_anchor` − `px_auroc_single`) | `MPDD/E1/mosaic_2x2/eval_by_category.csv`, `MVTec/E1/mosaic_2x2_objects/eval_by_category.csv` |
| Fig. 2 | `docs/report/figures/make_fig2.py` | next to the script |

`analysis/e1_pixel_by_size.py` is a helper module imported by `manip_a_normal_count.py`, `manip_c_mosaic.py` and `make_fig2.py`. It loads RADIOlogy's final anomaly map, the GT masks, the colour foreground and the language gate.

## 7. Known differences

- **Reproduction.** Our E0 image and pixel AUROC match the RADIOlogy paper (Table S12) within 0.055 pp for all 58 categories. `paper_comparison.csv` lists the paper values and differences per category for MPDD, VisA, BTAD, DTD-Synthetic and DAGM; for MVTec AD it compares only the dataset mean.
- **Seeds.** Bootstrap resamples and mosaic construction use seed 0.
- **Hardware.** Three of the six resolution categories ran on Apple MPS instead of a T4 ([5.6](#56-resolution)).
- **Rerunning from stored results.** Except for the case below, recomputed values agree with the stored tables to floating-point precision (at most 4e-15 in our check); files can still differ byte by byte in line endings and in the last printed digit.
- **Near-tied values.** VisA cashew and MPDD bracket_black have `defect_area_median` values that differ only in the 17th significant digit. Whether `pd.read_csv` keeps them distinct depends on the pandas version: pandas 3.1.2 keeps them distinct and reproduces the stored `correlations.csv` (ρ = −0.5289 [−0.728, −0.276]); pandas 3.0.5 reads them as equal and gives ρ = −0.5276 [−0.727, −0.274]. This affects `analyze.py` and `map_pooling.py corr`; use pandas 3.1.2 to match the stored tables. `s7_dpi_area_robustness.py` reads the file with `float_precision="round_trip"` and keeps the two values distinct on any version. Its stored `summary.csv` was computed before that change, with the two values equal, so a rerun shifts its ρ values by at most 0.0014. `per_category.csv` is unchanged.

## 8. License and citation

- This repository: Apache License 2.0 (`LICENSE`).
- `radiology/`: [RADIOlogy](https://github.com/jacomof/RADIOlogy), Apache License 2.0 (`radiology/LICENSE`).
- The C-RADIOv4-H backbone is downloaded at run time from [NVlabs/RADIO](https://github.com/NVlabs/RADIO) under NVIDIA's license.

If you use this code, please cite RADIOlogy:

```bibtex
@misc{radiology,
  title        = {{RADIOlogy}: A Single-Pass Approach to Training-Free Zero-Shot Anomaly Detection},
  author       = {Figueira, Joaqu{\'\i}n and D'Amicantonio, Giacomo and Bondarau, Egor},
  howpublished = {arXiv preprint arXiv:2610.40580},
  year         = {2026}
}
```

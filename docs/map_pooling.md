# Map-pooled image AUROC (보고서 Limitations)

보고서 Limitations의 다음 문장에 쓰인 수치를 재현하는 코드다.

> However, when image AUROC was computed by pooling the anomaly map (maximum or top-1\% mean), the defect area ratio was still negatively correlated with the resulting gap ($r = -0.44$, [$-0.65$, $-0.18$] and $-0.47$, [$-0.67$, $-0.22$]), and image AUROC still decreased in the mosaic experiment ($-7.5$ and $-6.9$\,pp), ...

코드: `analysis/map_pooling.py` (GPU 불필요, `paths.py`의 `OUT_DIR` 사용)

## 실행

```bash
python analysis/map_pooling.py pool     # 58개 category의 I_max, I_top1, gap 계산
python analysis/map_pooling.py corr     # 결함 비율과 gap의 Spearman r, 95% bootstrap CI
python analysis/map_pooling.py mosaic   # 모자이크 16개 category의 평균 변화
```

`pool`은 출력 폴더가 이미 있으면 실행하지 않는다(기존 결과를 덮어쓰지 않음). 다시 돌릴 때는 `--out`으로 새 폴더를 지정한다.

## 입력 (Drive `ewhacv/results/`)

| 입력 | 용도 |
|---|---|
| `cross_dataset/dPI_stats/category_stats.csv` | category별 P, I, 결함 비율 (P는 이 값을 그대로 사용) |
| `cross_dataset/s1s7_common_v01/<dataset>/<category>/common.npz` | 최종 patch map, label, GT 픽셀 수 (58개 category 모두). `analysis/common_eval.py`로 만든 S1/S7 공통 캐시 |
| `MPDD/E1/mosaic_2x2/eval_by_category.csv`, `MVTec/E1/mosaic_2x2_objects/eval_by_category.csv` | `analysis/manip_c_mosaic.py eval`의 출력 |

## 출력 (Drive `ewhacv/results/cross_dataset/map_pooling/`)

| 파일 | 내용 |
|---|---|
| `per_category.csv` | 58행. P, I, I_max, I_top1, gap_global, gap_max, gap_top1, defect_area_median |
| `image_scores/<dataset>__<category>.csv` | 이미지별 global score, map max, map top-1% |
| `area_gap_correlations.csv` | 보고서의 r = −0.44, −0.47과 CI |
| `mosaic_pooled_summary.csv` | 보고서의 −7.5, −6.9 pp (global score −5.0 pp, 13/16은 Table 2와 대조용) |

## 계산 방식

- **최종 map:** patch map을 518×518로 bilinear upsample한 뒤 Gaussian smoothing(σ = 4)을 적용. pixel AUROC 평가에 쓰는 map(`common_eval.upsample_map`)과 같다.
- **image score:** 최종 map의 최댓값(max), 상위 1% 픽셀(ceil(0.01 × 518²) = 2,684개)의 평균(top-1%).
- **상관:** Spearman. 95% CI는 category를 10,000번 복원 추출한 percentile bootstrap이며, 매 추출마다 순위를 다시 계산한다(seed 20261203).
- **모자이크:** 이미지 점수는 `manip_c_mosaic.py`가 28×28 patch map에서 계산한 값이다(top-1% = 상위 8개 patch). 위의 `pool`과 pooling하는 map이 다르다. 이 스크립트는 16개 category의 평균만 낸다.

## 검증

- **`corr` (2026-12-05):** 58개 category 전체를 `pool` → `corr`로 계산한 결과가 보고서 값과 일치했다(gap_max −0.44 [−0.65, −0.18], gap_top1 −0.47 [−0.67, −0.22]).
- **`mosaic` (2026-12-05):** 위 두 `eval_by_category.csv`에서 −4.97(13/16), −7.53(15/16), −6.93(14/16) pp.
- **`pool` (2026-12-05):**
  - DTD-Synthetic Woven_127의 실제 캐시로 실행해 I, I_max, I_top1이 기존 결과와 일치함을 확인.
  - DAGM Class3의 실제 캐시로 실행해 입력 검사(이미지·픽셀 수, 결함 비율, image AUROC 100.0)를 모두 통과함(I_max 91.13, I_top1 92.00).
  - 처음 결과를 만들 때 Class3은 원본 E0 출력에서 map을 다시 구성했다. Class3은 575장 모두 language gate 예외(배경 마스킹 없음)라서, 캐시의 최종 map도 같은 4개 field의 평균이다.
- **전체 재실행 (2026-12-05, Windows CPU):** 기본 경로로 `pool`(58개 category, 약 2분), `corr`, `mosaic`를 실행해 위 출력 폴더(`cross_dataset/map_pooling/`)를 만들었다. 보고서 값(−0.44 [−0.65, −0.18], −0.47 [−0.67, −0.22], −7.5, −6.9 pp)과 Table 2 값(−5.0 pp, 13/16)이 모두 같게 나왔다. 58개 모두 `pool_one`의 I 대조(차이 < 1e-3)를 통과했고, DAGM Class3은 I_max 91.13, I_top1 92.00으로 위 값과 같다.
- **map 생성 방식:** 이 스크립트는 PIL bilinear를, `common_eval`은 torch bilinear(`align_corners=False`)를 쓴다. torch 방식을 numpy로 다시 구현해 Class3에서 비교했더니 map의 상대 오차가 3.5e-7이었고, I_max, I_top1은 두 방식에서 같았다.

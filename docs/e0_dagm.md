# E0 DAGM: RADIOlogy 논문 기본 재현

담당: jihye · 실행: 2026-11-28 (Colab T4) · 기록: 2026-11-29

## 1. 요약

- DAGM 공식 Test split 8,050장(Class1~10)에서 RADIOlogy 3-stage zero-shot 파이프라인을 실행해 논문 Table S12와 비교했다.
- 10개 class × 6개 지표와 macro 평균(66개 값)의 차이는 모두 ±0.054%p 이내다.
- 재현값을 소수 첫째 자리로 반올림하면 66개 중 65개가 논문 표시값과 같다. 다른 하나는 Class5 Pixel F1이다(재현 73.447, 논문 73.5).

## 2. 실험 설정

| 항목 | 값 |
|---|---|
| 노트북 | `notebooks/e0_reproduce_dagm_v2.ipynb` (`notebook_revision: 2`) |
| 실행 코드 | `einjj/ewhacv@2841fa5a0500f1c3965dd858f33752d43eef47d2` (MPDD/VisA E0를 실행한 팀 repo의 `eunji` 브랜치 commit). 노트북이 이 commit을 Colab에 clone하고 원본 스크립트를 그대로 subprocess로 실행한다. |
| 데이터 | Drive `datasets/DAGM/`. `_meta/manifest.csv`(SHA-256 `eab24745…f5b1ef`)에 있는 공식 Zenodo 12750201 Test 이미지·마스크만 SHA-256을 확인한 뒤 `/content/data/DAGM`으로 복사 |
| Class별 good/bad | Class1 504/71, Class2·3 491/84, Class4 507/68, Class5 495/80, Class6 508/67, Class7~10 1000/150 |
| Backbone | C-RADIOv4-H (`c-radio_v4-h`), 입력 448px, patch grid 28×28 |
| Stage 1 (`main_zeroshot.py`) | `--prompt-variants class --prompt-name object --states industrial`, `--refine trunk --refine-temp 0.1 --refine-iters 1 --refine-keep 0.5`, `--region-space sam --regions 8 32 --region-kmeans-iters 15 --patch-context 5`, `--pixel-size 518 --pixel-sigma 4.0 --no-pixel`, seed 0, batch 4, workers 2 |
| Stage 2 (`scripts/zs_text_mask.py`) | `--patch-context 5 --name foreground_gate_cache` |
| Stage 3 (`zs_combine.score()`) | combo `class_reg8mix`, `class_reg32mix`, `class_reg8mix_refined`, `class_reg32mix_refined`; `suppress_bg=True, fg_source='colour', fg_fill='min', guard='binary', text_vocab='objsurf', text_gate=0.016` |
| Pixel 평가 | `disk_exact` (아래 4절 참고) |
| `--prompt-name object` | 저자 README의 DAGM 설정을 따랐다. MPDD/VisA E0와 다른 점은 이것 하나다. |

전체 설정은 Drive `results/DAGM/E0_reproduce/run_spec.json`에 있다.

## 3. 재현 결과

값은 재현(논문 Table S12), 단위 %. n은 bad/good.

| Class | n | Img AUROC | Img F1 | Img AP | Px AUROC | Px F1 | AUPRO |
|---|---|---|---|---|---|---|---|
| Class1 | 71/504 | 97.08 (97.1) | 81.63 (81.6) | 88.82 (88.8) | 86.35 (86.4) | 29.78 (29.8) | 71.96 (72.0) |
| Class2 | 84/491 | 100.00 (100.0) | 100.00 (100.0) | 100.00 (100.0) | 97.91 (97.9) | 37.95 (37.9) | 96.41 (96.4) |
| Class3 | 84/491 | 100.00 (100.0) | 100.00 (100.0) | 100.00 (100.0) | 96.69 (96.7) | 52.29 (52.3) | 94.72 (94.7) |
| Class4 | 68/507 | 99.35 (99.4) | 89.06 (89.1) | 96.03 (96.0) | 92.11 (92.1) | 6.76 (6.8) | 76.54 (76.5) |
| Class5 | 80/495 | 100.00 (100.0) | 100.00 (100.0) | 100.00 (100.0) | 98.06 (98.1) | 73.45 (73.5) | 95.61 (95.6) |
| Class6 | 67/508 | 100.00 (100.0) | 100.00 (100.0) | 100.00 (100.0) | 98.63 (98.6) | 77.31 (77.3) | 97.17 (97.2) |
| Class7 | 150/1000 | 99.68 (99.7) | 94.52 (94.5) | 98.44 (98.4) | 87.48 (87.5) | 17.13 (17.1) | 63.92 (63.9) |
| Class8 | 150/1000 | 99.93 (99.9) | 96.97 (97.0) | 99.59 (99.6) | 96.49 (96.5) | 52.61 (52.6) | 92.08 (92.1) |
| Class9 | 150/1000 | 99.77 (99.8) | 96.37 (96.4) | 97.41 (97.4) | 99.63 (99.6) | 45.56 (45.6) | 98.79 (98.8) |
| Class10 | 150/1000 | 99.97 (100.0) | 99.00 (99.0) | 99.83 (99.8) | 99.33 (99.3) | 44.40 (44.4) | 98.48 (98.5) |
| **mean** | | **99.58 (99.6)** | **95.76 (95.8)** | **98.01 (98.0)** | **95.27 (95.3)** | **43.72 (43.7)** | **88.57 (88.6)** |

- 차이의 절댓값 최대: class별 0.053%p (Class5 Px F1), macro 평균 0.044%p (Img F1).
- 원자료: Drive `results/DAGM/E0_reproduce/paper_comparison.csv` (차이 열 포함).

## 4. 검증 결과

| 항목 | 결과 | 근거 |
|---|---|---|
| 전체 완료 | 10/10 class, 8,050장 | `completion.json`: `all_categories_complete: true`, `within_1pp: true` |
| 데이터 | manifest 8,050행, class별 good/bad 수 일치, 복사된 이미지·마스크 SHA-256 전부 일치, manifest에 없는 파일 없음 | 노트북 3절 assert |
| Stage 1·2 실행 | 20회 모두 returncode 0, 처리 이미지 수 = class별 기대값 | `logs/stage{1,2}_ClassN.json` |
| Cache 무결성 | `scores/`, `foreground_gate_cache/`의 npz SHA-256이 완료 표시와 일치하고, 경로·label·shape·유한값을 확인한 뒤 Stage 3에 사용 | `logs/stage{1,2}_ClassN_complete.json`, 노트북 `cached()` |
| 실행 환경 고정 | 20개 완료 표시가 모두 같은 모델 캐시 해시(`a65e30ed…`)와 같은 환경 해시(`665e1c7c…`)를 참조 | `model_cache_lock.json`, `environment_lock.json` |
| Pixel backend | `disk_exact`와 원본 `PixelAccumulator`가 synthetic 8개 사례에서 4개 지표 모두 차이 ≤ 1.2e-15 (허용 1e-8) | `logs/pixel_backend_parity.json` |
| Stage 3 입력 | class별 지표 JSON에 사용한 score/gate 파일의 SHA-256과 backend를 기록하고, 최종 CSV를 만들 때 다시 대조 | `logs/stage3_ClassN_metrics.json` |

실행 환경: Python 3.13.16, torch 2.14.1+cu130, CUDA 13.0, Tesla T4. 패키지 버전 전체는 `environment_lock.json`과 `logs/environment_*.json`(pip freeze 포함)에 있다.

### 실행 경과

1. Class1만으로 시험 실행했고(20:19~20:36), 6개 지표가 논문과 0.05%p 이내였다.
2. `SELECTED`를 전체 class로 바꿔 설정 셀을 다시 실행하던 중(20:46~) VS Code와 Colab 서버의 연결이 끊겨 데이터 복사 셀(Class8까지 확인)이 중단됐다. 이때 결과 폴더에 새로 쓰인 파일은 `logs/environment_20261128T114636782363.json` 하나다.
3. 같은 Colab VM에 다시 연결해 첫 셀부터 재실행했다(21:41). 커널은 새로 시작됐지만(실행 번호 1부터) VM의 `/content`(clone, 데이터, 모델 캐시)와 Drive mount는 남아 있어서 재사용했다. Class1은 완료 기록을 확인하고 재사용했고, Class2~10의 Stage 1·2(21:42~23:37), 전체 Stage 3(~23:46)을 실행했다.
4. 재실행 전후 결과가 섞이지 않았다는 근거는 위 "실행 환경 고정" 항목이다. `logs/environment_*.json` 3개는 실행 시각과 `nvidia-smi` 출력이 달라 파일 해시는 다르지만, lock과의 비교 assert는 모두 통과했다.

소요 시간(모델 로딩 포함): Stage 1은 575장 class 약 280초, 1150장 class 약 515초. Class1은 410초로, 런타임의 첫 실행이라 모델 다운로드가 포함된 것으로 보인다. Stage 2는 약 270초/500초, Stage 3은 class당 40~95초.

## 5. 해석 시 주의사항

- **1%p 기준은 팀 내부 운영 기준이다.** 논문이 제시한 합격 기준이 아니다. 논문 값은 소수 첫째 자리까지 표시되어 있어서 ±0.05%p 차이는 표시 반올림과 구분할 수 없다.
- **DAGM 마스크는 결함 경계를 따라 그린 것이 아니라 타원 형태의 weak label이다.** Pixel F1(평균 43.7%)과 Pixel AP가 낮은 것은 이 라벨 특성의 영향이 크다. 픽셀 지표를 다른 데이터셋과 직접 비교하거나 결함 크기 분석에 쓸 때 주의해야 한다.
- **결함 종류 구분이 없다.** class마다 `bad` 하나뿐이라 `defect_type_auroc.csv`의 값은 class 전체 이미지 지표와 같다.
- **Pixel 지표는 `disk_exact` backend로 계산했다.** 같은 순위·동점 처리·8-연결 region·FPR 0.3 AUPRO 규칙을 쓰는 디스크 정렬 구현이고, 원본과의 일치는 synthetic 데이터에서만 확인했다. 실제 DAGM 전체 데이터로 원본 accumulator를 돌린 비교는 메모리 한계 때문에 하지 않았다. 원본 코드 파일은 수정하지 않았고, 평가 호출 중에만 accumulator를 교체했다.
- **환경·모델 해시는 이번 실행을 식별할 뿐이다.** 이전 MPDD/VisA E0가 같은 외부 모델 버전을 썼다는 근거는 아니다. 다른 런타임에서 독립 재현하려면 별도 결과 폴더가 필요하다.
- **시간 기록은 모델 로딩을 포함한다.** 순수 추론 latency로 쓰면 안 된다.
- **score 파일의 이미지 경로는 `/content/data/DAGM/...`이다.** 후속 실험(E1/E2 등)에서 이 npz를 쓸 때는 같은 위치로 데이터를 복사하거나 경로를 바꿔 매칭해야 한다.
- Img AP가 `99.99999999999997`처럼 100에 아주 가까운 값으로 저장된 것은 부동소수점 오차다.

## 6. 결과 위치

| 항목 | 위치 |
|---|---|
| 결과 폴더 | Drive `results/DAGM/E0_reproduce/` |
| 논문 비교 | `paper_comparison.csv`, `defect_type_auroc.csv`, `completion.json`, `README.md` |
| 설정·환경 | `run_spec.json`, `environment_lock.json`, `model_cache_lock.json` |
| 중간 결과 | `scores/ClassN.npz` (Stage 1 field·global margin), `foreground_gate_cache/ClassN.npz` (Stage 2 gate 입력) |
| 로그 | `logs/` (stage별 실행 로그·시간·GPU 메모리, 완료 표시, Stage 3 지표, parity 검사) |
| 실행된 노트북 | `logs/executed_notebook.ipynb` (출력 포함 사본, 2026-11-29 업로드, SHA-256 `9a76c87a…`) |

repo의 `notebooks/e0_reproduce_dagm_v2.ipynb`는 위 실행본에서 출력을 지우고, 첫 셀의 설명 두 줄과 쓰지 않은 대체 repo 주석 3줄만 정리한 것이다(2026-12-05). 실행되는 코드는 실행본과 같다.

노트북은 GitHub 토큰을 `getpass`로 입력받고 사용 직후 삭제한다. 커밋 전에 출력·메타데이터에 토큰, 인증 헤더, 개인 계정 정보가 없는지 확인했다(2026-11-29).

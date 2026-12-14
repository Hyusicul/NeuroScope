# AI(SynthSeg) 실행 환경 설정

SynthSeg은 웹 앱과 TensorFlow·numpy 버전이 충돌하므로 **별도 Python 환경**에 설치하고,
웹 앱은 `ai.inference.analyze_mri()`를 통해 하위 프로세스로 실행한다.

## 1. SynthSeg 코드 받기 (저장소 밖에 둔다)
```bash
git clone --depth 1 https://github.com/BBillot/SynthSeg.git ~/tools/SynthSeg
```
- 라이선스: Apache-2.0
- `models/synthseg_1.0.h5`(53MB)가 저장소에 포함되어 있어 바로 사용 가능
- SynthSeg 2.0 가중치는 README의 UCL SharePoint 링크에서 별도 다운로드 필요 (2.0은 두개강 부피 추가 제공)

## 2. 전용 환경 만들기
```bash
conda create -n synthseg python=3.11
conda activate synthseg
pip install -r requirements-ai.txt
```
- 공식 안내(Python 3.8 + TensorFlow 2.2)는 Apple Silicon 맥에서 실패한다.
  x86 빌드를 Rosetta로 실행하면 "compiled to use AVX instructions" 오류로 종료됨.
- SynthSeg 코드가 `np.int`(numpy 1.24에서 삭제)를 쓰므로 numpy는 1.23.5로 고정한다.
- Linux 서버(JCloud)에서도 같은 requirements로 설치되는지 배포 전에 확인한다.

## 3. 환경 변수
```bash
export SYNTHSEG_DIR=~/tools/SynthSeg
export SYNTHSEG_PYTHON=$(conda run -n synthseg which python)
```

### Windows (PowerShell)
> 아래는 설치 방법 정리이고, **Windows에서 SynthSeg 추론까지 실행해 본 것은 아니다** (자동 테스트는 Windows에서 통과 확인, PR #3 리뷰).
```powershell
git clone --depth 1 https://github.com/BBillot/SynthSeg.git C:\tools\SynthSeg
conda create -n synthseg python=3.11
conda activate synthseg
pip install -r requirements-ai.txt        # TensorFlow 2.15는 Windows에서 CPU 전용

# 현재 창에서만
$env:SYNTHSEG_DIR = "C:\tools\SynthSeg"
$env:SYNTHSEG_PYTHON = (conda run -n synthseg python -c "import sys; print(sys.executable)")
# 계속 쓰려면 (새 창부터 적용)
setx SYNTHSEG_DIR "C:\tools\SynthSeg"
setx SYNTHSEG_PYTHON "<위에서 출력된 python.exe 경로>"
```
- 경로에 한글·공백이 있으면 하위 프로세스 실행이 실패할 수 있으니 `C:\tools`처럼 영문 경로를 권장한다.

### 메모리를 줄인 실행 설정 (JCloud용, 기본값)
JCloud 최대 사양이 메모리 4 GiB(`student.medium`)라 SynthSeg 기본 설정(최대 8 GiB)으로는 실행할 수 없다.
그래서 `--crop 160 --fast`를 기본으로 쓴다 (`ai/segmentation.py`).

| 설정 | 최대 메모리 | 시간 | 기본 설정 대비 |
|---|---|---|---|
| 기본 (crop 192) | 8.0 GiB | 71초 | - |
| **crop 160 + fast (기본값)** | **4.6 GiB** | **14초** | 해마 부피(CSV) 좌 +1.0%, 우 +0.4%, 해마 Dice 0.97, 뇌 전체 Dice 0.96, Evans 0.237 동일, MTA 단면 106 동일 |
| crop 128 + fast | 4.2 GiB | 8초 | 뇌 가장자리가 잘림 (뇌 전체 Dice 0.89) → 쓰지 않음 |

(샘플 T1 156×256×256, Apple M4 CPU 4 threads에서 측정. Linux에서는 다를 수 있음)
- crop은 뇌 가운데 160mm만 분석한다. 해마·뇌실·Evans 측정 부위는 포함되고 뇌 바깥 가장자리만 일부 빠진다.
- 4.6 GiB도 4 GiB를 넘으므로 **JCloud 서버에 스왑(4~6 GB)을 추가**해야 한다.
- 메모리가 넉넉한 환경에서 원래 설정으로 돌리려면 `SYNTHSEG_CROP=0`, `SYNTHSEG_FAST=0`.
- **CPU 스레드 `SYNTHSEG_THREADS`** (1~16, 기본 4). JCloud에서는 **1**로 둔다.

| 환경 (crop 160 + fast) | 스레드 4 | 스레드 1 |
|---|---|---|
| 맥 (Apple M4) | 16초, 최대 3.44 GiB | 44초, 최대 3.44 GiB (메모리 같음) |
| JCloud (Linux, RAM 3.8 GiB + Swap 4 GiB) | 약 19초 만에 `std::bad_alloc`으로 실패 | **성공, 106초** (모델 예측 58초) |

멀티스레드는 스레드마다 작업 공간을 따로 잡아 순간 메모리가 커지는 것으로 추정한다 (Linux TensorFlow의 oneDNN). 맥에서 메모리가 같았다고 서버도 같지 않으므로, 서버 설정은 서버에서 확인한다. 측정: 2026-12-14, Issue #10.
- 실행 설정은 결과의 `synthseg_settings`에 남는다 (재현용).

## 4. DICOM → NIfTI 변환 (dcm2niix)
```bash
brew install dcm2niix   # Linux: apt install dcm2niix
dcm2niix -z y -b y -d 9 -f "%s_%d" -o data/nifti/<case> data/raw/<case>
```
`-d`는 하위 폴더 탐색 깊이 (기본 5). 깊은 폴더 구조의 DICOM은 9로 늘린다.

**Windows**: https://github.com/rordenlab/dcm2niix/releases 에서 `dcm2niix_win.zip`을 받아 압축을 풀고,
`dcm2niix.exe` 경로를 환경 변수로 지정한다 (PATH에 넣어도 됨). `pip install dcm2niix`로도 설치할 수 있다.
```powershell
setx DCM2NIIX "C:\tools\dcm2niix\dcm2niix.exe"
dcm2niix -h                                # 설치 확인 (PATH에 넣은 경우)
```

웹에 등록된 시리즈는 `ai/dicom_converter.py`의 `convert_series()`가 변환한다.
- 입력: 웹이 저장한 `data/dicom/<StudyInstanceUID>/<SeriesInstanceUID>/` 폴더 (시리즈 하나)
- 출력: `<out_dir>/<SeriesInstanceUID>.nii.gz`와 촬영 정보 `.json`
- 한 폴더에서 NIfTI가 여러 개 나오면(에코가 여러 개인 MP2RAGE 등) 오류로 처리한다.
- dcm2niix 경로는 `DCM2NIIX` 환경 변수, 없으면 PATH에서 찾는다.

## 5. 실행
```python
from ai.inference import analyze_mri
result = analyze_mri("data/nifti/<case>/<T1>.nii.gz", out_dir="results/<case>")

# 웹에 등록된 DICOM 시리즈 폴더를 바로 분석 (변환 → analyze_mri)
from ai.inference import analyze_dicom
result = analyze_dicom("data/dicom/<study_uid>/<series_uid>", out_dir="results/<series_uid>")
```
`analyze_dicom`의 반환은 `analyze_mri`와 같고, 성공 시 `nifti_path`(변환된 파일)가 추가된다. 변환 실패도 `{"status": "error", "message": ...}`로 반환한다.

### analyze_mri 반환 형식
```json
{
  "status": "success",
  "model": "SynthSeg 1.0",
  "synthseg_settings": {"crop": 160, "fast": true, "threads": 4},
  "input": {"shape": [156, 256, 256], "voxel_mm": [1.0, 1.0, 1.0], "axcodes": "RAS", "obliquity_deg": 2.7},
  "segmentation_path": "results/<case>/<T1>_synthseg.nii.gz",
  "volumes_ml": {"hippocampus_left": 4.287, "hippocampus_right": 4.587,
                 "ventricle_left": 10.522, "ventricle_right": 8.725, "...": "..."},
  "volumes_pct": {"reference": "all_labels_total", "reference_ml": 1133.7,
                  "hippocampus_left": 0.3781, "hippocampus_right": 0.4046, "hippocampus_total": 0.7827, "...": "..."},
  "classification": {"available": false, "score": null},
  "mta": {
    "available": true,
    "slice": {"axis": 1, "slice_index": 106, "world_ap_mm": -12.8, "reference": "<입력 NIfTI>",
              "tilt_deg": 2.7, "oblique": false},
    "index": {"left":  {"hippocampus_ml": 4.287, "inf_ventricle_ml": 0.856, "ratio": 0.2},
              "right": {"hippocampus_ml": 4.587, "inf_ventricle_ml": 0.509, "ratio": 0.111}},
    "scale": {"0": "위축 없음", "1": "맥락막 틈새만 넓어짐", "...": "..."},
    "items": {"choroid_fissure": "맥락막 틈새 폭 (넓어짐)", "temporal_horn": "...", "hippocampal_height": "..."},
    "item_grades": {"0": "정상", "1": "약간", "2": "중간", "3": "심함"}
  },
  "evans": {
    "available": true, "evans_index": 0.237, "frontal_horn_mm": 31.0, "inner_skull_mm": 131.0,
    "cutoff": 0.3, "above_cutoff": false, "interpretation": "Evans index 0.3 이하: 뇌실 확대 소견 없음.",
    "slice": {"axis": 2, "slice_index": 140, "world_si_mm": 4.5, "reference": "<입력 NIfTI>",
              "tilt_deg": 1.1, "oblique": false},
    "lines": {"frontal_horn": [[R, A, S], [R, A, S]], "inner_skull": [[...], [...]]}
  },
  "inference_time_sec": 66.5
}
```
- 실패 시: `{"status": "error", "message": "<원인>"}` (예외를 던지지 않음)
  - **입력 검사를 SynthSeg 전에 먼저 한다** (`ai/nifti_check.py`): 잘린·손상된 파일, NIfTI가 아닌 파일, 3D가 아닌 영상,
    너무 얇은 볼륨(한 축 32 미만), NaN 값, 빈 영상, 잘못된 affine(축 크기 0·축 겹침·NaN), 비정상 복셀 간격(0.1~10mm 밖)
  - 예상하지 못한 오류(메모리 부족 등)도 `"AI 분석 중 예상하지 못한 오류가 났습니다 (오류 종류: 내용)"`로 반환하고 로그에 남긴다
  - MTA·Evans 계산이 실패해도 분할·부피 결과는 `success`로 주고 해당 항목만 `available: false`
- `input`: 입력 검사 결과 (모양, 복셀 간격, 축 방향, 가장 많이 기운 축의 각도)
- `volumes_ml` 키: hippocampus / ventricle / inf_ventricle / cortex / white_matter / thalamus / amygdala 각 `_left`·`_right`, 그리고 `all_labels_total`
- `volumes_pct`: 해마·측두각·측뇌실 부피 ÷ SynthSeg 전체 라벨 부피 × 100 (머리 크기 보정, 좌·우·합계).
  **화면에는 보정값을 함께 보여 준다**: ADNI AD·CN 각 30명에서 해마 부피의 구별력이 AUC 0.81 → 보정 후 0.91로 올랐다.
- 분할 영상은 1mm 등방성으로 출력되므로 원본 위에 겹칠 때는 affine 기준으로 리샘플링한다.

### mta (특화 기능 A: MTA 시각 평가 보조)
- `slice`: **입력 원본 영상 기준** MTA 평가용 관상면. 뷰어는 `axis` 축의 `slice_index`번 단면으로 이동하면 된다. 해마 몸통(좌우 해마 복셀의 앞뒤 좌표 중앙값)을 지나는 단면이다.
- `index`: 좌우 `하측뇌실(측두각) / 해마` 부피 비율. **참고 지표일 뿐이고 정상/이상 기준값은 아직 없다** (공개 데이터 분포로 정할 예정).
- `scale`: MTA 0~4점 기준 문장 (화면 표시용 요약, 논문 그림은 쓰지 않음).
- 화면 순서 제안: 단면 이동 → 검토자가 좌우 점수 입력·저장 → 그 뒤에 `index` 공개. 점수 입력 전에 AI 수치를 보여주지 않는다.
- 해마를 찾지 못하면 `{"available": false, "message": ...}` (분석 전체는 success 유지).
- **비스듬히 촬영한 영상**: 해마 중심의 실제 좌표를 원본 affine 역행렬로 바꾸므로 고른 단면은 해마 중심을 지난다.
  다만 단면 자체가 진짜 관상면에서 기울어 있을 수 있어 `tilt_deg`(기운 각도)와 `oblique`(10도 초과)를 준다.
  `oblique: true`면 화면에 "비스듬한 영상이라 MTA 판정이 달라질 수 있음, 관상면 재구성 권장" 경고를 띄운다.
  (20도 기운 영상으로 테스트: 해마 중심을 지나는 단면 선택, 기운 각도 20도 확인. Evans도 같은 방식, 15도로 테스트)
- **항목별 점수**: 검토자가 좌우 각각 `items` 세 항목의 등급(0~3)을 고르면
  `ai.mta.mta_assessment(left, right, age)`가 표에 따라 점수(0~4)를 제안한다.
  - 항목끼리 맞지 않으면(예: 해마는 심하게 줄었는데 측두각은 정상) `consistent: false`와 안내 문장 → 검토자가 다시 확인
  - `age`를 주면 나이별 기준(75세 미만 ≥2, 75세 이상 ≥3)과 비교한 `above_cutoff`, 좌우 차이 `asymmetry`
  - 제안 점수는 참고값이고 저장하는 최종 점수는 검토자가 확정한다.

### evans (뇌실 확대 지표)
- `evans_index` = 측뇌실 전각 바깥 벽 사이 최대 폭 ÷ 같은 축상면의 두개 안쪽 최대 폭. 0.3 초과면 `above_cutoff: true`.
- `slice`: 입력 원본 기준 측정 축상면. `lines`: 측정선 양 끝 실제 좌표(mm, RAS) → 원본 affine의 역행렬로 복셀 위치로 바꿔 선을 그린다.
- 전각은 시상보다 앞쪽 측뇌실, 단면에서 10복셀 미만으로 떨어진 조각은 분할 잡음으로 뺀다.
- **한계**: SynthSeg는 뼈를 나누지 않아 두개 폭을 "분할된 머리 안 구조 폭"으로 근사한다 → 실제보다 약간 크게 나올 수 있다. 검토자가 직접 잰 값으로 바꿀 수 있게 한다.
- **`interpretation`을 화면에 그대로 보여 준다.** 0.3 기준은 고령자를 고려한 값이 아니라서,
  ADNI 70~85세 정상인 30명 중 19명(63%)이 0.3을 넘었다 (AD는 30명 중 21명). 그래서 "수두증"이라고 단정하지 않고,
  위축으로도 흔하다는 점과 정상압 수두증 확인 조건(걸음 장애·소변 실수·인지 저하, 정수리 고랑 좁아짐)을 안내한다.
  Evans index의 AD·CN 구별력은 AUC 0.63으로 낮다 → 치매 지표가 아니라 뇌실 확대 알림으로 쓴다.
- 샘플(Zenodo T1): 0.237 (전각 31mm / 131mm), 정상 범위. 측정 단면은 전각 측정선 가운데 점을 원본 좌표로 바꿔 고른다 (비스듬한 영상 대응).
- 웹 환경에도 `nibabel`, `numpy`가 필요하다 (`ai/mta.py`는 TensorFlow 없이 동작).

### 구조 기반 ROI를 다른 영상(FLAIR 등)에 겹치기 전: 정합 확인
`ai.roi_analysis.labels_for_slice()`는 T1으로 만든 분할을 affine만으로 다른 영상에 옮긴다 (같은 날·같은 좌표계 가정).
다른 날 찍었거나 좌표 정보가 어긋난 영상이면 ROI가 엉뚱한 곳에 놓이므로 먼저 확인한다.
```python
from ai.roi_analysis import check_alignment
r = check_alignment(seg_path, flair_path)   # {"aligned", "inside_fraction", "csf_wm_ratio", "message"}
if not r["aligned"]:
    ...  # 구조 ROI 대신 사각형 ROI만 허용하고 r["message"]를 보여 준다
```
- 기준: 분할된 뇌의 95% 이상이 원본의 머리 신호 안 + 뇌실 위치 밝기가 백질의 70% 이하 (T1·FLAIR용, CSF가 밝은 T2에는 쓰지 않음)
- 샘플: T1 0.998 / 0.30, FLAIR 0.985 / 0.49 → 정합. FLAIR를 앞뒤로 15mm 이상 옮기면 "어긋남"으로 잡힘.
  **10mm 이하의 작은 어긋남은 못 잡는다** (그 정도는 육안 확인 필요).
- 웹 환경에서 FLAIR(340×512×512) 기준 약 1.6초.

## 6. 확인된 실행 결과 (2026-12-05)
| 항목 | 값 |
|---|---|
| 입력 | Zenodo 7213153 (Open-Access DICOM MRI session, CC BY 4.0), T1 MPRAGE 156×256×256, 1mm |
| 장비 | Apple M4 CPU, 8 threads |
| 소요 시간 | 약 60~67초 (모델 추론 약 45초) |
| 결과 | 32개 라벨, 원본과 정합 육안 확인 |
| 웹 연동 | 웹(`feature/pacs-web`)으로 등록한 같은 T1 시리즈 폴더에 `analyze_dicom` 실행 → 부피·MTA 단면(106) 모두 직접 변환한 결과와 동일, 전체 약 69초 |

정답 마스크가 없는 데이터이므로 분할 정확도를 정량 검증한 것은 아니다.

## 7. 테스트
```bash
python -m pytest tests
```
TensorFlow·dcm2niix 없이 부피 파싱·입력 검사·오류 반환·MTA 단면 위치 계산·DICOM 변환 처리를 확인한다. `pytest`, `nibabel`, `numpy`가 있는 환경에서 실행한다 (예: `synthseg` 환경).

## 8. 영상처리 비교 실험 다시 돌리기
보고서 "영상처리·분석·검증" 장의 표·그림을 만드는 스크립트. 웹 환경(numpy, opencv, nibabel, matplotlib)에서 실행한다.
```bash
python scripts/compare_algorithms.py \
    --t1 data/nifti/zenodo_7213153/2_Sag_T1_MPRAGE_1x1x1.nii.gz \
    --flair data/nifti/zenodo_7213153/8_3D_Sag_T2_FLAIR_Cube.nii.gz \
    --seg results/synthseg/t1_mprage_synthseg.nii.gz \
    --out results/experiments          # 그림 없이 표만: --no-figures
```
- 입력 준비: Zenodo 7213153 DICOM을 4절 방법으로 변환 → T1을 5절 방법으로 SynthSeg 분할
- 처음에 T1·FLAIR와 분할의 정합을 확인하고, 어긋나면 이유를 출력하고 멈춘다
- ROI 넓이(mm²)는 원본 affine의 복셀 간격으로 계산한다 (해상도가 다른 MRI에서도 맞음)
- 결과: `results/experiments/*.csv`, `*.png`, `summary.md` (약 4초, git에 올리지 않음)

## 9. ADNI AD·CN 그룹 비교 (실제 환자 검증)

ADNI 승인을 받은 사람만 실행할 수 있다. **원본 영상·검색 결과 CSV·개인별 결과는 `data/adni/`에만 두고 커밋하지 않는다** (ADNI 약관상 재배포 금지, `.gitignore`의 `/data/`).
두 스크립트는 화면에 대상자 ID를 출력하지 않고, 개인별 결과에는 익명 번호(AD_01, CN_01 …)만 쓴다.

1. IDA Advanced Search: ADNI2·3, Research Group AD·CN, MRI, Description `MPRAGE`, 3D, SAGITTAL, SIEMENS, 70~85세
   (결과 표시 항목에 Research Group, Visit, Image ID, Study Date 체크) → CSV를 `data/adni/`에 저장
2. 대상자 선택 (한 사람당 첫 검사, 성별 같고 나이 가장 가까운 CN과 1:1 짝짓기)
   ```bash
   python scripts/adni_select.py data/adni/idaSearch_<날짜>.csv --n 30
   # → data/adni/selected.csv, data/adni/image_ids.txt (IDA에서 이 ID로 컬렉션을 만들어 DICOM으로 내려받기)
   ```
3. 분석 (zip을 `data/adni/`에 두고, 웹 환경 python + SYNTHSEG 환경 변수)
   ```bash
   python scripts/adni_analyze.py --zips data/adni --selected data/adni/selected.csv
   # → data/adni/results/{summary.md, cases.csv, fig_groups.png, fig_roc.png}
   ```
   끝난 증례는 `data/adni/work/cases/`에 저장되어, 중간에 멈춰도 다시 실행하면 이어서 한다.

**결과 (2026-12-11, AD 30명·CN 30명, 평균 77.5세, ADNI2 3T Siemens, crop 160 + fast)**: 60건 모두 성공, 한 건 평균 16.2초

| 지표 | AD vs CN | AUC (95% CI) |
|---|---|---|
| 해마 / 전체 라벨 부피 (%) | -16.8% | **0.91** (0.82–0.97) |
| 측두각/해마 비율 (MTA 지표) | +101.7% | **0.84** (0.73–0.93) |
| 해마 부피 (mL) | -15.9% | 0.81 (0.70–0.91) |
| 측두각 부피 (mL) | +67.9% | 0.76 (0.64–0.87) |
| 측뇌실 / 전체 (%) | +16.6% | 0.62 (0.47–0.76) |
| Evans index | +6.6% | 0.63 (0.49–0.77) |

- 해마 지표는 머리 크기로 보정했을 때 가장 잘 구별했다 → `volumes_pct` 추가
- Evans index 0.3 초과: CN 19/30, AD 21/30 → 고령 정상인에서도 흔해 `interpretation` 문장으로 안내
- 한계: 그룹당 30명, MCI 제외, Siemens 3T만, 기준값(진단 기준)은 정하지 않음

## 10. 웹 AI 분석 화면 (`ai_view.py`, `ai_service.py`)

"판독의가 먼저 판독하고, AI는 판독 제출 뒤 교차 확인"을 검사 상태(PR #12 `workflow`)에 묶었다.

| 단계 | 검사 상태 | 누가 | 화면 |
|---|---|---|---|
| ① AI 분석 실행 | 점검 완료·배정·판독 중 | manager, 배정된 판독의 | `analyze_dicom` 실행 후 결과 저장. **숫자는 보여 주지 않음** |
| ② 판독의 입력 | 판독 중 (잠금 소유자) | 배정된 판독의 | AI가 고른 MTA 관상면 표시 → 좌우 MTA 3항목 등급, 나이(DICOM PatientAge), 수두증 확인 목록 5개, 메모 → 규칙표로 MTA 점수 제안 |
| ③ AI 결과 공개 | 판독 제출·판독 완료 | manager, 배정된 판독의 | 판독의 입력 vs AI 비교표 ("일치" / "방향 다름 → 재확인"), 해마 부피·머리 대비 %, 측두각/해마 비율, Evans + 해석, 뇌실 확대 원인 안내 |

- **누락 방지**: MTA 항목 기본값은 "선택"이고, 좌우 6항목을 모두 골라야 저장된다.
- **영상이 바뀐 경우**: 분석 결과와 판독 입력에 시리즈 영상 목록의 지문(`image_digest`, SOP UID 목록 해시)을 같이 저장한다.
  같은 시리즈에 영상이 추가·교체되면(#12 `series_added`, 재촬영) 지문이 달라져 "다시 분석 필요" 경고와 다시 분석 버튼을 띄우고,
  AI 비교는 하지 않으며, 예전 판독 입력은 불러오지 않는다 (보완 요청처럼 영상이 그대로면 예전 입력을 불러온다).
- AI 공개 규칙은 #12 `workflow_service.ai_visible()`과 같다 (제출·완료 + 판독 요약 있음).
- 비교의 참고값은 ADNI AD·CN 각 30명의 **그룹 평균**이며 진단 기준이 아니다 ("어느 그룹 평균에 가까운지"만 표시).
- 뇌실 확대 원인 안내(`nph_hint`): Evans > 0.3인데 해마가 정상 노인 범위면 "위축만으로 설명되지 않을 수 있음 → 수두증 소견 확인",
  해마도 작으면 "위축에 따른 뇌실 확대와 잘 맞음". 판독의 확인 목록에서 3개 이상이면 수두증 패턴 표시.
- 뇌량각 자동 측정은 시도했으나 넣지 않았다: SynthSeg에 후교련 위치·뇌 바깥 뇌척수액 라벨이 없어, 측정 조건에 따라
  ADNI 정상인 평균이 40°~106°로 흔들렸다. 대신 판독의 확인 목록 항목으로 둔다.

**Firestore**
| 컬렉션 | 문서 ID | 내용 |
|---|---|---|
| `ai_results` | series_uid | `summarize_result()` (부피, 보정 %, MTA 단면·비율, Evans, 설정, 시간), `nifti_path`, 실행자 |
| `ai_readings` | `{study_uid}_{series_uid}` | MTA 항목·제안 점수, 나이, 수두증 확인 목록, 메모, 판독의 uid·email. 트랜잭션에서 상태·잠금 재확인 후 저장 |

분할 결과·변환 NIfTI는 서버 `data/ai/<series_uid>/`에 저장한다 (git 제외).

## 데이터 관리
- `data/`, `results/`, `models/`는 커밋하지 않는다.
- ADNI 데이터는 DUA상 재배포 금지: GitHub 업로드·웹 다운로드 제공 금지.

## 11. 시연용 가상 증례 (`scripts/make_demo_cases.py`)

ADNI 영상은 약관상 웹 서버에 올릴 수 없어서, 웹 시연에서 MTA·Evans 경고가 실제로 뜨는 장면을 보여 줄 비정상 증례가 없다.
그래서 공개 샘플(Zenodo 7213153, CC BY 4.0, 정상 성인 1명)에 위축을 인위적으로 만든 DICOM 3세트를 만든다.

```bash
python scripts/make_demo_cases.py \
  --dicom <공개 샘플 DICOM 폴더> \
  --seg data/ai/<series_uid>/<series_uid>_synthseg.nii.gz \
  --out data/demo_cases          # data/는 gitignore → 저장소에 올라가지 않음
```

| 증례 | 만든 변화 | AI 결과 (SynthSeg, 맥) | 시연 장면 |
|---|---|---|---|
| 원본 | 없음 | 해마 0.79%, 측두각/해마 0.13, Evans 0.237 | 정상 |
| `hippo_atrophy` (78세) | 해마를 중심 쪽으로 줄이고 빈 자리·측두각을 뇌척수액으로 | 해마 **0.58%**, 비율 **0.44**, Evans 0.237 | MTA 비교에서 AD 쪽 |
| `ventricle_large` (76세) | 측뇌실을 백질·미상핵 쪽으로 6 mm 넓힘, 해마는 그대로 | 해마 0.74%, Evans **0.328** | "위축만으로는 설명되지 않을 수 있어 정상압 수두증 소견 확인" 안내 |
| `ad_like` (80세) | 위 두 가지를 함께 (뇌실 5 mm) | 해마 **0.54%**, 비율 **0.44**, Evans **0.308** | "위축에 따른 뇌실 확대와 잘 맞음" 안내 |

참고값: ADNI CN 해마 0.71%, 비율 0.28 / AD 해마 0.59%, 비율 0.55 (9절).

**만드는 방법과 시행착오**
- 처음에는 해마 일부를 제자리에서 뇌척수액 밝기로 바꿨는데, SynthSeg가 모양 정보로 **어두워진 자리까지 해마로 칠해서** 부피가 거의 줄지 않았다 (40% 지워도 −7%, 80% 지워도 그대로).
- 그래서 해마 조직을 실제로 옮기는 부드러운 변형(가우시안 가중 축소, 강도 0.4)으로 바꾸고, 빈 자리와 측두각 주변 3 mm만 뇌척수액으로 채웠다. 강도는 AD 평균과 비슷해지게 0.2~1.2 사이에서 골랐다 (1.2면 0.14%까지 줄어 비현실적).
- 모든 DICOM에 새 Study·Series·SOP UID, 환자 이름 `DEMO^…`, 설명에 `SIMULATED`, ImageComments에 "가상 영상, 진단용 아님"을 넣는다.

**한계**: 실제 알츠하이머 위축은 피질·백질도 함께 줄고 모양도 다르다. 이 증례는 **기능이 동작하는 장면을 보여 주는 용도**이며, 검증 결과(9절)에는 쓰지 않는다.

## 12. 이전 MRI와 비교: 달라진 해마 위치로 바로 이동 (`ai/longitudinal.py`)

판독의는 같은 환자의 이전 MRI와 현재 MRI를 나란히 띄우고 같은 위치를 손으로 맞춰 넘겨 본다.
AI 분석 화면 ②에서 **변화가 큰 해마 구간을 하단 바에 빨간 칸으로 표시**하고, 칸을 누르거나
"다음 빨간 칸 ▶"을 누르면 이전·현재 영상의 **같은 해마 위치 관상면**을 나란히 보여 준다.

**흐름**
1. 같은 익명 환자 코드(`patient_id`)이고 검사 날짜가 더 이른 MRI 시리즈를 찾는다 (`ai_service.prior_series`). 여러 개면 고른다.
2. 두 검사 모두 AI 분석(SynthSeg)이 끝나 있어야 한다. 분할 파일 `data/ai/<series_uid>/<series_uid>_synthseg.nii.gz`를 쓴다.
3. 각 검사에서 해마를 앞(머리)→뒤(꼬리) 12구간으로 나눠 구간별 해마·측두각 부피를 비교한다.
   **정합 없이** 해마 자체를 기준으로 위치를 맞추므로 머리 위치가 달라도 된다 (같은 사람이라 머리 크기 보정 없음).
4. 공개 규칙 (판독의 먼저 원칙): **판독 제출 전에는 "어디가 달라졌는지"(빨간 칸 위치)만**, 변화량 숫자와 1년당 변화율은
   제출 뒤에 보여 준다 (`ai_service.change_bins(visible=...)`). 볼 곳을 안내해 시간을 줄이되, 판단 값으로 끌고 가지 않기 위함.

**빨간 칸 기준** (진단 기준이 아니라 "먼저 볼 곳" 표시)
- 해마 감소: 구간 부피 20% 이상 **그리고** 0.05 mL 이상 감소 **그리고** 옆 구간과 평균해도 12% 이상 감소
- 측두각 확대: 같은 구간의 측두각 부피 0.08 mL 이상 증가

기준은 분할 잡음보다 크게 정했다. 같은 공개 샘플을 0.5·1.3 복셀 옮겨 다시 분석하면 구간 변화가 대부분 ±13% 이내,
끝 구간에서 한 번 −22%가 나왔다 → 이웃 구간 조건을 넣어 **잡음에서는 빨간 칸 0개**.

| 비교 (기준 → 추적) | 왼쪽 해마 | 오른쪽 해마 | 빨간 칸 |
|---|---|---|---|
| 같은 영상 0.5·1.3 복셀 이동 (잡음) | −1.5 ~ −2.6% | −3.0 ~ −4.6% | **0** |
| 시연 쌍: 3년 뒤 왼쪽 해마 머리만 위축 | −16.3% (1년당 −5.8%) | +0.1% | **왼쪽 머리 5칸만** |
| 해마 전체 위축 증례 (11절) | −26.8% | −26.0% | 17칸 (거의 전체) |

1년당 변화율 옆에는 문헌값(Barnes 2009 메타분석: 정상 노인 약 1.4%/년, 알츠하이머 약 4.7%/년)을 함께 보여 준다.

**시연 쌍 만들기**: `python scripts/make_demo_cases.py ... --cases long_baseline long_followup`
→ 환자 ID `DEMO-LONGITUDINAL`, 검사 날짜 2023-12-10 / 2026-12-10. 두 시리즈를 등록하고 둘 다 AI 분석하면 된다.

**한계**
- 장비·촬영 조건이 다른 두 검사는 분할 차이가 더 커질 수 있다 (잡음 시험은 같은 영상을 옮긴 것).
- 고개를 크게 숙이거나 든 영상은 해마 앞뒤 축이 기울어 구간 경계가 조금 어긋날 수 있다.
- 실제 환자의 추적 검사(ADNI 등)로는 아직 검증하지 않았다.
- 판독 전에 위치만 보여 줘도 "여기가 이상하다"는 유도는 약간 있다. 위치 안내의 시간 이득과 바꾼 선택이다.

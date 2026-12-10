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

## 4. DICOM → NIfTI 변환 (dcm2niix)
```bash
brew install dcm2niix   # Linux: apt install dcm2niix
dcm2niix -z y -b y -d 9 -f "%s_%d" -o data/nifti/<case> data/raw/<case>
```
`-d`는 하위 폴더 탐색 깊이 (기본 5). 깊은 폴더 구조의 DICOM은 9로 늘린다.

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
  "segmentation_path": "results/<case>/<T1>_synthseg.nii.gz",
  "volumes_ml": {"hippocampus_left": 4.287, "hippocampus_right": 4.587,
                 "ventricle_left": 10.522, "ventricle_right": 8.725, "...": "..."},
  "classification": {"available": false, "score": null},
  "mta": {
    "available": true,
    "slice": {"axis": 1, "slice_index": 106, "world_ap_mm": -12.8, "reference": "<입력 NIfTI>"},
    "index": {"left":  {"hippocampus_ml": 4.287, "inf_ventricle_ml": 0.856, "ratio": 0.2},
              "right": {"hippocampus_ml": 4.587, "inf_ventricle_ml": 0.509, "ratio": 0.111}},
    "scale": {"0": "위축 없음", "1": "맥락막 틈새만 넓어짐", "...": "..."}
  },
  "inference_time_sec": 66.5
}
```
- 실패 시: `{"status": "error", "message": "<원인>"}` (예외를 던지지 않음)
- `volumes_ml` 키: hippocampus / ventricle / inf_ventricle / cortex / white_matter / thalamus / amygdala 각 `_left`·`_right`, 그리고 `all_labels_total`
- 분할 영상은 1mm 등방성으로 출력되므로 원본 위에 겹칠 때는 affine 기준으로 리샘플링한다.

### mta (특화 기능 A: MTA 시각 평가 보조)
- `slice`: **입력 원본 영상 기준** MTA 평가용 관상면. 뷰어는 `axis` 축의 `slice_index`번 단면으로 이동하면 된다. 해마 몸통(좌우 해마 복셀의 앞뒤 좌표 중앙값)을 지나는 단면이다.
- `index`: 좌우 `하측뇌실(측두각) / 해마` 부피 비율. **참고 지표일 뿐이고 정상/이상 기준값은 아직 없다** (공개 데이터 분포로 정할 예정).
- `scale`: MTA 0~4점 기준 문장 (화면 표시용 요약, 논문 그림은 쓰지 않음).
- 화면 순서 제안: 단면 이동 → 검토자가 좌우 점수 입력·저장 → 그 뒤에 `index` 공개. 점수 입력 전에 AI 수치를 보여주지 않는다.
- 해마를 찾지 못하면 `{"available": false, "message": ...}` (분석 전체는 success 유지).
- 웹 환경에도 `nibabel`, `numpy`가 필요하다 (`ai/mta.py`는 TensorFlow 없이 동작).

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

## 데이터 관리
- `data/`, `results/`, `models/`는 커밋하지 않는다.
- ADNI 데이터는 DUA상 재배포 금지: GitHub 업로드·웹 다운로드 제공 금지.

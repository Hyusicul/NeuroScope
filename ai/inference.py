"""웹(팀원 담당)에서 호출하는 AI 분석 진입점."""
from __future__ import annotations

from pathlib import Path

from ai.dicom_converter import DicomConversionError, convert_series
from ai.evans import EvansError, evans_index
from ai.mta import ITEM_GRADES, MTA_ITEMS, MTA_SCALE, MTAError, find_mta_slice, mta_index
from ai.segmentation import SynthSegError, run_synthseg


def analyze_mri(nifti_path: str | Path, out_dir: str | Path = "results") -> dict:
    """뇌 MRI(NIfTI)를 분석해 웹 화면에 표시할 결과를 반환한다.

    반환 형식은 docs/ai-setup.md의 "analyze_mri 반환 형식" 참고.
    실패해도 예외를 던지지 않고 status="error"와 message를 반환한다.
    """
    try:
        seg = run_synthseg(nifti_path, out_dir)
    except SynthSegError as e:
        return {"status": "error", "message": str(e)}

    # MTA 시각 평가 보조: 원본 영상 기준 관상면 위치 + 참고 지표 (점수는 검토자가 입력)
    try:
        mta = {
            "available": True,
            "slice": find_mta_slice(seg.segmentation_path, reference_path=nifti_path),
            "index": mta_index(seg.volumes_ml),
            "scale": MTA_SCALE,
            # 검토자 입력 화면용: 항목별 등급(0~3)을 받아 ai.mta.mta_assessment()로 점수 제안
            "items": MTA_ITEMS,
            "item_grades": ITEM_GRADES,
        }
    except MTAError as e:
        mta = {"available": False, "message": str(e)}

    # Evans index: 측뇌실 전각 폭 / 두개 안쪽 폭 (0.3 초과 = 뇌실 확대)
    try:
        evans = {"available": True, **evans_index(seg.segmentation_path, reference_path=nifti_path)}
    except EvansError as e:
        evans = {"available": False, "message": str(e)}

    return {
        "status": "success",
        "model": seg.model,
        "segmentation_path": str(seg.segmentation_path),
        "volumes_ml": seg.volumes_ml,
        # 분류 모델은 학습 데이터(ADNI/OASIS) 확보 후 추가 예정
        "classification": {"available": False, "score": None},
        "mta": mta,
        "evans": evans,
        "inference_time_sec": seg.inference_time_sec,
    }


def analyze_dicom(dicom_dir: str | Path, out_dir: str | Path = "results") -> dict:
    """웹에 등록된 DICOM 시리즈 폴더를 NIfTI로 바꾼 뒤 analyze_mri를 실행한다.

    반환은 analyze_mri와 같고, 성공 시 변환한 파일 경로 "nifti_path"가 추가된다.
    """
    try:
        nifti = convert_series(dicom_dir, Path(out_dir) / "nifti")
    except DicomConversionError as e:
        return {"status": "error", "message": str(e)}
    result = analyze_mri(nifti, out_dir)
    if result["status"] == "success":
        result["nifti_path"] = str(nifti)
    return result

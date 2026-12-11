"""웹(팀원 담당)에서 호출하는 AI 분석 진입점."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ai.dicom_converter import DicomConversionError, convert_series
from ai.evans import EvansError, evans_index
from ai.nifti_check import NiftiCheckError, check_nifti
from ai.mta import ITEM_GRADES, MTA_ITEMS, MTA_SCALE, MTAError, find_mta_slice, mta_index
from ai.segmentation import SynthSegError, run_synthseg

logger = logging.getLogger(__name__)


# 부가 계산(MTA·Evans)에서 나올 수 있는 예외: 분할 결과가 이상하거나 좌표 계산 실패
_AUX_ERRORS = (MTAError, EvansError, ValueError, np.linalg.LinAlgError, OSError)


def _unexpected(e: Exception) -> dict:
    """예상하지 못한 오류도 웹이 멈추지 않도록 error 결과로 바꾼다 (원인은 로그에 남김)."""
    logger.exception("AI 분석 중 예상하지 못한 오류")
    return {"status": "error", "message": f"AI 분석 중 예상하지 못한 오류가 났습니다 ({type(e).__name__}: {e})"}


def analyze_mri(nifti_path: str | Path, out_dir: str | Path = "results") -> dict:
    """뇌 MRI(NIfTI)를 분석해 웹 화면에 표시할 결과를 반환한다.

    반환 형식은 docs/ai-setup.md의 "analyze_mri 반환 형식" 참고.
    실패해도 예외를 던지지 않고 status="error"와 message를 반환한다.
    - 입력 검사(손상 파일·잘못된 affine 등)를 SynthSeg 전에 먼저 한다.
    - MTA·Evans 계산이 실패해도 분할·부피 결과는 success로 돌려주고 해당 항목만 available=false.
    """
    try:
        return _analyze_mri(nifti_path, out_dir)
    except Exception as e:  # noqa: BLE001 — 웹 화면 전체가 멈추지 않게 하는 마지막 방어선
        return _unexpected(e)


def _analyze_mri(nifti_path: str | Path, out_dir: str | Path) -> dict:
    try:
        input_info = check_nifti(nifti_path)
    except NiftiCheckError as e:
        return {"status": "error", "message": str(e)}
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
    except _AUX_ERRORS as e:
        mta = {"available": False, "message": str(e)}

    # Evans index: 측뇌실 전각 폭 / 두개 안쪽 폭 (0.3 초과 = 뇌실 확대)
    try:
        evans = {"available": True, **evans_index(seg.segmentation_path, reference_path=nifti_path)}
    except _AUX_ERRORS as e:
        evans = {"available": False, "message": str(e)}

    return {
        "status": "success",
        "model": seg.model,
        "synthseg_settings": seg.settings,
        "input": input_info,
        "segmentation_path": str(seg.segmentation_path),
        "volumes_ml": seg.volumes_ml,
        # 머리 크기 보정: 사람마다 머리 크기가 달라 부피만으로는 비교가 어렵다
        # (ADNI AD·CN 60명에서 해마 AUC 0.81 → 보정 후 0.91)
        "volumes_pct": normalized_volumes(seg.volumes_ml),
        # 분류 모델은 학습 데이터(ADNI/OASIS) 확보 후 추가 예정
        "classification": {"available": False, "score": None},
        "mta": mta,
        "evans": evans,
        "inference_time_sec": seg.inference_time_sec,
    }


NORMALIZED_KEYS = ("hippocampus", "inf_ventricle", "ventricle")


def normalized_volumes(volumes_ml: dict) -> dict:
    """구조 부피 ÷ SynthSeg 전체 라벨 부피 × 100 (%). 좌·우·합계.

    전체 라벨 부피는 두개 안 부피(ICV)의 근사값이다 (뇌 바깥 뇌척수액 일부가 빠짐).
    """
    total = volumes_ml.get("all_labels_total")
    if not total or total <= 0:
        return {}
    out = {"reference": "all_labels_total", "reference_ml": round(total, 1)}
    for k in NORMALIZED_KEYS:
        left, right = volumes_ml.get(f"{k}_left"), volumes_ml.get(f"{k}_right")
        if left is None or right is None:
            continue
        out[f"{k}_left"] = round(left / total * 100, 4)
        out[f"{k}_right"] = round(right / total * 100, 4)
        out[f"{k}_total"] = round((left + right) / total * 100, 4)
    return out


def analyze_dicom(dicom_dir: str | Path, out_dir: str | Path = "results") -> dict:
    """웹에 등록된 DICOM 시리즈 폴더를 NIfTI로 바꾼 뒤 analyze_mri를 실행한다.

    반환은 analyze_mri와 같고, 성공 시 변환한 파일 경로 "nifti_path"가 추가된다.
    """
    try:
        nifti = convert_series(dicom_dir, Path(out_dir) / "nifti")
    except DicomConversionError as e:
        return {"status": "error", "message": str(e)}
    except Exception as e:  # noqa: BLE001 — 권한 오류 등도 웹이 멈추지 않게
        return _unexpected(e)
    result = analyze_mri(nifti, out_dir)
    if result["status"] == "success":
        result["nifti_path"] = str(nifti)
    return result

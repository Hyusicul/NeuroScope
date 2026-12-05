"""웹(팀원 담당)에서 호출하는 AI 분석 진입점."""
from __future__ import annotations

from pathlib import Path

from ai.mta import MTA_SCALE, MTAError, find_mta_slice, mta_index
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
        }
    except MTAError as e:
        mta = {"available": False, "message": str(e)}

    return {
        "status": "success",
        "model": seg.model,
        "segmentation_path": str(seg.segmentation_path),
        "volumes_ml": seg.volumes_ml,
        # 분류 모델은 학습 데이터(ADNI/OASIS) 확보 후 추가 예정
        "classification": {"available": False, "score": None},
        "mta": mta,
        "inference_time_sec": seg.inference_time_sec,
    }

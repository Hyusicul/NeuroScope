"""웹(팀원 담당)에서 호출하는 AI 분석 진입점."""
from __future__ import annotations

from pathlib import Path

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

    return {
        "status": "success",
        "model": seg.model,
        "segmentation_path": str(seg.segmentation_path),
        "volumes_ml": seg.volumes_ml,
        # 분류 모델은 학습 데이터(ADNI/OASIS) 확보 후 추가 예정
        "classification": {"available": False, "score": None},
        "inference_time_sec": seg.inference_time_sec,
    }

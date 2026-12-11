"""분석 전에 입력 NIfTI가 쓸 수 있는 파일인지 확인한다.

SynthSeg를 1분 넘게 돌린 뒤에 실패하지 않도록, 손상된 파일·잘못된 좌표 정보(affine)를
먼저 걸러 이유를 알려 준다. 웹은 오류 문장을 그대로 화면에 보여 주면 된다.
"""
from __future__ import annotations

import gzip
import zlib
from pathlib import Path

import nibabel as nib
import numpy as np

MIN_SIZE = 32                 # 한 축이 이보다 작으면 뇌 MRI 볼륨으로 보지 않음 (단면 몇 장짜리 등)
VOXEL_MM_RANGE = (0.1, 10.0)  # 복셀 간격이 이 범위를 벗어나면 단위·헤더 오류로 봄


class NiftiCheckError(ValueError):
    """분석할 수 없는 NIfTI."""


def check_nifti(path: str | Path) -> dict:
    """파일을 끝까지 읽어 보고 모양·좌표 정보를 검사한다.

    반환: {"shape", "voxel_mm", "axcodes", "obliquity_deg"} (화면 표시·기록용)
    """
    path = Path(path)
    if not path.is_file():
        raise NiftiCheckError(f"입력 파일이 없습니다: {path}")
    if not path.name.endswith((".nii", ".nii.gz")):
        raise NiftiCheckError(f"NIfTI(.nii/.nii.gz) 파일만 지원합니다: {path.name}")
    try:
        img = nib.load(str(path))
        data = np.asanyarray(img.dataobj)          # 압축을 끝까지 풀어 잘린 파일을 잡는다
    except (nib.filebasedimages.ImageFileError, EOFError, OSError, zlib.error,
            gzip.BadGzipFile, ValueError) as e:
        raise NiftiCheckError(f"NIfTI 파일을 읽을 수 없습니다 (손상되었거나 형식이 다름): "
                              f"{type(e).__name__}: {e}") from e

    shape = data.shape
    if len(shape) == 4 and shape[3] == 1:
        shape = shape[:3]
    if len(shape) != 3:
        raise NiftiCheckError(f"3차원 볼륨만 분석할 수 있습니다 (입력 모양: {data.shape}).")
    if min(shape) < MIN_SIZE:
        raise NiftiCheckError(f"볼륨이 너무 얇습니다 (모양 {shape}). 단면 몇 장이 아니라 3D 촬영 전체가 필요합니다.")
    if not np.issubdtype(data.dtype, np.number):
        raise NiftiCheckError(f"숫자가 아닌 영상 자료형입니다: {data.dtype}")
    if not np.all(np.isfinite(data)):
        raise NiftiCheckError("영상에 NaN 또는 무한대 값이 있습니다.")
    if float(np.ptp(data)) == 0:
        raise NiftiCheckError("영상 전체가 같은 값입니다 (빈 영상).")

    aff = img.affine
    if not np.all(np.isfinite(aff)):
        raise NiftiCheckError("좌표 정보(affine)에 NaN 또는 무한대 값이 있습니다.")
    lin = aff[:3, :3]
    voxel = np.sqrt((lin ** 2).sum(axis=0))
    if abs(np.linalg.det(lin)) < 1e-6 or np.any(voxel == 0):
        raise NiftiCheckError("좌표 정보(affine)가 잘못되었습니다 (축이 겹치거나 크기가 0).")
    lo, hi = VOXEL_MM_RANGE
    if np.any(voxel < lo) or np.any(voxel > hi):
        raise NiftiCheckError(f"복셀 간격이 비정상입니다: {np.round(voxel, 3).tolist()} mm "
                              f"(허용 {lo}~{hi} mm). 헤더 단위를 확인하세요.")
    return {
        "shape": [int(s) for s in shape],
        "voxel_mm": [round(float(v), 3) for v in voxel],
        "axcodes": "".join(nib.aff2axcodes(aff)),
        "obliquity_deg": round(obliquity_deg(aff), 1),
    }


def obliquity_deg(affine: np.ndarray) -> float:
    """영상 축이 표준 방향(좌우·앞뒤·위아래)에서 가장 많이 기운 각도 (도)."""
    lin = np.asarray(affine)[:3, :3]
    unit = lin / np.sqrt((lin ** 2).sum(axis=0))
    # 각 축이 가장 가까운 표준 축과 이루는 각
    cos = np.clip(np.abs(unit).max(axis=0), -1, 1)
    return float(np.degrees(np.arccos(cos)).max())


def axis_tilt_deg(affine: np.ndarray, axis: int, world_dir: int) -> float:
    """복셀 축 axis가 실제 방향 world_dir(0=R, 1=A, 2=S)과 이루는 각도 (도)."""
    col = np.asarray(affine)[:3, axis]
    return float(np.degrees(np.arccos(np.clip(abs(col[world_dir]) / np.linalg.norm(col), -1, 1))))

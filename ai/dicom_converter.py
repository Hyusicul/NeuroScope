"""DICOM 시리즈 폴더 → NIfTI 변환 (dcm2niix 사용).

웹(팀원 담당)은 등록한 영상을 data/dicom/<StudyInstanceUID>/<SeriesInstanceUID>/ 에
시리즈 하나씩 저장한다. 이 폴더를 그대로 받아 SynthSeg 입력용 .nii.gz 한 개로 바꾼다.

dcm2niix 위치: 환경 변수 DCM2NIIX가 있으면 그 경로, 없으면 PATH에서 찾는다.
설치: macOS `brew install dcm2niix`, Ubuntu `sudo apt install dcm2niix`
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path


class DicomConversionError(RuntimeError):
    """DICOM → NIfTI 변환 실패 (입력 없음, dcm2niix 없음, 결과가 하나가 아님 등)."""


def _find_dcm2niix() -> str:
    path = os.environ.get("DCM2NIIX") or shutil.which("dcm2niix")
    if not path or not Path(path).exists():
        raise DicomConversionError("dcm2niix를 찾지 못했습니다 (설치하거나 DCM2NIIX 환경 변수 설정).")
    return str(path)


def convert_series(dicom_dir: str | Path, out_dir: str | Path, *, name: str | None = None,
                   timeout_sec: int = 300) -> Path:
    """DICOM 시리즈 폴더 하나를 <out_dir>/<name>.nii.gz 로 변환하고 경로를 반환한다.

    - 폴더 안 파일만 읽고 하위 폴더는 보지 않는다 (시리즈 하나 = 폴더 하나 가정).
    - 결과가 여러 개면(에코가 여러 개인 MP2RAGE 등) 어느 것을 분석할지 정할 수 없으므로 오류.
    - name을 주지 않으면 폴더 이름(웹에서는 SeriesInstanceUID)을 쓴다.
    """
    dicom_dir = Path(dicom_dir).resolve()
    if not dicom_dir.is_dir():
        raise DicomConversionError(f"DICOM 폴더가 없습니다: {dicom_dir}")
    if not any(p.is_file() for p in dicom_dir.iterdir()):
        raise DicomConversionError(f"DICOM 폴더가 비어 있습니다: {dicom_dir}")

    dcm2niix = _find_dcm2niix()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    name = name or dicom_dir.name
    final = out_dir / f"{name}.nii.gz"

    # 임시 폴더에 먼저 만들어서 이전 결과 파일과 섞이지 않게 한다
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        cmd = [dcm2niix, "-z", "y", "-b", "y", "-d", "0", "-f", name, "-o", tmp, str(dicom_dir)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        except subprocess.TimeoutExpired as e:
            raise DicomConversionError(f"dcm2niix 실행 시간이 {timeout_sec}초를 넘었습니다.") from e

        outputs = sorted(Path(tmp).glob("*.nii.gz"))
        if proc.returncode != 0 or not outputs:
            tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-5:])
            raise DicomConversionError(f"dcm2niix 변환 실패 (code {proc.returncode}):\n{tail}")
        if len(outputs) > 1:
            names = ", ".join(p.name for p in outputs)
            raise DicomConversionError(f"한 폴더에서 NIfTI가 {len(outputs)}개 나왔습니다 ({names}). "
                                       "T1 시리즈 하나만 들어 있는 폴더를 선택하세요.")

        sidecar = outputs[0].with_name(outputs[0].name.removesuffix(".nii.gz") + ".json")
        shutil.move(str(outputs[0]), final)
        if sidecar.exists():  # 촬영 정보(JSON)는 있으면 같이 둔다
            shutil.move(str(sidecar), out_dir / f"{name}.json")
    return final

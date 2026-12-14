"""SynthSeg 뇌 구조 분할 실행과 부피 결과 정리.

SynthSeg은 오래된 TensorFlow 의존성 때문에 웹 앱과 같은 환경에 설치하지 않고,
별도 Python 환경(requirements-ai.txt)에서 하위 프로세스로 실행한다.

환경 변수
- SYNTHSEG_DIR:    SynthSeg 저장소 경로 (https://github.com/BBillot/SynthSeg)
- SYNTHSEG_PYTHON: SynthSeg 전용 환경의 python 실행 파일 경로
- SYNTHSEG_CROP:   (선택) 분석 영역 크기(mm). 기본 160, 0이면 SynthSeg 기본값(192)
- SYNTHSEG_FAST:   (선택) 1이면 후처리 일부 생략(--fast). 기본 1. 1/0·true/false·yes/no·on/off 외에는 거절
- SYNTHSEG_THREADS: (선택) CPU 스레드 수 1~16. 기본 4. run_synthseg(threads=...)로 직접 주면 그 값이 우선

메모리 (샘플 T1 156×256×256, 맥 측정): 기본 설정 최대 8.0 GiB / --crop 160 --fast 4.6 GiB.
JCloud 최대 사양이 메모리 4 GiB라 crop 160 + fast를 기본으로 한다 (스왑 필요).
스레드: 맥에서는 4·2·1 모두 최대 메모리가 같았지만, JCloud(Linux, RAM 3.8 GiB)에서는 4개가
std::bad_alloc으로 실패하고 1개는 성공했다 (106초, 2026-12-14, Issue #10). 스레드마다 작업 공간을
따로 잡아 순간 메모리가 커지는 것으로 추정한다. 그래서 서버는 SYNTHSEG_THREADS=1로 실행한다.
기본 설정 대비 해마 부피(CSV) +1.0%/+0.4%, 해마 Dice 0.97, Evans index·MTA 단면 동일 (docs/ai-setup.md).
"""
from __future__ import annotations

import csv
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

# SynthSeg CSV 열 이름 -> 웹에 넘길 키 (SynthSeg 1.0 기준, 부피 단위 mm³)
VOLUME_KEYS = {
    "left hippocampus": "hippocampus_left",
    "right hippocampus": "hippocampus_right",
    "left lateral ventricle": "ventricle_left",
    "right lateral ventricle": "ventricle_right",
    "left inferior lateral ventricle": "inf_ventricle_left",
    "right inferior lateral ventricle": "inf_ventricle_right",
    "left cerebral cortex": "cortex_left",
    "right cerebral cortex": "cortex_right",
    "left cerebral white matter": "white_matter_left",
    "right cerebral white matter": "white_matter_right",
    "left thalamus": "thalamus_left",
    "right thalamus": "thalamus_right",
    "left amygdala": "amygdala_left",
    "right amygdala": "amygdala_right",
}


class SynthSegError(RuntimeError):
    """SynthSeg 실행 실패 (환경 미설정, 입력 오류, 추론 실패)."""


@dataclass
class SegmentationResult:
    segmentation_path: Path
    volumes_csv_path: Path
    volumes_ml: dict[str, float]
    inference_time_sec: float
    model: str
    settings: dict | None = None     # 재현용 실행 설정 (crop, fast, threads)


DEFAULT_CROP = 160
DEFAULT_FAST = True
DEFAULT_THREADS = 4
MAX_THREADS = 16


_FLAG_VALUES = {"1": True, "true": True, "yes": True, "on": True,
                "0": False, "false": False, "no": False, "off": False}


def _setting_from_env() -> tuple[int | None, bool]:
    raw_crop = os.environ.get("SYNTHSEG_CROP", str(DEFAULT_CROP)).strip()
    raw_fast = os.environ.get("SYNTHSEG_FAST", "1" if DEFAULT_FAST else "0").strip()
    try:
        crop = int(raw_crop)
    except ValueError as e:
        raise SynthSegError(f"SYNTHSEG_CROP은 정수여야 합니다: {raw_crop!r}") from e
    if crop != 0 and not 96 <= crop <= 256:
        raise SynthSegError(f"SYNTHSEG_CROP은 0 또는 96~256이어야 합니다: {crop}")
    if crop % 32 != 0 and crop != 0:
        raise SynthSegError(f"SYNTHSEG_CROP은 32의 배수여야 합니다 (네트워크 구조): {crop}")
    fast = _FLAG_VALUES.get(raw_fast.lower())
    if fast is None:
        raise SynthSegError(f"SYNTHSEG_FAST는 1/0, true/false, yes/no, on/off 중 하나여야 합니다: {raw_fast!r}")
    return (crop or None), fast


def _threads(value: int | None) -> int:
    """직접 준 값이 있으면 그 값을, 없으면 SYNTHSEG_THREADS(기본 4)를 1~16 정수로 검사해 돌려준다."""
    if value is None:
        raw = os.environ.get("SYNTHSEG_THREADS", str(DEFAULT_THREADS)).strip()
        try:
            value = int(raw)
        except ValueError as e:
            raise SynthSegError(f"SYNTHSEG_THREADS는 정수여야 합니다: {raw!r}") from e
        source = "SYNTHSEG_THREADS"
    else:
        source = "threads"
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_THREADS:
        raise SynthSegError(f"{source}는 1~{MAX_THREADS} 정수여야 합니다: {value!r}")
    return value


def _env_path(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise SynthSegError(f"환경 변수 {name}가 설정되지 않았습니다 (docs/ai-setup.md 참고).")
    path = Path(value).expanduser()
    if not path.exists():
        raise SynthSegError(f"{name} 경로가 존재하지 않습니다: {path}")
    return path


def read_volumes_csv(csv_path: str | Path) -> dict[str, float]:
    """SynthSeg --vol CSV(첫 행 헤더, 둘째 행 값, mm³)를 mL 단위 dict로 바꾼다."""
    with open(csv_path, newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        raise SynthSegError(f"부피 CSV가 비어 있습니다: {csv_path}")
    header, values = rows[0][1:], rows[1][1:]  # 첫 열은 subject 이름
    raw = dict(zip(header, (float(v) for v in values)))
    volumes = {key: round(raw[col] / 1000.0, 3) for col, key in VOLUME_KEYS.items() if col in raw}
    volumes["all_labels_total"] = round(sum(raw.values()) / 1000.0, 3)
    return volumes


def run_synthseg(nifti_path: str | Path, out_dir: str | Path, *, threads: int | None = None,
                 v1: bool = True, timeout_sec: int = 900) -> SegmentationResult:
    """NIfTI 한 개를 SynthSeg로 분할하고 분할 영상과 부피를 반환한다."""
    # SynthSeg은 SYNTHSEG_DIR에서 실행되므로 상대 경로는 반드시 절대 경로로 바꾼다
    nifti_path = Path(nifti_path).resolve()
    if not nifti_path.is_file():
        raise SynthSegError(f"입력 파일이 없습니다: {nifti_path}")
    if not nifti_path.name.endswith((".nii", ".nii.gz")):
        raise SynthSegError(f"NIfTI(.nii/.nii.gz) 파일만 지원합니다: {nifti_path.name}")

    threads = _threads(threads)
    synthseg_dir = _env_path("SYNTHSEG_DIR")
    python = _env_path("SYNTHSEG_PYTHON")
    script = synthseg_dir / "scripts" / "commands" / "SynthSeg_predict.py"

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = nifti_path.name.removesuffix(".gz").removesuffix(".nii")
    seg_path = out_dir / f"{stem}_synthseg.nii.gz"
    vol_path = out_dir / f"{stem}_volumes.csv"

    cmd = [str(python), str(script), "--i", str(nifti_path), "--o", str(seg_path),
           "--vol", str(vol_path), "--cpu", "--threads", str(threads)]
    if v1:
        cmd.append("--v1")
    crop, fast = _setting_from_env()
    if crop:
        cmd += ["--crop", str(crop)]
    if fast:
        cmd.append("--fast")

    start = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=synthseg_dir, capture_output=True, text=True, timeout=timeout_sec)
    except subprocess.TimeoutExpired as e:
        raise SynthSegError(f"SynthSeg 실행 시간이 {timeout_sec}초를 넘었습니다.") from e
    elapsed = time.perf_counter() - start

    if proc.returncode != 0 or not seg_path.exists() or not vol_path.exists():
        tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-5:])
        raise SynthSegError(f"SynthSeg 실행 실패 (code {proc.returncode}):\n{tail}")

    return SegmentationResult(
        segmentation_path=seg_path,
        volumes_csv_path=vol_path,
        volumes_ml=read_volumes_csv(vol_path),
        inference_time_sec=round(elapsed, 1),
        model="SynthSeg 1.0" if v1 else "SynthSeg 2.0",
        settings={"crop": crop or 192, "fast": fast, "threads": threads},
    )

"""Evans index (측뇌실 전각 폭 / 두개 안쪽 폭) 자동 측정 보조.

정의: 축상면에서 좌우 측뇌실 전각(frontal horn) 바깥 벽 사이의 최대 폭을
      같은 단면의 두개 안쪽 최대 폭으로 나눈 값. 0.3보다 크면 뇌실 확대로 본다
      (정상압 수두증 감별에 쓰고, 알츠하이머병 위축에서도 커질 수 있음).

SynthSeg 분할로 계산하는 방법
- 전각: 측뇌실(4, 43) 중 시상(10, 49) 앞쪽 끝보다 앞에 있는 부분
- 전각 폭: 같은 축상면·같은 앞뒤 위치(한 줄)에서 가장 왼쪽~가장 오른쪽 전각 복셀 거리
  (단면에서 10복셀 미만으로 떨어진 조각은 분할 잡음으로 보고 뺌)
- 두개 폭: 같은 축상면에서 분할된 머리 안 구조 전체(라벨 > 0)의 좌우 최대 폭

한계: SynthSeg는 뼈를 나누지 않고 뇌 바깥 뇌척수액도 일부만 잡으므로 "두개 안쪽 폭"이
실제보다 조금 작게 잡혀 Evans index가 약간 크게 나올 수 있다. 화면에는 측정선 위치를 함께
보여 주고, 검토자가 원본에서 직접 잰 값으로 바꿀 수 있게 한다.
"""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from .mta import OBLIQUE_WARN_DEG
from .nifti_check import axis_tilt_deg

LATERAL_VENTRICLE = (4, 43)
THALAMUS = (10, 49)
EVANS_CUTOFF = 0.3
# 화면에 그대로 보여 줄 해석 문장. 0.3 기준은 고령자를 고려한 값이 아니어서
# 70~85세 정상인에서도 자주 넘는다 (ADNI 검증: docs/ai-setup.md "Evans 해석" 참고).
# 그래서 "수두증"이라고 단정하지 않고 원인 감별에 필요한 확인 사항을 함께 안내한다.
EVANS_NOTE_ABOVE = ("뇌실 확대 소견 (Evans index > 0.3). 고령에서는 뇌 위축으로도 흔히 보이며, "
                    "이 값만으로 수두증과 위축을 구별할 수 없습니다. 걸음 장애·소변 실수·인지 저하가 "
                    "함께 있거나 정수리 쪽 뇌 고랑이 좁아져 있으면 정상압 수두증을 확인하세요.")
EVANS_NOTE_NORMAL = "Evans index 0.3 이하: 뇌실 확대 소견 없음."


class EvansError(ValueError):
    """Evans index를 계산할 수 없음 (뇌실·시상 라벨 없음 등)."""


def _canonical(seg_path: str | Path):
    img = nib.as_closest_canonical(nib.load(str(seg_path)))   # 축 = (R, A, S)
    zooms = np.asarray(img.header.get_zooms()[:3], dtype=float)
    return img, np.asarray(img.dataobj).astype(np.int32), zooms


MIN_HORN_PIECE = 10   # 단면에서 이보다 작은 전각 조각(분할 잡음)은 폭 측정에서 뺀다 (복셀 수)


def _drop_small_pieces(mask2d: np.ndarray, min_size: int) -> np.ndarray:
    """8방향으로 이어진 조각 중 min_size보다 작은 것을 지운다 (numpy만 사용, 작은 단면용)."""
    out = np.zeros_like(mask2d, dtype=bool)
    seen = np.zeros_like(mask2d, dtype=bool)
    rows, cols = mask2d.shape
    for start in zip(*np.nonzero(mask2d)):
        if seen[start]:
            continue
        stack, piece = [start], []
        seen[start] = True
        while stack:
            r, c = stack.pop()
            piece.append((r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and mask2d[nr, nc] and not seen[nr, nc]:
                        seen[nr, nc] = True
                        stack.append((nr, nc))
        if len(piece) >= min_size:
            out[tuple(np.array(piece).T)] = True
    return out


def _row_extent(mask2d: np.ndarray) -> tuple[int, int, int, int]:
    """(R, A) 단면에서 A 줄마다 R 방향 폭을 재서 가장 넓은 줄: (폭 복셀 수, A 번호, R 시작, R 끝)."""
    best = (0, -1, -1, -1)
    for a in np.flatnonzero(mask2d.any(axis=0)):
        r = np.flatnonzero(mask2d[:, a])
        width = int(r[-1] - r[0] + 1)
        if width > best[0]:
            best = (width, int(a), int(r[0]), int(r[-1]))
    return best


def evans_index(seg_path: str | Path, reference_path: str | Path | None = None) -> dict:
    """SynthSeg 분할에서 Evans index를 계산한다.

    반환:
      evans_index, frontal_horn_mm, inner_skull_mm, above_cutoff(>0.3),
      interpretation: 화면 표시용 해석 문장 (수두증을 단정하지 않음)
      slice: 측정한 축상면 위치 (reference_path를 주면 그 영상의 축·번호)
      lines: 측정선 양 끝의 실제 좌표(mm, RAS) — 화면에 선을 그릴 때 사용
    """
    img, lab, zooms = _canonical(seg_path)
    if not np.allclose(zooms[0], zooms[1]):
        raise EvansError(f"좌우·앞뒤 복셀 간격이 달라 폭을 비교할 수 없습니다: {zooms}")
    vent = np.isin(lab, LATERAL_VENTRICLE)
    thal = np.isin(lab, THALAMUS)
    if not vent.any():
        raise EvansError("분할 결과에 측뇌실 라벨(4, 43)이 없습니다.")
    if not thal.any():
        raise EvansError("분할 결과에 시상 라벨(10, 49)이 없어 전각 범위를 정할 수 없습니다.")

    a_front_of_thalamus = int(np.flatnonzero(thal.any(axis=(0, 2))).max())
    horns = vent.copy()
    horns[:, :a_front_of_thalamus + 1, :] = False
    if not horns.any():
        raise EvansError("시상보다 앞쪽에 측뇌실이 없어 전각을 찾지 못했습니다.")
    head = lab > 0

    best = None
    for s in np.flatnonzero(horns.any(axis=(0, 1))):
        horn = _row_extent(_drop_small_pieces(horns[:, :, s], MIN_HORN_PIECE))
        if horn[0] == 0:
            continue
        # 두 전각(좌우)이 모두 있는 줄만 의미가 있다: 가운데를 넘어가야 함
        mid = np.flatnonzero(head[:, :, s].any(axis=1))
        if len(mid) == 0:
            continue
        center = (mid[0] + mid[-1]) / 2
        if not (horn[2] < center < horn[3]):
            continue
        skull = _row_extent(head[:, :, s])
        if best is None or horn[0] > best["horn"][0]:
            best = {"s": int(s), "horn": horn, "skull": skull}
    if best is None:
        raise EvansError("좌우 전각이 함께 보이는 축상면을 찾지 못했습니다.")

    px = float(zooms[0])
    horn_mm = best["horn"][0] * px
    skull_mm = best["skull"][0] * px
    ratio = horn_mm / skull_mm

    def world(r, a, s):
        return [round(float(v), 2) for v in nib.affines.apply_affine(img.affine, [r, a, s])]

    s = best["s"]
    # 폭은 바깥 복셀의 바깥 모서리끼리 잰 값(복셀 수 × 간격)이므로, 측정선도 복셀 중심이 아니라
    # 양 끝 복셀의 바깥 모서리(±0.5칸)에 놓아 선 길이 = 측정값이 되게 한다 (PR #9 리뷰 4-2)
    lines = {
        "frontal_horn": [world(best["horn"][2] - 0.5, best["horn"][1], s),
                         world(best["horn"][3] + 0.5, best["horn"][1], s)],
        "inner_skull": [world(best["skull"][2] - 0.5, best["skull"][1], s),
                        world(best["skull"][3] + 0.5, best["skull"][1], s)],
    }
    return {
        "evans_index": round(ratio, 3),
        "frontal_horn_mm": round(horn_mm, 1),
        "inner_skull_mm": round(skull_mm, 1),
        "cutoff": EVANS_CUTOFF,
        "above_cutoff": ratio > EVANS_CUTOFF,
        "interpretation": EVANS_NOTE_ABOVE if ratio > EVANS_CUTOFF else EVANS_NOTE_NORMAL,
        "slice": _slice_in(reference_path or seg_path,
                           np.mean(lines["frontal_horn"], axis=0)),
        "lines": lines,
        "method": "SynthSeg 자동 측정 (두개 폭은 분할된 머리 안 구조 폭으로 근사)",
    }


def _slice_in(ref_path: str | Path, world_point) -> dict:
    """측정 지점(전각 측정선 가운데, RAS mm)을 지나는 기준 영상의 축상면 (축, 번호).

    실제 좌표 한 점을 원본 affine 역행렬로 바꾸므로 비스듬한 영상에서도 측정 지점을 지나는
    단면을 고른다. 단면이 진짜 축상면에서 기운 각도는 tilt_deg로 알려 준다.
    """
    ref = nib.load(str(ref_path))
    axcodes = nib.aff2axcodes(ref.affine)
    axis = next((i for i, c in enumerate(axcodes) if c in ("S", "I")), None)
    if axis is None:
        raise EvansError(f"기준 영상에서 위아래 방향 축을 찾지 못했습니다: {axcodes}")
    vox = nib.affines.apply_affine(np.linalg.inv(ref.affine), np.asarray(world_point, float))
    index = int(np.clip(np.rint(vox[axis]), 0, ref.shape[axis] - 1))
    tilt = axis_tilt_deg(ref.affine, axis, 2)
    return {"axis": axis, "slice_index": index, "world_si_mm": round(float(world_point[2]), 1),
            "reference": str(ref_path), "tilt_deg": round(tilt, 1), "oblique": tilt > OBLIQUE_WARN_DEG}

"""MTA(내측 측두엽 위축) 시각 평가 보조.

특화 기능 A "시각 평가 척도 보조 화면"에서 쓰는 계산을 모아 둔다.
- find_mta_slice: SynthSeg 해마 마스크로 MTA 평가용 관상면 위치를 찾는다.
- mta_index:      좌우 하측뇌실(측두각)/해마 부피 비율을 계산한다.

점수는 검토자가 매기고, 여기서 나오는 값은 화면 이동과 참고 의견에만 쓴다.
SynthSeg 분할 결과(1mm 등방성)와 원본 영상은 격자가 다를 수 있으므로
위치는 항상 실제 좌표(RAS, mm)를 거쳐 원본 영상의 복셀 번호로 바꾼다.
"""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from .nifti_check import axis_tilt_deg

# FreeSurfer 라벨 번호 (SynthSeg 출력)
HIPPOCAMPUS_LABELS = {"left": 17, "right": 53}

# MTA 척도 0~4점 기준 (Scheltens 척도를 화면 표시용으로 요약한 문장, 원문 그림은 쓰지 않음)
MTA_SCALE = {
    0: "위축 없음",
    1: "맥락막 틈새만 넓어짐",
    2: "맥락막 틈새와 측두각이 함께 넓어짐",
    3: "해마 높이가 중간 정도 줄어듦",
    4: "해마 부피가 심하게 줄어듦",
}


# 이 각도보다 기울어진 단면이면 "비스듬한 영상" 경고 (관상면 재구성 권장)
OBLIQUE_WARN_DEG = 10.0


class MTAError(ValueError):
    """MTA 보조 계산 실패 (분할 결과에 해마가 없음 등)."""


def find_mta_slice(seg_path: str | Path, reference_path: str | Path | None = None) -> dict:
    """해마 몸통을 지나는 관상면 위치를 찾는다.

    좌우 해마 복셀의 앞뒤(A-P) 좌표 중앙값을 해마 몸통 위치로 본다.
    reference_path(원본 MRI)를 주면 그 영상의 복셀 번호로 바꿔 반환한다.
    주지 않으면 분할 영상 기준으로 반환한다.

    반환: {"axis": 관상면을 넘기는 복셀 축(0/1/2), "slice_index": 해당 축의 번호,
          "world_ap_mm": 앞뒤 좌표(mm, +가 앞쪽), "reference": 기준 영상 경로,
          "tilt_deg": 단면이 진짜 관상면에서 기운 각도, "oblique": 10도 초과 여부}

    비스듬한 영상도 해마 중심의 실제 좌표를 원본 affine 역행렬로 바꾸므로, 고른 단면은
    해마 중심을 지난다. 다만 단면 자체가 기울어 있으므로 tilt_deg로 알려 준다.
    """
    seg = nib.load(str(seg_path))
    labels = np.asarray(seg.dataobj)
    ijk = np.argwhere(np.isin(labels, list(HIPPOCAMPUS_LABELS.values())))
    if len(ijk) == 0:
        raise MTAError(f"분할 결과에 해마 라벨(17, 53)이 없습니다: {seg_path}")

    world = nib.affines.apply_affine(seg.affine, ijk)
    target = np.median(world, axis=0)  # 해마 덩어리 중심 근처의 실제 좌표 (R, A, S)

    ref_path = Path(reference_path) if reference_path is not None else Path(seg_path)
    ref = seg if reference_path is None else nib.load(str(ref_path))
    axcodes = nib.aff2axcodes(ref.affine)
    axis = next((i for i, c in enumerate(axcodes) if c in ("A", "P")), None)
    if axis is None:
        raise MTAError(f"기준 영상에서 앞뒤 방향 축을 찾지 못했습니다: {axcodes}")

    vox = nib.affines.apply_affine(np.linalg.inv(ref.affine), target)
    size = ref.shape[axis]
    index = int(np.clip(np.rint(vox[axis]), 0, size - 1))
    tilt = axis_tilt_deg(ref.affine, axis, 1)
    return {
        "axis": axis,
        "slice_index": index,
        "world_ap_mm": round(float(target[1]), 1),
        "reference": str(ref_path),
        # 비스듬히 촬영한 영상: 복셀 단면이 진짜 관상면에서 기운 각도. 해마 중심은 이 단면 위에 있지만
        # 단면 자체가 기울어 MTA 판정이 달라질 수 있으므로 화면에 경고를 띄운다.
        "tilt_deg": round(tilt, 1),
        "oblique": tilt > OBLIQUE_WARN_DEG,
    }


def mta_index(volumes_ml: dict[str, float]) -> dict[str, dict]:
    """좌우 하측뇌실(측두각) 부피 / 해마 부피 비율.

    MTA 척도가 보는 측두각 확대와 해마 위축을 한 숫자로 합친 참고 지표다.
    정상/이상 기준값은 공개 데이터 분포로 정하기 전까지 두지 않는다.
    """
    result = {}
    for side in ("left", "right"):
        hippo = volumes_ml.get(f"hippocampus_{side}")
        inf_lv = volumes_ml.get(f"inf_ventricle_{side}")
        ratio = round(inf_lv / hippo, 3) if hippo and inf_lv is not None else None
        result[side] = {"hippocampus_ml": hippo, "inf_ventricle_ml": inf_lv, "ratio": ratio}
    return result


# ---------------------------------------------------------------------------
# 항목별 평가 → MTA 점수
#
# MTA 척도는 관상면 한 장에서 세 가지를 본다 (Scheltens 1992 표를 요약).
#   점수 | 맥락막 틈새 폭 | 측두각 폭 | 해마 높이
#    0   |  정상          |  정상     |  정상
#    1   |  ↑             |  정상     |  정상
#    2   |  ↑↑            |  ↑        |  ↓
#    3   |  ↑↑↑           |  ↑↑       |  ↓↓
#    4   |  ↑↑↑           |  ↑↑↑      |  ↓↓↓
# 검토자는 항목마다 0(정상)~3(심함)을 고르고, 점수는 이 표로 계산한다.
# 계산된 점수는 제안값이며 최종 점수는 검토자가 확정한다.
# ---------------------------------------------------------------------------
MTA_ITEMS = {
    "choroid_fissure": "맥락막 틈새 폭 (넓어짐)",
    "temporal_horn": "측두각 폭 (넓어짐)",
    "hippocampal_height": "해마 높이 (줄어듦)",
}
ITEM_GRADES = {0: "정상", 1: "약간", 2: "중간", 3: "심함"}

# 항목 등급 → 그 항목이 가리키는 점수 (가능한 범위). 표에서 한 등급이 두 점수에 걸치면 범위로 둔다.
_ITEM_TO_SCORE = {
    "choroid_fissure": {0: (0, 0), 1: (1, 1), 2: (2, 2), 3: (3, 4)},
    "temporal_horn": {0: (0, 1), 1: (2, 2), 2: (3, 3), 3: (4, 4)},
    "hippocampal_height": {0: (0, 1), 1: (2, 2), 2: (3, 3), 3: (4, 4)},
}

# 나이별 비정상 기준 (흔히 쓰는 기준: 75세 미만 ≥2, 75세 이상 ≥3). 좌우 중 높은 점수로 판단.
AGE_CUTOFFS = ((75, 2), (200, 3))


def mta_score_from_items(items: dict[str, int]) -> dict:
    """항목별 등급(0~3)으로 MTA 점수(0~4)를 제안한다.

    - 세 항목이 가리키는 점수 범위가 겹치면 그 안에서 가장 높은 점수를 제안한다.
    - 겹치지 않으면(예: 해마는 심하게 줄었는데 측두각은 정상) 가장 높은 쪽을 제안하고
      consistent=False로 표시해 검토자가 다시 보게 한다.
    """
    missing = set(MTA_ITEMS) - set(items)
    if missing:
        raise MTAError(f"MTA 항목이 빠졌습니다: {', '.join(sorted(missing))}")
    ranges = {}
    for k in MTA_ITEMS:
        g = items[k]
        if isinstance(g, bool) or not isinstance(g, (int, np.integer)) or g not in ITEM_GRADES:
            raise MTAError(f"{MTA_ITEMS[k]} 등급은 0~3 정수여야 합니다: {g!r}")
        ranges[k] = _ITEM_TO_SCORE[k][int(g)]
    lo = max(r[0] for r in ranges.values())
    hi = min(r[1] for r in ranges.values())
    consistent = lo <= hi
    score = hi if consistent else max(r[1] for r in ranges.values())
    note = "" if consistent else (
        "항목끼리 가리키는 점수가 서로 다릅니다 ("
        + ", ".join(f"{MTA_ITEMS[k].split(' (')[0]} {r[0]}~{r[1]}점" if r[0] != r[1]
                    else f"{MTA_ITEMS[k].split(' (')[0]} {r[0]}점" for k, r in ranges.items())
        + "). 가장 높은 점수를 제안했으니 단면을 다시 확인하세요.")
    return {"score": score, "consistent": consistent, "item_ranges": ranges,
            "description": MTA_SCALE[score], "note": note}


def mta_cutoff(age: int | float | None) -> int | None:
    """나이에 맞는 비정상 기준 점수. 나이를 모르면 None."""
    if age is None:
        return None
    if not (0 < float(age) < 130):
        raise MTAError(f"나이가 올바르지 않습니다: {age}")
    return next(c for limit, c in AGE_CUTOFFS if age < limit)


def mta_assessment(left: dict[str, int], right: dict[str, int], age: int | float | None = None) -> dict:
    """좌우 항목 평가 → 좌우 제안 점수와 나이 기준 비교."""
    res = {"left": mta_score_from_items(left), "right": mta_score_from_items(right)}
    cutoff = mta_cutoff(age)
    worst = max(res["left"]["score"], res["right"]["score"])
    res["cutoff"] = cutoff
    res["above_cutoff"] = None if cutoff is None else worst >= cutoff
    res["asymmetry"] = abs(res["left"]["score"] - res["right"]["score"])
    return res

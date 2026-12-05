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


class MTAError(ValueError):
    """MTA 보조 계산 실패 (분할 결과에 해마가 없음 등)."""


def find_mta_slice(seg_path: str | Path, reference_path: str | Path | None = None) -> dict:
    """해마 몸통을 지나는 관상면 위치를 찾는다.

    좌우 해마 복셀의 앞뒤(A-P) 좌표 중앙값을 해마 몸통 위치로 본다.
    reference_path(원본 MRI)를 주면 그 영상의 복셀 번호로 바꿔 반환한다.
    주지 않으면 분할 영상 기준으로 반환한다.

    반환: {"axis": 관상면을 넘기는 복셀 축(0/1/2), "slice_index": 해당 축의 번호,
          "world_ap_mm": 앞뒤 좌표(mm, +가 앞쪽), "reference": 기준 영상 경로}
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
    return {
        "axis": axis,
        "slice_index": index,
        "world_ap_mm": round(float(target[1]), 1),
        "reference": str(ref_path),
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

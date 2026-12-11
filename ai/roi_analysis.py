"""ROI(관심 영역) 분석.

ROI는 두 가지 방식으로 받는다.
- 직접 그리기: 뷰어 단면 위의 사각형 {"x", "y", "w", "h"} (x=열, y=행, 픽셀 단위)
- 구조 기반:   SynthSeg 라벨(해마 17/53 등)을 원본 단면 격자로 옮겨 그대로 ROI로 사용

계산: 픽셀 수, 넓이(mm²), 평균, 표준편차, 분산, 최솟값·최댓값, 중앙값, 히스토그램,
처리 전후 비교, 두 ROI 사이 CNR(대비 대 잡음비).

주의: MRI 밝기는 CT의 HU 같은 절대 단위가 아니다. ROI 수치는 같은 영상 안에서만 비교한다.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# SynthSeg(FreeSurfer) 라벨 묶음 — 구조 기반 ROI 이름
LABEL_GROUPS: dict[str, tuple[int, ...]] = {
    "hippocampus_left": (17,),
    "hippocampus_right": (53,),
    "hippocampus": (17, 53),
    "inf_ventricle_left": (5,),
    "inf_ventricle_right": (44,),
    "inf_ventricle": (5, 44),
    "lateral_ventricle": (4, 43),
    "white_matter": (2, 41),
    "cortex": (3, 42),
    "csf": (24,),
}


class ROIError(ValueError):
    """잘못된 ROI (영상 밖, 크기 0, 비어 있는 라벨 등)."""


def _image2d(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 2 or arr.size == 0:
        raise ROIError(f"2D 단면이 필요합니다 (입력 크기: {arr.shape}).")
    return arr


def rect_mask(shape: tuple[int, int], roi: dict) -> np.ndarray:
    """사각형 ROI → bool 마스크. 영상 밖으로 나가거나 크기가 0이면 거절한다."""
    missing = {"x", "y", "w", "h"} - set(roi)
    if missing:
        raise ROIError(f"ROI에 {', '.join(sorted(missing))} 값이 없습니다.")
    vals = {}
    for k in ("x", "y", "w", "h"):
        v = roi[k]
        if isinstance(v, bool) or not isinstance(v, (int, np.integer, float, np.floating)) or float(v) != int(v):
            raise ROIError(f"ROI {k}는 정수 픽셀 값이어야 합니다: {v!r}")
        vals[k] = int(v)
    x, y, w, h = vals["x"], vals["y"], vals["w"], vals["h"]
    if w <= 0 or h <= 0:
        raise ROIError(f"ROI 크기가 0 이하입니다 (w={w}, h={h}).")
    rows, cols = shape
    if x < 0 or y < 0 or x + w > cols or y + h > rows:
        raise ROIError(f"ROI가 영상 밖으로 나갑니다: x={x}~{x + w}, y={y}~{y + h} "
                       f"(영상 가로 {cols}, 세로 {rows}).")
    mask = np.zeros(shape, bool)
    mask[y:y + h, x:x + w] = True
    return mask


def label_mask(label_slice: Any, group: str | tuple[int, ...] | list[int]) -> np.ndarray:
    """라벨 단면에서 구조 기반 ROI 마스크를 만든다. group은 LABEL_GROUPS 이름 또는 라벨 번호 목록."""
    labels = _image2d(label_slice)
    if isinstance(group, str):
        if group not in LABEL_GROUPS:
            raise ROIError(f"알 수 없는 구조 이름: {group} (가능: {', '.join(LABEL_GROUPS)})")
        ids = LABEL_GROUPS[group]
    else:
        ids = tuple(int(i) for i in group)
    mask = np.isin(labels, ids)
    if not mask.any():
        raise ROIError(f"이 단면에는 {group} 영역(라벨 {list(ids)})이 없습니다. 다른 단면을 고르세요.")
    return mask


def labels_for_slice(seg_path: str | Path, ref_path: str | Path, axis: int, index: int) -> np.ndarray:
    """SynthSeg 분할(1mm 격자)을 원본 영상의 한 단면 격자로 옮긴다 (최근접 이웃).

    반환 배열은 np.take(원본 데이터, index, axis)와 같은 모양이라 바로 겹쳐 쓸 수 있다.
    같은 검사(같은 촬영 좌표계)의 다른 시퀀스(FLAIR 등)에도 쓸 수 있다.
    """
    import nibabel as nib

    seg = nib.load(str(seg_path))
    ref = nib.load(str(ref_path))
    if axis not in (0, 1, 2) or not (0 <= index < ref.shape[axis]):
        raise ROIError(f"단면 위치가 영상 범위 밖입니다: axis={axis}, index={index}, 크기={ref.shape[:3]}")
    grids = [np.arange(n) for n in ref.shape[:3]]
    grids[axis] = np.array([index])
    ijk = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, 3)
    to_seg = np.linalg.inv(seg.affine) @ ref.affine
    seg_ijk = np.rint(nib.affines.apply_affine(to_seg, ijk)).astype(int)
    inside = np.all((seg_ijk >= 0) & (seg_ijk < np.array(seg.shape[:3])), axis=1)
    data = np.asarray(seg.dataobj)
    out = np.zeros(len(ijk), dtype=np.int32)
    out[inside] = data[tuple(seg_ijk[inside].T)]
    shape = [n for i, n in enumerate(ref.shape[:3]) if i != axis]
    return out.reshape(shape)


def dilate(mask: Any, px: int) -> np.ndarray:
    """8방향으로 px픽셀 팽창 (numpy만 사용)."""
    m = np.asarray(mask).astype(bool)
    for _ in range(max(int(px), 0)):
        g = m.copy()
        g[1:] |= m[:-1]; g[:-1] |= m[1:]; g[:, 1:] |= m[:, :-1]; g[:, :-1] |= m[:, 1:]
        g[1:, 1:] |= m[:-1, :-1]; g[1:, :-1] |= m[:-1, 1:]; g[:-1, 1:] |= m[1:, :-1]; g[:-1, :-1] |= m[1:, 1:]
        m = g
    return m


def white_matter_core(label_slice: Any, cortex_margin_px: int = 2) -> np.ndarray:
    """백질 마스크에서 피질(회색질)과 가까운 띠만 뺀다.

    FLAIR에서 회색질은 백질보다 밝아서, 분할 경계가 1~2픽셀만 어긋나도 피질이 백질 고신호
    후보로 잡힌다(부분 용적 효과). 마스크 전체를 깎으면 뇌실 옆(뇌실 주변 고신호 자리)까지
    지워지므로, 피질 쪽 경계만 깎고 뇌실 쪽은 남긴다.
    """
    labels = _image2d(label_slice)
    wm = label_mask(labels, "white_matter")
    near_cortex = dilate(np.isin(labels, LABEL_GROUPS["cortex"]), cortex_margin_px)
    core = wm & ~near_cortex
    if not core.any():
        raise ROIError(f"피질에서 {cortex_margin_px}픽셀 떨어진 백질이 이 단면에 없습니다.")
    return core


def roi_stats(image: Any, mask: Any, *, pixel_area_mm2: float | None = None,
              bins: int = 32, value_range: tuple[float, float] | None = None) -> dict:
    """ROI 안 픽셀 값의 통계와 히스토그램.

    value_range를 주면 히스토그램 구간을 고정한다 (처리 전후를 같은 구간으로 비교할 때).
    """
    img = _image2d(image)
    m = np.asarray(mask)
    if m.shape != img.shape:
        raise ROIError(f"ROI 마스크 크기 {m.shape}가 영상 크기 {img.shape}와 다릅니다.")
    m = m.astype(bool)
    vals = img[m].astype(np.float64)
    if vals.size == 0:
        raise ROIError("ROI 안에 픽셀이 없습니다.")
    if not np.all(np.isfinite(vals)):
        raise ROIError("ROI 안에 NaN 또는 무한대 값이 있습니다.")
    counts, edges = np.histogram(vals, bins=bins, range=value_range)
    out = {
        "n_pixels": int(vals.size),
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "var": float(vals.var()),
        "min": float(vals.min()),
        "max": float(vals.max()),
        "median": float(np.median(vals)),
        "histogram": {"counts": counts.tolist(), "edges": [float(e) for e in edges]},
    }
    if pixel_area_mm2 is not None:
        out["area_mm2"] = round(vals.size * float(pixel_area_mm2), 2)
    return out


def compare(before: Any, after: Any, mask: Any, **kwargs) -> dict:
    """같은 ROI에서 처리 전(before)·후(after) 통계 비교. 히스토그램 구간은 둘을 합친 범위로 고정."""
    b, a = _image2d(before), _image2d(after)
    if b.shape != a.shape:
        raise ROIError(f"처리 전후 영상 크기가 다릅니다: {b.shape} vs {a.shape}")
    m = np.asarray(mask).astype(bool)
    if m.shape == b.shape and m.any() and "value_range" not in kwargs:
        kwargs["value_range"] = (float(min(b[m].min(), a[m].min())), float(max(b[m].max(), a[m].max())))
    sb = roi_stats(b, m, **kwargs)
    sa = roi_stats(a, m, **kwargs)
    return {
        "before": sb,
        "after": sa,
        "delta_mean": sa["mean"] - sb["mean"],
        "std_ratio": (sa["std"] / sb["std"]) if sb["std"] > 0 else None,
    }


def cnr(image: Any, mask_a: Any, mask_b: Any, noise_mask: Any = None) -> dict:
    """대비 대 잡음비 CNR = |평균A − 평균B| / σ.

    σ: noise_mask(균일한 영역, 예: 백질)의 표준편차. 없으면 A·B 표준편차의 제곱평균근.
    """
    img = _image2d(image)
    sa = roi_stats(img, mask_a)
    sb = roi_stats(img, mask_b)
    if noise_mask is not None:
        sigma = roi_stats(img, noise_mask)["std"]
        how = "noise_roi"
    else:
        sigma = float(np.sqrt((sa["std"] ** 2 + sb["std"] ** 2) / 2))
        how = "pooled"
    if sigma <= 0:
        raise ROIError("잡음 표준편차가 0이라 CNR을 계산할 수 없습니다 (균일한 영역이 아닌 ROI를 고르세요).")
    return {
        "cnr": abs(sa["mean"] - sb["mean"]) / sigma,
        "mean_a": sa["mean"], "mean_b": sb["mean"], "sigma": sigma, "sigma_from": how,
    }


def edge_strength(image: Any, mask: Any) -> float:
    """ROI 안 경계 세기 (밝기 기울기 크기의 평균). 평활화가 경계를 얼마나 지웠는지 비교할 때 쓴다."""
    img = _image2d(image).astype(np.float64)
    gy, gx = np.gradient(img)
    m = np.asarray(mask).astype(bool)
    if m.shape != img.shape or not m.any():
        raise ROIError("경계 세기를 계산할 ROI가 비어 있거나 크기가 다릅니다.")
    return float(np.hypot(gx, gy)[m].mean())


def slice_pixel_area_mm2(ref_path: str | Path, axis: int) -> float:
    """원본 영상에서 axis 축을 따라 자른 단면의 픽셀 한 칸 넓이 (mm²).

    단면을 이루는 나머지 두 축의 복셀 간격(affine 열 벡터 길이)을 곱한다. 비스듬한 영상도 맞다.
    """
    import nibabel as nib

    aff = nib.load(str(ref_path)).affine
    if axis not in (0, 1, 2):
        raise ROIError(f"축 번호는 0, 1, 2 중 하나여야 합니다: {axis}")
    spacing = np.sqrt((aff[:3, :3] ** 2).sum(axis=0))
    a, b = (i for i in range(3) if i != axis)
    return float(spacing[a] * spacing[b])


# 정합 확인 기준: 같은 촬영 좌표계면 뇌는 원본의 머리 신호 안에 있고, 뇌실(CSF)은 백질보다 어둡다
# (T1·FLAIR 기준. T2처럼 CSF가 밝은 시퀀스에는 쓰지 않는다)
ALIGN_MIN_INSIDE = 0.95
ALIGN_MAX_CSF_WM = 0.7


def check_alignment(seg_path: str | Path, ref_path: str | Path, *, step: int = 2) -> dict:
    """SynthSeg 분할(T1 기준)을 다른 영상(FLAIR 등)에 그대로 겹쳐도 되는지 확인한다.

    labels_for_slice는 두 영상이 같은 촬영 좌표계라고 가정하고 affine만으로 옮긴다.
    다른 날 찍었거나 좌표 정보가 어긋난 영상이면 구조 ROI가 엉뚱한 곳에 놓이므로, 쓰기 전에 확인한다.

    지표
    - inside_fraction: 분할된 뇌 복셀이 원본의 머리 신호 영역 안에 떨어지는 비율 (정합되면 ≈1)
    - csf_wm_ratio:    원본에서 측뇌실 위치의 평균 밝기 ÷ 백질 위치의 평균 밝기
                       (T1·FLAIR에서 정합되면 뇌실이 훨씬 어두움 → 작음, 어긋나면 1에 가까움)
    반환: {"aligned": bool, "inside_fraction", "csf_wm_ratio", "message"}
    """
    import nibabel as nib

    seg = nib.load(str(seg_path))
    ref = nib.load(str(ref_path))
    lab = np.asarray(seg.dataobj)[::step, ::step, ::step]
    data = np.asarray(ref.dataobj, dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    sub = np.diag([step, step, step, 1.0])
    to_ref = np.linalg.inv(ref.affine) @ seg.affine @ sub

    def sample(mask):
        ijk = np.argwhere(mask)
        r = np.rint(nib.affines.apply_affine(to_ref, ijk)).astype(int)
        ok = np.all((r >= 0) & (r < np.array(data.shape[:3])), axis=1)
        vals = np.full(len(ijk), np.nan, dtype=np.float32)
        vals[ok] = data[tuple(r[ok].T)]
        return vals

    brain = sample(lab > 0)
    if brain.size == 0:
        raise ROIError("분할 결과에 뇌 라벨이 없습니다.")
    hi = float(np.percentile(data[data > 0], 99)) if np.any(data > 0) else 1.0
    head_level = 0.1 * hi            # 배경(공기)보다 밝은 수준. 어두운 뇌실(FLAIR CSF)도 머리 안으로 침
    inside = float(np.mean(np.nan_to_num(brain, nan=-np.inf) > head_level))

    csf = sample(np.isin(lab, LABEL_GROUPS["lateral_ventricle"]))
    wm = sample(np.isin(lab, LABEL_GROUPS["white_matter"]))
    csf_m, wm_m = np.nanmean(csf) if np.isfinite(csf).any() else np.nan, \
        np.nanmean(wm) if np.isfinite(wm).any() else np.nan
    ratio = float(csf_m / wm_m) if np.isfinite(csf_m) and np.isfinite(wm_m) and wm_m > 0 else None

    aligned = inside >= ALIGN_MIN_INSIDE and ratio is not None and ratio <= ALIGN_MAX_CSF_WM
    if aligned:
        msg = "분할과 원본 영상의 위치가 맞습니다."
    else:
        msg = ("분할 결과가 이 영상과 맞지 않습니다 (다른 날 촬영했거나 좌표 정보가 다를 수 있음). "
               "구조 기반 ROI를 쓰지 말고 사각형 ROI를 쓰거나, 이 영상으로 분할을 다시 하세요.")
    return {"aligned": aligned, "inside_fraction": round(inside, 3),
            "csf_wm_ratio": None if ratio is None else round(ratio, 3), "message": msg}

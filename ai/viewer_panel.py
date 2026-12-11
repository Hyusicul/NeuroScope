"""MRI 뷰어용 영상처리·ROI 분석 화면.

웹 뷰어(pacs_viewer.show_viewer)에서 현재 단면 배열을 넘겨 호출한다.

    from ai.viewer_panel import show_processing_panel
    with st.expander("영상처리·ROI 분석"):
        show_processing_panel(arr, key=f"{uid}_{index}", pixel_spacing=ds.get("PixelSpacing"))

원본 픽셀은 바꾸지 않는다. 처리 결과는 화면 표시와 수치 계산에만 쓰고,
반환하는 기록(record)에는 배열 없이 알고리즘·설정값·버전·처리 시간·ROI 수치만 담는다
(Firestore에 그대로 저장할 수 있는 형태).

Streamlit을 쓰지 않는 보조 함수(render, draw_rect, processing_record 등)는 테스트에서 따로 검사한다.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from . import image_processing as ip
from . import roi_analysis as ra

ROI_COLOR = (255, 200, 0)       # 노란색 사각형
OTSU_COLOR = (255, 60, 60)      # 빨간색 후보


def to_uint8(img: Any) -> np.ndarray:
    return np.clip(np.rint(np.asarray(img, dtype=np.float64)), 0, 255).astype(np.uint8)


def to_rgb(gray8: np.ndarray) -> np.ndarray:
    return np.repeat(gray8[..., None], 3, axis=2)


def render(result: dict) -> np.ndarray:
    """apply() 결과를 화면용 RGB(uint8)로 바꾼다.

    - otsu: 입력 영상 위에 후보 영역을 빨간색으로 겹침
    - quality: 라플라시안 크기(경계 지도)를 0~255로 늘림
    - 나머지: 처리된 영상 그대로
    """
    name = result["algorithm"]
    if name == "otsu":
        rgb = to_rgb(to_uint8(result["input"])).astype(np.float64)
        m = np.asarray(result["output"]) > 0
        rgb[m] = 0.45 * rgb[m] + 0.55 * np.array(OTSU_COLOR)
        return to_uint8(rgb)
    if name == "quality":
        lap = np.asarray(result["output"], dtype=np.float64)
        hi = float(np.percentile(lap, 99.5)) or 1.0
        return to_rgb(to_uint8(lap / hi * 255))
    return to_rgb(to_uint8(result["output"]))


def draw_rect(rgb: np.ndarray, roi: dict, color=ROI_COLOR, thickness: int = 1) -> np.ndarray:
    """RGB 영상에 ROI 사각형 테두리를 그린 사본을 돌려준다."""
    out = rgb.copy()
    x, y, w, h = (int(roi[k]) for k in ("x", "y", "w", "h"))
    t = max(1, min(thickness, w, h))
    c = np.array(color, dtype=out.dtype)
    out[y:y + t, x:x + w] = c
    out[y + h - t:y + h, x:x + w] = c
    out[y:y + h, x:x + t] = c
    out[y:y + h, x + w - t:x + w] = c
    return out


def draw_mask_outline(rgb: np.ndarray, mask: Any, color=ROI_COLOR) -> np.ndarray:
    """구조 ROI 마스크의 바깥 경계만 칠한다."""
    m = np.asarray(mask).astype(bool)
    edge = m & ~_erode1(m)
    out = rgb.copy()
    out[edge] = np.array(color, dtype=out.dtype)
    return out


def _erode1(m: np.ndarray) -> np.ndarray:
    e = m.copy()
    e[1:] &= m[:-1]; e[:-1] &= m[1:]; e[:, 1:] &= m[:, :-1]; e[:, :-1] &= m[:, 1:]
    return e


def default_roi(shape: tuple[int, int]) -> dict:
    """영상 가운데 1/5 크기 사각형."""
    rows, cols = shape
    w, h = max(cols // 5, 1), max(rows // 5, 1)
    return {"x": (cols - w) // 2, "y": (rows - h) // 2, "w": w, "h": h}


def pixel_area(pixel_spacing: Any) -> float | None:
    """DICOM PixelSpacing [행 간격, 열 간격] (mm) → 픽셀 넓이 mm². 없거나 이상하면 None."""
    try:
        r, c = (float(v) for v in list(pixel_spacing)[:2])
    except (TypeError, ValueError):
        return None
    return r * c if r > 0 and c > 0 else None


def processing_record(result: dict, roi: dict | str | None = None, comparison: dict | None = None) -> dict:
    """저장용 기록. 배열은 빼고 재현에 필요한 값만 남긴다."""
    rec = {
        "algorithm": result["algorithm"],
        "family": result["family"],
        "version": result["version"],
        "params": dict(result["params"]),
        "elapsed_ms": result["elapsed_ms"],
        "extra": {k: v for k, v in result["extra"].items() if not isinstance(v, np.ndarray)},
    }
    if roi is not None:
        rec["roi"] = roi
    if comparison is not None:
        rec["roi_stats"] = {
            side: {k: round(v, 3) if isinstance(v, float) else v
                   for k, v in comparison[side].items() if k != "histogram"}
            for side in ("before", "after")
        }
        rec["roi_stats"]["delta_mean"] = round(comparison["delta_mean"], 3)
        rec["roi_stats"]["std_ratio"] = (round(comparison["std_ratio"], 3)
                                         if comparison["std_ratio"] is not None else None)
    return rec


def histogram_frame(comparison: dict):
    """처리 전후 히스토그램을 같은 구간으로 나란히 그릴 표."""
    import pandas as pd

    edges = np.asarray(comparison["before"]["histogram"]["edges"])
    centers = np.round((edges[:-1] + edges[1:]) / 2, 1)
    return pd.DataFrame({
        "밝기": centers,
        "처리 전": comparison["before"]["histogram"]["counts"],
        "처리 후": comparison["after"]["histogram"]["counts"],
    })


_STAT_LABELS = [("n_pixels", "픽셀 수"), ("area_mm2", "넓이 (mm²)"), ("mean", "평균"), ("std", "표준편차"),
                ("median", "중앙값"), ("min", "최솟값"), ("max", "최댓값")]


def stats_frame(comparison: dict):
    import pandas as pd

    rows = []
    for k, label in _STAT_LABELS:
        if k not in comparison["before"]:
            continue
        b, a = comparison["before"][k], comparison["after"][k]
        rows.append({"항목": label,
                     "처리 전": f"{b:,.2f}" if isinstance(b, float) else f"{b:,}",
                     "처리 후": f"{a:,.2f}" if isinstance(a, float) else f"{a:,}"})
    return pd.DataFrame(rows)


def _param_widget(st, spec: dict, key: str):
    help_ = f"{spec['help']} (범위 {spec['min']}~{spec['max']}, 기본 {spec['default']})"
    if spec["type"] == "int":
        return st.slider(spec["key"], int(spec["min"]), int(spec["max"]), int(spec["default"]),
                         key=key, help=help_)
    step = 0.1 if spec["max"] - spec["min"] <= 20 else 1.0
    return st.slider(spec["key"], float(spec["min"]), float(spec["max"]), float(spec["default"]),
                     step=step, key=key, help=help_)


def show_processing_panel(arr: Any, *, key: str, pixel_spacing: Any = None,
                          label_slice: Any = None, mask: Any = None) -> dict | None:
    """영상처리 선택·설정 → 처리 전후 나란히 보기 → ROI 통계·히스토그램 비교.

    arr:          현재 단면 (원본 밝기)
    key:          Streamlit 위젯 키 접두사 (시리즈·단면마다 다르게)
    pixel_spacing: DICOM PixelSpacing (있으면 ROI 넓이를 mm²로 표시)
    label_slice:  선택. 같은 단면 격자의 SynthSeg 라벨 (roi_analysis.labels_for_slice) → 구조 ROI 사용 가능
    mask:         선택. Otsu·선명도 계산 영역 (예: 백질). 없으면 Otsu는 머리 영역 전체에서 계산

    반환: processing_record() 형식의 기록, 오류면 None
    """
    import streamlit as st

    arr = np.asarray(arr)
    algos = {a["name"]: a for a in ip.describe()}
    name = st.selectbox("알고리즘", list(algos), key=f"{key}_algo",
                        format_func=lambda n: f"[{algos[n]['family']}] {algos[n]['title']}")
    with st.expander("설정값", expanded=True):
        params = {p["key"]: _param_widget(st, p, f"{key}_{name}_{p['key']}") for p in algos[name]["params"]}

    region = mask
    if name == "otsu" and region is None:
        try:
            if label_slice is not None:
                region = ra.white_matter_core(label_slice)
                st.caption("SynthSeg 백질에서 피질 쪽 2픽셀을 뺀 영역 안에서만 임계값을 계산합니다.")
            else:
                region = ip.head_mask(arr)
                st.warning("분할 결과가 없어 머리 영역 전체에서 계산합니다. 이 경우 Otsu는 조직과 배경을 "
                           "나눌 뿐이라 고신호 후보로 해석할 수 없습니다. AI 분석(SynthSeg) 후 다시 보세요.")
        except (ip.ProcessingError, ra.ROIError) as e:
            st.error(str(e))
            return None
    try:
        result = ip.apply(arr, name, params, mask=region)
    except ip.ProcessingError as e:
        st.error(f"처리할 수 없습니다: {e}")
        return None

    # ROI 고르기
    roi_modes = ["사각형 직접 지정"]
    present = []
    if label_slice is not None:
        labels = np.asarray(label_slice)
        present = [g for g, ids in ra.LABEL_GROUPS.items() if np.isin(labels, ids).any()]
        if present:
            roi_modes.append("SynthSeg 구조")
    mode = st.radio("ROI", roi_modes, horizontal=True, key=f"{key}_roi_mode")
    roi_desc: dict | str
    try:
        if mode == "SynthSeg 구조":
            group = st.selectbox("구조", present, key=f"{key}_roi_group")
            roi_mask = ra.label_mask(label_slice, group)
            roi_desc = group
        else:
            d = default_roi(arr.shape)
            rows, cols = arr.shape
            c1, c2, c3, c4 = st.columns(4)
            roi_desc = {
                "x": c1.number_input("x (열)", 0, cols - 1, d["x"], key=f"{key}_roi_x"),
                "y": c2.number_input("y (행)", 0, rows - 1, d["y"], key=f"{key}_roi_y"),
                "w": c3.number_input("가로", 1, cols, d["w"], key=f"{key}_roi_w"),
                "h": c4.number_input("세로", 1, rows, d["h"], key=f"{key}_roi_h"),
            }
            roi_mask = ra.rect_mask(arr.shape, roi_desc)
    except ra.ROIError as e:
        st.error(str(e))
        return None

    def outline(rgb):
        return draw_mask_outline(rgb, roi_mask) if isinstance(roi_desc, str) else draw_rect(rgb, roi_desc)

    left, right = st.columns(2)
    left.image(outline(to_rgb(to_uint8(result["input"]))), caption="처리 전 (밝기 정규화)",
               width="stretch")
    right.image(outline(render(result)), caption=f"처리 후: {algos[name]['title']}",
                width="stretch")
    st.caption(f"처리 시간 {result['elapsed_ms']} ms · 알고리즘 버전 {result['version']} · "
               f"설정값 {result['params']}")

    if name == "otsu":
        ex = result["extra"]
        st.write(f"임계값 {ex['threshold_used']:.1f} (자동 {ex['threshold_auto']:.1f}) · "
                 f"후보 {ex['n_regions']}개 영역, {ex['candidate_pixels']:,}픽셀 "
                 f"(계산 영역의 {ex['candidate_fraction'] * 100:.1f}%)")
        st.caption("백질 고신호 '후보' 표시일 뿐 진단이 아닙니다. 피질 경계·혈관도 함께 잡힐 수 있습니다.")
    if name == "quality":
        ex = result["extra"]
        q1, q2 = st.columns(2)
        q1.metric("선명도 (라플라시안 분산)", f"{ex['laplacian_variance']:,.1f}",
                  help="낮을수록 흐림. 같은 장비·시퀀스끼리만 비교합니다.")
        if ex.get("ghost_ratio_pct") is None:
            q2.metric("배경 고스트 비율", "계산 불가")
            st.caption(ex.get("ghost_note", ""))
        else:
            q2.metric("배경 고스트 비율", f"{ex['ghost_ratio_pct']:.2f} %",
                      help="배경 평균 ÷ 머리 평균. 움직임이 있으면 배경에 머리 잔상이 생겨 올라갑니다.")

    comparison = None
    if name == "otsu":
        inside = int((np.asarray(result["output"]) > 0)[roi_mask].sum())
        st.write(f"ROI 안 후보 픽셀 {inside:,}개 (ROI의 {inside / roi_mask.sum() * 100:.1f}%)")
    elif name != "quality":
        try:
            comparison = ra.compare(result["input"], result["output"], roi_mask,
                                    pixel_area_mm2=pixel_area(pixel_spacing))
        except ra.ROIError as e:
            st.error(str(e))
            return None
        st.subheader("ROI 처리 전후 비교")
        s1, s2 = st.columns([1, 2])
        s1.dataframe(stats_frame(comparison), hide_index=True, width="stretch")
        s2.bar_chart(histogram_frame(comparison), x="밝기", y=["처리 전", "처리 후"], stack=False)
        ratio = comparison["std_ratio"]
        st.caption(f"평균 변화 {comparison['delta_mean']:+.2f}"
                   + (f" · 표준편차 비율 {ratio:.2f} (1보다 작으면 잡음·질감이 줄어듦)" if ratio is not None else ""))
        st.caption("밝기는 단면마다 0~255로 정규화한 값입니다. MRI 밝기는 HU 같은 절대 단위가 아니므로 "
                   "같은 영상 안에서만 비교합니다.")
    return processing_record(result, roi_desc, comparison)

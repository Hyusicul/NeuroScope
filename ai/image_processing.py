"""판독 보조용 2D 영상처리 알고리즘.

웹 뷰어에서 고른 단면(2D) 하나에 알고리즘을 적용한다. 안내문 기준으로 계열이 다른 3종 + 품질 지표 1종:

| 이름        | 계열        | 판독에서의 쓰임                                   |
|-------------|-------------|---------------------------------------------------|
| clahe       | 명암·분포   | 관상면 T1에서 해마–측두각(뇌척수액) 경계 강조     |
| bilateral   | 노이즈 제거 | 경계를 살리며 잡음 감소 (gaussian과 비교)         |
| gaussian    | 노이즈 제거 | bilateral의 비교 기준 (경계까지 함께 흐려짐)       |
| otsu        | 영역 분할   | FLAIR 백질 안 고신호 후보 영역 → Fazekas 판독 보조 |
| quality     | 품질 지표   | 선명도(라플라시안 분산) + 배경 고스트 비율(움직임) |

규칙
- 입력 배열은 절대 바꾸지 않는다 (원본 보존). 결과는 항상 새 배열.
- MRI 밝기는 장비·시퀀스마다 범위가 달라서, 처리 전에 백분위수 기준으로 0~255로 맞춘다
  (`normalize`). 처리 전후 비교는 정규화된 입력(`input`)과 결과(`output`)끼리 한다.
- 설정값은 PARAM_SPECS 범위로 검사하고, 범위 밖이면 이유와 함께 ProcessingError.
- 반환 딕셔너리의 algorithm·version·params는 그대로 처리 이력(Firestore processing)에 저장한다.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

VERSION = "1.1"

# 알고리즘별 설정값: (기본값, 최솟값, 최댓값, 자료형, 설명)
PARAM_SPECS: dict[str, dict[str, tuple]] = {
    "clahe": {
        # 기본값: 샘플 T1 실험에서 해마–측두각 CNR이 원본보다 오른 유일한 조합 (scripts/compare_algorithms.py)
        "clip_limit": (1.0, 0.5, 10.0, float, "대비 제한값 (클수록 대비가 세지고 잡음도 커짐)"),
        "tile_grid": (4, 2, 16, int, "영상을 나누는 타일 수 (가로·세로 같음)"),
    },
    "bilateral": {
        "diameter": (7, 3, 15, int, "필터 지름 (픽셀)"),
        "sigma_color": (25.0, 1.0, 100.0, float, "밝기 차이 σ (0~255 기준, 클수록 경계도 흐려짐)"),
        "sigma_space": (3.0, 0.5, 10.0, float, "거리 σ (픽셀)"),
    },
    "gaussian": {
        "sigma": (1.0, 0.3, 5.0, float, "가우시안 σ (픽셀)"),
    },
    "otsu": {
        "offset": (1.0, 0.5, 2.0, float, "Otsu 임계값에 곱하는 보정 배수 (1.0 = 자동 임계값 그대로)"),
        "min_size": (5, 0, 500, int, "이보다 작은 영역(픽셀 수)은 후보에서 뺌"),
        "erode_px": (0, 0, 5, int, "마스크를 안쪽으로 깎는 픽셀 수 (경계 부분 용적 거짓 양성 감소, "
                                   "단 뇌실 옆 후보도 함께 줄어듦)"),
    },
    "quality": {
        "ghost_margin_px": (5, 0, 30, int, "머리 경계에서 이만큼 떨어진 곳부터 배경으로 봄 (픽셀)"),
    },
}

ALGORITHM_INFO = {
    "clahe": ("명암·분포", "CLAHE (대비 제한 적응형 히스토그램 평활화)"),
    "bilateral": ("노이즈 제거", "Bilateral 필터 (경계 보존 평활화)"),
    "gaussian": ("노이즈 제거", "Gaussian 필터 (비교 기준)"),
    "otsu": ("영역 분할", "Otsu 자동 임계값 (마스크 안 고신호 후보)"),
    "quality": ("품질 지표", "선명도(라플라시안 분산) + 배경 고스트 비율"),
}

NORMALIZE_PERCENTILES = (0.5, 99.5)


class ProcessingError(ValueError):
    """잘못된 입력 영상·알고리즘 이름·설정값."""


def _cv2():
    try:
        import cv2
    except ImportError as e:  # 웹 환경 requirements에 opencv-python-headless 있음
        raise ProcessingError("OpenCV(cv2)가 설치되어 있지 않습니다: pip install opencv-python-headless") from e
    return cv2


def _check_image(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ProcessingError(f"2D 단면만 처리할 수 있습니다 (입력 차원: {arr.ndim}).")
    if arr.size == 0 or min(arr.shape) < 3:
        raise ProcessingError(f"영상이 너무 작습니다: {arr.shape}")
    if not np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.complexfloating):
        raise ProcessingError(f"숫자 영상이 아닙니다: {arr.dtype}")
    if not np.all(np.isfinite(arr)):
        raise ProcessingError("영상에 NaN 또는 무한대 값이 있습니다.")
    return arr


def _check_mask(mask: Any, shape: tuple[int, ...]) -> np.ndarray:
    m = np.asarray(mask)
    if m.shape != shape:
        raise ProcessingError(f"마스크 크기 {m.shape}가 영상 크기 {shape}와 다릅니다.")
    m = m.astype(bool)
    if not m.any():
        raise ProcessingError("마스크 안에 픽셀이 없습니다.")
    return m


def resolve_params(name: str, params: dict | None = None) -> dict:
    """기본값을 채우고 자료형·범위를 검사한 설정값을 돌려준다."""
    if name not in PARAM_SPECS:
        raise ProcessingError(f"알 수 없는 알고리즘: {name} (가능: {', '.join(PARAM_SPECS)})")
    spec = PARAM_SPECS[name]
    params = dict(params or {})
    unknown = set(params) - set(spec)
    if unknown:
        raise ProcessingError(f"{name}에 없는 설정값: {', '.join(sorted(unknown))}")
    resolved = {}
    for key, (default, lo, hi, typ, _desc) in spec.items():
        value = params.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ProcessingError(f"{name}.{key}는 숫자여야 합니다: {value!r}")
        if typ is int and float(value) != int(value):
            raise ProcessingError(f"{name}.{key}는 정수여야 합니다: {value}")
        value = typ(value)
        if not (lo <= value <= hi):
            raise ProcessingError(f"{name}.{key}={value}는 허용 범위 {lo}~{hi} 밖입니다.")
        resolved[key] = value
    return resolved


def normalize(image: Any, mask: Any = None,
              percentiles: tuple[float, float] = NORMALIZE_PERCENTILES) -> np.ndarray:
    """백분위수 기준으로 0~255 float32로 맞춘다 (mask가 있으면 그 안의 값으로 범위 계산)."""
    arr = _check_image(image).astype(np.float32)  # astype은 항상 복사본
    ref = arr[_check_mask(mask, arr.shape)] if mask is not None else arr
    lo, hi = np.percentile(ref, percentiles)
    if hi <= lo:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.float32)


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Otsu 임계값: 두 그룹의 클래스 간 분산이 최대가 되는 값 (numpy 구현, 마스크 안 값만 넣을 수 있음)."""
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size < 2 or values.min() == values.max():
        raise ProcessingError("값이 모두 같아 Otsu 임계값을 정할 수 없습니다.")
    hist, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)                     # 임계값 아래 그룹 크기
    w1 = w0[-1] - w0                         # 위 그룹 크기
    s0 = np.cumsum(hist * centers)
    mu0 = np.divide(s0, w0, out=np.zeros_like(s0), where=w0 > 0)
    mu1 = np.divide(s0[-1] - s0, w1, out=np.zeros_like(s0), where=w1 > 0)
    between = w0 * w1 * (mu0 - mu1) ** 2     # 클래스 간 분산 (상수배 생략)
    between = between[:-1]
    best = np.flatnonzero(between >= between.max() * (1 - 1e-9))
    # 두 봉우리 사이가 비어 있으면 점수가 같은 칸이 여러 개 → 가장 낮은 값 대신 그 구간의 가운데를 쓴다
    k = int(best[len(best) // 2]) if best[-1] - best[0] == len(best) - 1 else int(best[0])
    return float(edges[k + 1])               # k번째 칸까지가 아래 그룹


def _clahe(img8: np.ndarray, p: dict) -> np.ndarray:
    cv2 = _cv2()
    tile = p["tile_grid"]
    clahe = cv2.createCLAHE(clipLimit=p["clip_limit"], tileGridSize=(tile, tile))
    return clahe.apply(img8).astype(np.float32)


def _bilateral(img: np.ndarray, p: dict) -> np.ndarray:
    cv2 = _cv2()
    return cv2.bilateralFilter(img, p["diameter"], p["sigma_color"], p["sigma_space"])


def _gaussian(img: np.ndarray, p: dict) -> np.ndarray:
    cv2 = _cv2()
    return cv2.GaussianBlur(img, (0, 0), sigmaX=p["sigma"], sigmaY=p["sigma"])


def _otsu(img: np.ndarray, p: dict, mask: np.ndarray | None) -> tuple[np.ndarray, dict]:
    cv2 = _cv2()
    region = mask if mask is not None else np.ones(img.shape, bool)
    if p["erode_px"] > 0:
        kernel = np.ones((3, 3), np.uint8)
        region = cv2.erode(region.astype(np.uint8), kernel, iterations=p["erode_px"]).astype(bool)
        if not region.any():
            raise ProcessingError(f"마스크를 {p['erode_px']}픽셀 깎으니 남는 영역이 없습니다. erode_px를 줄이세요.")
    auto = otsu_threshold(img[region])
    thr = auto * p["offset"]
    cand = (img > thr) & region
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= max(p["min_size"], 1)
    out = keep[labels]
    areas = sorted((int(a) for a in stats[1:, cv2.CC_STAT_AREA][keep[1:]]), reverse=True)
    extra = {
        "threshold_auto": round(auto, 3),
        "threshold_used": round(thr, 3),
        "n_regions": len(areas),
        "candidate_pixels": int(out.sum()),
        "region_pixels": int(region.sum()),
        "candidate_fraction": round(float(out.sum() / region.sum()), 4),
        "largest_regions_px": areas[:10],
        "removed_small_regions": int(n - 1 - len(areas)),
    }
    return out.astype(np.float32), extra


def laplacian_variance(image: Any, mask: Any = None) -> float:
    """선명도 지표: 라플라시안(2차 미분) 값의 분산. 흐리면(움직임·과도한 평활화) 작아진다.

    밝기 범위 영향을 없애려고 normalize한 뒤 계산한다. 같은 시퀀스·같은 위치끼리만 비교할 것.
    """
    cv2 = _cv2()
    img = normalize(image, mask)
    lap = cv2.Laplacian(img, cv2.CV_32F, ksize=3)
    region = _check_mask(mask, img.shape) if mask is not None else np.ones(img.shape, bool)
    return float(lap[region].var())


def head_mask(image: Any, min_area_frac: float = 0.02) -> np.ndarray:
    """머리(신호가 있는 영역) 마스크.

    1) Otsu 임계값의 절반보다 밝은 픽셀 (어두운 두피·뼈 주변까지 포함)
    2) 닫힘 연산으로 작은 틈 메우기
    3) 영상의 2% 이상인 덩어리만 남김 (머리와 목이 떨어져 보여도 둘 다 포함)
    4) 영상 테두리에서 닿지 않는 안쪽 구멍(뇌실·두개골 등)을 채움
    """
    cv2 = _cv2()
    img = normalize(image)
    fg = (img > 0.5 * otsu_threshold(img)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area_frac * fg.size
    if not keep.any():
        raise ProcessingError("머리 영역을 찾지 못했습니다.")
    mask = keep[labels].astype(np.uint8)
    # 구멍 채우기: 테두리를 한 칸 넓힌 뒤 바깥에서 flood fill → 닿지 않은 배경 = 구멍
    padded = np.pad(mask, 1)
    flood = padded.copy()
    ff_mask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 2)
    holes = flood[1:-1, 1:-1] == 0
    return mask.astype(bool) | holes


def ghost_ratio(image: Any, margin_px: int = 5) -> dict:
    """움직임 지표: 머리 바깥 배경의 평균 신호 / 머리 안 평균 신호 (%).

    환자가 움직이면 위상 인코딩 방향으로 고스트(유령 상)가 생겨 배경이 밝아진다.
    라플라시안 분산은 고스트가 만든 가짜 경계 때문에 잘 줄지 않아서 이 지표를 함께 쓴다.
    원본 밝기 그대로 비율을 계산하므로(정규화 없음) 장비별 밝기 범위 영향이 없다.
    """
    cv2 = _cv2()
    arr = _check_image(image).astype(np.float64)
    head = head_mask(arr)
    grown = cv2.dilate(head.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=margin_px).astype(bool) \
        if margin_px > 0 else head
    background = ~grown
    if background.sum() < 0.05 * arr.size:
        raise ProcessingError("배경 영역이 너무 작아(영상의 5% 미만) 고스트 비율을 잴 수 없습니다.")
    head_mean = arr[head].mean()
    if head_mean <= 0:
        raise ProcessingError("머리 영역 평균 신호가 0 이하입니다.")
    return {
        "ghost_ratio_pct": round(float(arr[background].mean() / head_mean * 100), 3),
        "background_pixels": int(background.sum()),
        "head_pixels": int(head.sum()),
    }


def apply(image: Any, name: str, params: dict | None = None, *, mask: Any = None) -> dict:
    """알고리즘 하나를 적용한다.

    image: 2D 단면 (원본 밝기 그대로, 이 함수가 바꾸지 않음)
    mask:  선택. normalize 범위 계산과 otsu·quality(선명도)의 대상 영역 (예: SynthSeg 백질 마스크)

    반환: {"algorithm", "family", "version", "params", "input"(정규화 입력), "output",
           "extra"(알고리즘별 수치), "elapsed_ms"}
    """
    p = resolve_params(name, params)
    arr = _check_image(image)
    m = _check_mask(mask, arr.shape) if mask is not None else None
    t0 = time.perf_counter()
    norm = normalize(arr, m)
    extra: dict = {}
    if name == "clahe":
        out = _clahe(np.rint(norm).astype(np.uint8), p)
    elif name == "bilateral":
        out = _bilateral(norm, p)
    elif name == "gaussian":
        out = _gaussian(norm, p)
    elif name == "otsu":
        out, extra = _otsu(norm, p, m)
    else:  # quality
        cv2 = _cv2()
        lap = cv2.Laplacian(norm, cv2.CV_32F, ksize=3)
        region = m if m is not None else np.ones(arr.shape, bool)
        extra = {"laplacian_variance": round(float(lap[region].var()), 3)}
        try:
            extra.update(ghost_ratio(arr, p["ghost_margin_px"]))
        except ProcessingError as e:  # 배경이 없는 확대 영상 등 — 선명도만 보고 이유를 남긴다
            extra["ghost_ratio_pct"] = None
            extra["ghost_note"] = str(e)
        out = np.abs(lap)
    return {
        "algorithm": name,
        "family": ALGORITHM_INFO[name][0],
        "version": VERSION,
        "params": p,
        "input": norm,
        "output": out,
        "extra": extra,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def describe() -> list[dict]:
    """웹 화면(슬라이더)용 알고리즘·설정값 목록."""
    rows = []
    for name, spec in PARAM_SPECS.items():
        family, title = ALGORITHM_INFO[name]
        rows.append({
            "name": name, "family": family, "title": title,
            "params": [{"key": k, "default": d, "min": lo, "max": hi, "type": t.__name__, "help": h}
                       for k, (d, lo, hi, t, h) in spec.items()],
        })
    return rows

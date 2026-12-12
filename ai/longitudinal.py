"""같은 환자의 이전 MRI와 비교: 해마를 앞뒤로 나눠 구간마다 달라진 곳을 찾는다.

판독의가 이전 영상과 현재 영상을 나란히 띄우고 같은 위치를 손으로 맞춰 넘겨 보는 일을 줄인다.
변화가 큰 구간을 하단 바에 표시하고, 누르면 두 영상의 같은 위치 관상면으로 바로 이동하게 한다.

위치 맞추기 (정합 없이)
  두 검사는 머리 위치가 달라 단면 번호를 그대로 비교할 수 없다. 그래서 각 검사에서 해마 자체를
  기준으로 앞 끝(머리, 0%)~뒤 끝(꼬리, 100%)을 N_BINS 구간으로 나누고 같은 구간끼리 비교한다.
  의사가 해마를 "머리·몸통·꼬리"로 부르는 방식과 같다. 고개를 크게 숙이거나 든 영상(앞뒤 축이
  기울어진 영상)에서는 구간 경계가 조금 어긋날 수 있다.

구간 값
  hippo_ml: 그 구간에 속한 해마 부피, horn_ml: 같은 앞뒤 범위의 측두각(측뇌실 하각) 부피.
  같은 사람이므로 머리 크기 보정은 하지 않는다.

표시 기준 (FLAG_*)
  같은 영상을 0.5 복셀 옮겨 다시 분석했을 때 생기는 차이(분할 잡음)보다 충분히 크게 정했다.
  docs/ai-setup.md 12절 참고. 진단 기준이 아니라 "먼저 볼 곳" 표시 기준이다.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import nibabel as nib
import numpy as np

HIPPOCAMPUS = {"left": 17, "right": 53}
TEMPORAL_HORN = {"left": 5, "right": 44}
N_BINS = 12
FLAG_HIPPO_DROP_PCT = 20.0      # 구간 해마 부피가 이만큼(%) 이상 줄고
FLAG_HIPPO_DROP_ML = 0.05       # 이만큼(mL) 이상 줄고 (작은 끝 구간의 잡음 제외)
FLAG_NEIGHBOR_PCT = 12.0        # 바로 옆 구간과 평균해도 이만큼(%) 이상 줄면 표시 (한 칸만 튀는 잡음 제외)
FLAG_HORN_RISE_ML = 0.08        # 구간 측두각 부피가 이만큼(mL) 이상 늘면 표시
MIN_BIN_ML = 0.05               # 이전 구간 해마가 이보다 작으면 % 변화를 계산하지 않음 (끝부분 잡음)
REGIONS = ((1 / 3, "머리"), (2 / 3, "몸통"), (1.01, "꼬리"))


class LongitudinalError(ValueError):
    """비교할 수 없음 (해마 라벨 없음 등)."""


def _load(seg_path: str | Path):
    img = nib.as_closest_canonical(nib.load(str(seg_path)))
    lab = np.asarray(img.dataobj).astype(np.int32)
    voxel_ml = abs(float(np.linalg.det(img.affine[:3, :3]))) / 1000.0
    return img.affine, lab, voxel_ml


def _ap_mm(affine, mask) -> np.ndarray:
    """마스크 복셀들의 실제 앞뒤 좌표(mm, +가 앞쪽)."""
    ijk = np.argwhere(mask)
    return ijk @ affine[1, :3] + affine[1, 3]


def hippocampal_profile(seg_path: str | Path, n_bins: int = N_BINS) -> dict:
    """좌우 해마를 앞(머리)→뒤(꼬리) n_bins 구간으로 나눈 구간별 부피.

    반환: {side: {"hippo_ml": [...], "horn_ml": [...], "y_mm": [구간 중심 앞뒤 좌표],
                  "length_mm": 해마 앞뒤 길이}}
    """
    affine, lab, voxel_ml = _load(seg_path)
    out = {}
    for side, label in HIPPOCAMPUS.items():
        hy = _ap_mm(affine, lab == label)
        if len(hy) < 50:
            raise LongitudinalError(f"분할 결과에 {side} 해마가 거의 없습니다: {seg_path}")
        head, tail = np.percentile(hy, 99), np.percentile(hy, 1)   # 끝의 잡음 복셀은 빼고 범위를 정함
        length = float(head - tail)

        def bins_of(y):
            p = (head - y) / length
            keep = (p >= 0) & (p <= 1)
            return np.minimum((p[keep] * n_bins).astype(int), n_bins - 1)

        hippo = np.bincount(bins_of(hy), minlength=n_bins) * voxel_ml
        horn = np.bincount(bins_of(_ap_mm(affine, lab == TEMPORAL_HORN[side])), minlength=n_bins) * voxel_ml
        out[side] = {"hippo_ml": hippo.round(4).tolist(), "horn_ml": horn.round(4).tolist(),
                     "y_mm": [round(float(head - (b + 0.5) / n_bins * length), 2) for b in range(n_bins)],
                     "length_mm": round(length, 2)}
    return out


def region_of(position: float) -> str:
    return next(name for limit, name in REGIONS if position < limit)


def annual_rate(change_pct: float | None, prior_date: str | None, current_date: str | None) -> float | None:
    """전체 변화율을 1년당 변화율(%)로. 날짜는 DICOM 형식(YYYYMMDD). 3개월 미만 간격은 계산하지 않음."""
    if change_pct is None or not prior_date or not current_date:
        return None
    try:
        d1, d2 = (date(int(d[:4]), int(d[4:6]), int(d[6:8])) for d in (prior_date, current_date))
    except (ValueError, TypeError):
        return None
    years = (d2 - d1).days / 365.25
    if years < 0.25:
        return None
    return round(((1 + change_pct / 100) ** (1 / years) - 1) * 100, 2)


def compare_profiles(prior: dict, current: dict) -> dict:
    """구간별 변화와 표시 여부. 구간 순서는 0 = 해마 머리(앞) → 마지막 = 꼬리(뒤)."""
    result = {}
    for side in HIPPOCAMPUS:
        p, c = prior[side], current[side]
        n = len(p["hippo_ml"])
        if len(c["hippo_ml"]) != n:
            raise LongitudinalError("두 검사의 구간 수가 다릅니다.")
        pcts = [round((ch - ph) / ph * 100, 1) if ph >= MIN_BIN_ML else None
                for ph, ch in zip(p["hippo_ml"], c["hippo_ml"])]
        bins = []
        for b in range(n):
            ph, ch = p["hippo_ml"][b], c["hippo_ml"][b]
            pct = pcts[b]
            near = [v for v in pcts[max(b - 1, 0):b + 2] if v is not None]
            horn = round(c["horn_ml"][b] - p["horn_ml"][b], 3)
            reasons = []
            if (pct is not None and pct <= -FLAG_HIPPO_DROP_PCT and ph - ch >= FLAG_HIPPO_DROP_ML
                    and sum(near) / len(near) <= -FLAG_NEIGHBOR_PCT):
                reasons.append("해마 감소")
            if horn >= FLAG_HORN_RISE_ML:
                reasons.append("측두각 확대")
            pos = (b + 0.5) / n
            bins.append({"bin": b, "position_pct": round(pos * 100), "region": region_of(pos),
                         "prior_y_mm": p["y_mm"][b], "current_y_mm": c["y_mm"][b],
                         "hippo_change_pct": pct, "horn_change_ml": horn,
                         "flagged": bool(reasons), "reasons": reasons})
        pt, ct = sum(p["hippo_ml"]), sum(c["hippo_ml"])
        result[side] = {"bins": bins,
                        "hippo_prior_ml": round(pt, 3), "hippo_current_ml": round(ct, 3),
                        "hippo_change_pct": round((ct - pt) / pt * 100, 1) if pt > 0 else None}
    return result


def compare_scans(prior_seg: str | Path, current_seg: str | Path,
                  prior_date: str | None = None, current_date: str | None = None,
                  n_bins: int = N_BINS) -> dict:
    """이전·현재 SynthSeg 분할을 비교한다. 날짜를 주면 1년당 해마 변화율도 계산한다."""
    res = compare_profiles(hippocampal_profile(prior_seg, n_bins), hippocampal_profile(current_seg, n_bins))
    for side in HIPPOCAMPUS:
        res[side]["annual_rate_pct"] = annual_rate(res[side]["hippo_change_pct"], prior_date, current_date)
    res["flagged_count"] = sum(b["flagged"] for s in HIPPOCAMPUS for b in res[s]["bins"])
    res["n_bins"] = n_bins
    res["thresholds"] = {"hippo_drop_pct": FLAG_HIPPO_DROP_PCT, "hippo_drop_ml": FLAG_HIPPO_DROP_ML,
                         "neighbor_pct": FLAG_NEIGHBOR_PCT,
                         "horn_rise_ml": FLAG_HORN_RISE_ML}
    return res

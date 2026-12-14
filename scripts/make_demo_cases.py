"""시연용 가상 증례: 공개 정상 T1 DICOM에 해마 위축·뇌실 확대를 인위적으로 만든다.

ADNI 영상은 약관상 웹에 올릴 수 없어서, 웹 시연에서 MTA·Evans 경고가 실제로 뜨는 장면을 보여 줄
비정상 증례가 없다. 그래서 공개 샘플(Zenodo 7213153, CC BY 4.0, 정상 성인 1명)을 바탕으로
SynthSeg 분할을 이용해 다음 변화를 만든다.

  hippo_atrophy   해마를 중심 쪽으로 줄이고(변형) 측두각을 넓힘 (MTA 위축)
  ventricle_large 측뇌실을 백질·미상핵 쪽으로 넓힘, 해마는 그대로 (Evans > 0.3, 정상압 수두증 감별 시연)
  ad_like         해마 위축 + 중간 정도 뇌실 확대 (위축에 따른 뇌실 확대)

한계: 실제 위축은 피질·백질이 함께 줄고 모양도 다르다. 가상 영상은 "기능이 동작하는 장면"을 보여 주는
용도이며 진단 성능 검증에 쓰지 않는다. 모든 DICOM에 '가상 영상' 표시를 넣는다.

사용 (웹 환경 python, numpy·nibabel·pydicom만 필요)
    python scripts/make_demo_cases.py --dicom <원본 DICOM 폴더> --seg <SynthSeg 분할 .nii.gz> --out data/demo_cases
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
from pydicom.uid import generate_uid

HIPPO = (17, 53)
INF_LV = (5, 44)
LAT_LV = (4, 43)
GROW_INTO_VENT = (2, 41, 11, 50)        # 백질, 미상핵 쪽으로만 뇌실을 넓힘 (시상·피질은 그대로)

CASES = {
    "hippo_atrophy": {"hippo_shrink": 0.4, "horn_grow_mm": 3, "vent_grow_mm": 0, "age": "078Y",
                      "desc": "SIMULATED hippocampal atrophy (MTA)"},
    "ventricle_large": {"hippo_shrink": 0.0, "horn_grow_mm": 0, "vent_grow_mm": 6, "age": "076Y",
                        "desc": "SIMULATED ventricular enlargement (Evans)"},
    "ad_like": {"hippo_shrink": 0.4, "horn_grow_mm": 3, "vent_grow_mm": 5, "age": "080Y",
                "desc": "SIMULATED hippocampal atrophy + ventricular enlargement"},
    # 정도·방향이 다른 증례 (환자 목록·판독 연습용)
    "mild_atrophy": {"hippo_shrink": 0.2, "horn_grow_mm": 1, "vent_grow_mm": 0, "age": "072Y",
                     "desc": "SIMULATED mild hippocampal atrophy"},
    "right_atrophy": {"hippo_shrink": 0.5, "horn_grow_mm": 2, "vent_grow_mm": 0, "age": "079Y",
                      "side": "right", "desc": "SIMULATED right-predominant hippocampal atrophy"},
    "ventricle_mild": {"hippo_shrink": 0.0, "horn_grow_mm": 0, "vent_grow_mm": 3, "age": "074Y",
                       "desc": "SIMULATED mild ventricular enlargement"},
    # 같은 환자의 1년 전(기준)·후(추적) 쌍: 이전 검사 비교 시연용. 왼쪽 해마 머리만 위축
    "long_baseline": {"hippo_shrink": 0.0, "horn_grow_mm": 0, "vent_grow_mm": 0, "age": "077Y",
                      "desc": "SIMULATED baseline (no change)", "patient": "DEMO-LONGITUDINAL",
                      "study_date": "20231210"},
    "long_followup": {"hippo_shrink": 0.7, "horn_grow_mm": 0, "vent_grow_mm": 0, "age": "078Y",
                      "side": "left", "head_only": True,
                      "desc": "SIMULATED follow-up: left hippocampal head atrophy", "patient": "DEMO-LONGITUDINAL",
                      "study_date": "20261210"},
}
NOTICE = ("SIMULATED IMAGE for education/demo only. Derived from Zenodo 7213153 (CC BY 4.0) "
          "with artificial atrophy. Not a real patient. Not for diagnosis.")


# ---------- 형태 연산 (numpy만, 6-이웃) ----------

def _neighbors(mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(mask)
    for ax in range(3):
        for s in (1, -1):
            sh = np.roll(mask, s, axis=ax)
            idx = [slice(None)] * 3
            idx[ax] = slice(0, 1) if s == 1 else slice(-1, None)
            sh[tuple(idx)] = False              # 반대편 끝에서 넘어온 값 제거
            out |= sh
    return out


def dilate(mask: np.ndarray, n: int, allowed: np.ndarray | None = None) -> np.ndarray:
    m = mask.copy()
    for _ in range(n):
        m = m | (_neighbors(m) & (allowed if allowed is not None else True))
    return m


def blur(x: np.ndarray, sigma: float = 0.8) -> np.ndarray:
    """분리 가능한 가우시안 흐림 (경계 부분 부피 효과 흉내)."""
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    y = x.astype(np.float32)
    for ax in range(3):
        y = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), ax, y)
    return y


# ---------- DICOM ↔ 격자 ----------

def load_series(dicom_dir: Path):
    dss = [pydicom.dcmread(p) for p in sorted(dicom_dir.iterdir()) if p.is_file() and not p.name.startswith(".")]
    iop = np.asarray(dss[0].ImageOrientationPatient, float)
    normal = np.cross(iop[:3], iop[3:])
    dss.sort(key=lambda d: float(np.dot(np.asarray(d.ImagePositionPatient, float), normal)))
    vol = np.stack([d.pixel_array.astype(np.float32) for d in dss])        # (slice, row, col)
    return dss, vol


def labels_on_grid(dss, seg_path: Path) -> np.ndarray:
    """SynthSeg 분할(RAS)을 DICOM 격자(slice,row,col)로 최근접 표본화."""
    seg = nib.load(str(seg_path))
    lab = np.asarray(seg.dataobj).astype(np.int16)
    inv = np.linalg.inv(seg.affine)
    rows, cols = int(dss[0].Rows), int(dss[0].Columns)
    out = np.zeros((len(dss), rows, cols), np.int16)
    r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    for k, d in enumerate(dss):
        iop = np.asarray(d.ImageOrientationPatient, float)
        dr, dc = (float(v) for v in d.PixelSpacing)
        ipp = np.asarray(d.ImagePositionPatient, float)
        # DICOM: 열 방향 = iop[:3], 행 방향 = iop[3:] (LPS) → RAS는 x, y 부호 반대
        world = ipp[None, None, :] + c[..., None] * dc * iop[:3] + r[..., None] * dr * iop[3:]
        world = world * np.array([-1, -1, 1])
        ijk = np.rint(world @ inv[:3, :3].T + inv[:3, 3]).astype(int)
        ok = np.all((ijk >= 0) & (ijk < np.array(lab.shape)), axis=-1)
        out[k][ok] = lab[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
    return out


def anterior_axis(dss) -> tuple[int, int]:
    """DICOM 격자(slice, row, col)에서 앞뒤 축과, 앞쪽으로 갈 때 번호가 줄면 +1·늘면 -1."""
    iop = np.asarray(dss[0].ImageOrientationPatient, float)
    normal = np.cross(iop[:3], iop[3:])
    # LPS에서 y(+)는 뒤쪽. 각 격자 축 방향의 y 성분
    ys = {0: normal[1], 1: iop[4], 2: iop[1]}
    axis = max(ys, key=lambda a: abs(ys[a]))
    return axis, (1 if ys[axis] > 0 else -1)


# ---------- 가상 위축 ----------

def csf_value(vol: np.ndarray, lab: np.ndarray) -> tuple[float, float]:
    """측뇌실 안쪽(경계 2겹 제외)의 밝기 중앙값과 잡음 크기(MAD 기반)."""
    vent = np.isin(lab, LAT_LV)
    if not vent.any():
        vent = np.isin(lab, INF_LV)
    if not vent.any():
        raise ValueError("분할에 뇌실이 없어 뇌척수액 밝기를 정할 수 없습니다.")
    core = vent & ~dilate(~vent, 2)
    v = vol[core if core.sum() > 100 else vent]
    med = float(np.median(v))
    return med, float(1.4826 * np.median(np.abs(v - med)))


def _trilinear(vol: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """vol을 실수 좌표 pts(..., 3)에서 선형 보간 (scipy 없이)."""
    hi = np.array(vol.shape) - 1
    p = np.clip(pts, 0, hi)
    p0 = np.floor(p).astype(int)
    p1 = np.minimum(p0 + 1, hi)
    f = p - p0
    out = np.zeros(p.shape[:-1], np.float32)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                idx = tuple(np.where(d, p1[..., a], p0[..., a]) for a, d in enumerate((dz, dy, dx)))
                wgt = np.prod([f[..., a] if d else 1 - f[..., a] for a, d in enumerate((dz, dy, dx))], axis=0)
                out += wgt * vol[idx]
    return out


def shrink_hippocampus(vol: np.ndarray, lab: np.ndarray, strength: float,
                       labels=HIPPO, head_only: tuple[int, int] | None = None):
    """좌우 해마를 각자 중심 쪽으로 부드럽게 줄이는 변형 (조직을 실제로 옮김).

    출력 x는 원본 c + (x - c)·(1 + strength·w(x))에서 값을 가져온다. w는 해마 모양에 맞춘 가우시안이라
    가운데는 1/(1+strength)배로 작아지고, 바깥은 점점 원래대로 돌아온다 (strength < 2면 뒤집힘 없음).
    빈자리를 뇌척수액으로 칠하는 방식은 SynthSeg가 모양 정보로 그 자리를 해마로 다시 칠해서 쓰지 않는다."""
    vol, lab = vol.copy(), lab.copy()
    if strength <= 0:
        return vol, lab
    src_vol, src_lab = vol.copy(), lab.copy()
    for label in labels:
        pts = np.argwhere(lab == label).astype(np.float32)
        if len(pts) == 0:
            continue
        if head_only is not None:      # (앞뒤 축, 앞쪽 부호): 해마 앞 1/3(머리)만 줄임
            axis, sign = head_only
            proj = sign * pts[:, axis]
            pts = pts[proj <= np.percentile(proj, 100 / 3)]
        c = pts.mean(0)
        sd = pts.std(0) * 1.3 + 2.0
        lo = np.maximum(np.floor(c - 3 * sd).astype(int), 0)
        hi = np.minimum(np.ceil(c + 3 * sd).astype(int) + 1, np.array(vol.shape))
        grid = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"), -1).astype(np.float32)
        d = grid - c
        w = np.exp(-0.5 * ((d / sd) ** 2).sum(-1))
        src = c + d * (1 + strength * w)[..., None]
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        vol[box] = _trilinear(src_vol, src)
        near = np.rint(np.clip(src, 0, np.array(vol.shape) - 1)).astype(int)
        lab[box] = src_lab[near[..., 0], near[..., 1], near[..., 2]]
    return vol, lab


def apply_case(vol, lab, spec, rng):
    csf_med, csf_sd = csf_value(vol, lab)
    orig_hip = np.isin(lab, HIPPO)
    side_labels = {"left": (17,), "right": (53,)}.get(spec.get("side"), HIPPO)
    vol, lab = shrink_hippocampus(vol, lab, spec["hippo_shrink"], labels=side_labels,
                                  head_only=spec.get("head_only"))
    # 해마가 줄어 빈 자리는 뇌척수액 (실제 위축처럼 측두각·맥락막 틈새가 넓어짐)
    change = orig_hip & ~np.isin(lab, HIPPO)
    if spec["horn_grow_mm"]:          # 측두각(측뇌실 아래뿔)을 백질 쪽으로 넓힘
        horn = np.isin(lab, {"left": (5,), "right": (44,)}.get(spec.get("side"), INF_LV))
        change |= dilate(horn, spec["horn_grow_mm"], allowed=np.isin(lab, (2, 41)) | horn) & ~horn
    if spec["vent_grow_mm"]:
        vent = np.isin(lab, LAT_LV)
        change |= dilate(vent, spec["vent_grow_mm"], allowed=np.isin(lab, GROW_INTO_VENT) | vent) & ~vent
    # 바꾼 영역은 완전히 뇌척수액, 경계 바깥 1~2복셀만 부드럽게 섞음 (부분 부피 효과)
    w = np.maximum(change.astype(np.float32), np.clip(blur(change.astype(np.float32), 0.7), 0, 1))
    noise = blur(rng.normal(0, 1, vol.shape).astype(np.float32), 0.6)
    noise *= csf_sd / max(float(noise.std()), 1e-6)
    out = vol * (1 - w) + (csf_med + noise) * w
    return out, lab, change


def write_case(dss, vol, name, spec, out_dir: Path):
    study_uid, series_uid = generate_uid(), generate_uid()
    dest = out_dir / name
    dest.mkdir(parents=True, exist_ok=True)
    info = np.iinfo(dss[0].pixel_array.dtype)
    for k, d in enumerate(dss):
        d = pydicom.dcmread(d.filename)                       # 원본 헤더를 새로 읽어 수정
        px = np.clip(np.rint(vol[k]), info.min, info.max).astype(d.pixel_array.dtype)
        d.PixelData = px.tobytes()
        sop = generate_uid()
        d.SOPInstanceUID = sop
        d.file_meta.MediaStorageSOPInstanceUID = sop
        d.StudyInstanceUID, d.SeriesInstanceUID = study_uid, series_uid
        patient = spec.get("patient", f"DEMO-{name.upper()}")
        d.PatientName = f"DEMO^{patient.removeprefix('DEMO-')}"
        d.PatientID = patient
        if spec.get("study_date"):
            d.StudyDate = d.SeriesDate = d.AcquisitionDate = d.ContentDate = spec["study_date"]
        d.PatientAge = spec["age"]
        d.PatientBirthDate = ""
        d.InstitutionName = "NeuroScope demo"
        d.SeriesDescription = spec["desc"]
        d.StudyDescription = "NeuroScope simulated demo case"
        d.ImageComments = NOTICE
        d.PatientIdentityRemoved = "YES"
        d.DeidentificationMethod = "NeuroScope synthetic demo (public data)"
        d.save_as(dest / f"{sop}.dcm", enforce_file_format=True)
    return dest, study_uid, series_uid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dicom", type=Path, required=True)
    ap.add_argument("--seg", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/demo_cases"))
    ap.add_argument("--cases", nargs="*", default=list(CASES))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dss, vol = load_series(args.dicom)
    lab = labels_on_grid(dss, args.seg)
    print(f"원본 {vol.shape}, 해마 {np.isin(lab, HIPPO).sum()} 복셀, 측뇌실 {np.isin(lab, LAT_LV).sum()} 복셀")
    for i, name in enumerate(args.cases):
        spec = dict(CASES[name])
        if spec.get("head_only"):
            spec["head_only"] = anterior_axis(dss)
        new, new_lab, change = apply_case(vol, lab, spec, np.random.default_rng(args.seed + i))
        dest, _, _ = write_case(dss, new, name, spec, args.out)
        ratio = np.isin(new_lab, HIPPO).sum() / np.isin(lab, HIPPO).sum()
        print(f"{name}: 해마 크기 원본의 {ratio:.0%}, 뇌척수액으로 바꾼 복셀 {int(change.sum())} → {dest}")


if __name__ == "__main__":
    main()

"""영상처리 알고리즘 비교 실험 (보고서 '영상처리·분석·검증' 장의 표와 그림).

공개 데이터(Zenodo 10.5281/zenodo.7213153, 정상 성인 1명)의 T1·FLAIR와 SynthSeg 분할을 써서
알고리즘마다 설정값을 바꿔 가며 ROI 수치로 효과를 잰다.

실행 (웹 환경: numpy + opencv + nibabel + matplotlib 필요)
    python scripts/compare_algorithms.py \
        --t1 data/nifti/zenodo_7213153/2_Sag_T1_MPRAGE_1x1x1.nii.gz \
        --flair data/nifti/zenodo_7213153/8_3D_Sag_T2_FLAIR_Cube.nii.gz \
        --seg results/synthseg/t1_mprage_synthseg.nii.gz \
        --out results/experiments

결과: <out>/*.csv, <out>/*.png, <out>/summary.md  (results/는 git에 올리지 않음)
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai import image_processing as ip  # noqa: E402
from ai import roi_analysis as ra  # noqa: E402
from ai.mta import find_mta_slice  # noqa: E402


# ---------------------------------------------------------------- 도우미
def shift_or(mask: np.ndarray) -> np.ndarray:
    """4방향 1픽셀 팽창."""
    out = mask.copy()
    out[1:] |= mask[:-1]; out[:-1] |= mask[1:]
    out[:, 1:] |= mask[:, :-1]; out[:, :-1] |= mask[:, 1:]
    return out


def boundary(mask: np.ndarray) -> np.ndarray:
    """구조 경계 띠 (팽창 − 침식)."""
    eroded = ~shift_or(~mask)
    return shift_or(mask) & ~eroded


def simulate_motion(img: np.ndarray, max_shift_px: float, fraction: float = 0.3, seed: int = 0) -> np.ndarray:
    """움직임 흉내: k-공간 위상 인코딩 줄 일부에 무작위 평행이동 위상을 곱한다 (고스트·흐림 발생)."""
    if max_shift_px == 0:
        return img.astype(np.float64).copy()
    rng = np.random.default_rng(seed)
    k = np.fft.fftshift(np.fft.fft2(img))
    n_rows, n_cols = img.shape
    rows = rng.choice(n_rows, int(n_rows * fraction), replace=False)
    freqs = np.fft.fftshift(np.fft.fftfreq(n_cols))
    for r in rows:
        dx = rng.uniform(-max_shift_px, max_shift_px)
        k[r] *= np.exp(-2j * np.pi * freqs * dx)
    return np.abs(np.fft.ifft2(np.fft.ifftshift(k)))


def slice_of(path: Path, axis: int, index: int) -> np.ndarray:
    return np.take(np.asarray(nib.load(str(path)).dataobj, dtype=np.float32), index, axis=axis)


def axial_index_at(seg_path: Path, ref_path: Path, labels: tuple[int, ...]) -> tuple[int, int]:
    """라벨 덩어리 중심을 지나는 축상면(위아래 축) 번호."""
    seg = nib.load(str(seg_path)); ref = nib.load(str(ref_path))
    ijk = np.argwhere(np.isin(np.asarray(seg.dataobj), labels))
    world = np.median(nib.affines.apply_affine(seg.affine, ijk), axis=0)
    axis = next(i for i, c in enumerate(nib.aff2axcodes(ref.affine)) if c in ("S", "I"))
    vox = nib.affines.apply_affine(np.linalg.inv(ref.affine), world)
    return axis, int(np.clip(np.rint(vox[axis]), 0, ref.shape[axis] - 1))


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def md_table(rows: list[dict], cols: list[str]) -> str:
    def fmt(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def show(a: np.ndarray) -> np.ndarray:
    """화면 표시용: 첫 축이 좌우, 둘째 축이 위아래인 단면을 위쪽이 위로 오게 돌림."""
    return np.rot90(a)


# ---------------------------------------------------------------- 실험
def exp_clahe(t1, labels, brain):
    hip = ra.label_mask(labels, "hippocampus")
    csf = np.isin(labels, ra.LABEL_GROUPS["inf_ventricle"] + ra.LABEL_GROUPS["lateral_ventricle"])
    wm = ra.label_mask(labels, "white_matter")
    rows = []
    base = ip.normalize(t1, brain)
    r0 = ra.cnr(base, hip, csf, noise_mask=wm)
    rows.append({"clip_limit": "원본", "tile_grid": "-", "cnr_hip_csf": r0["cnr"],
                 "hip_mean": r0["mean_a"], "csf_mean": r0["mean_b"], "wm_std": r0["sigma"]})
    outputs = {}
    for clip in (1.0, 2.0, 4.0, 8.0):
        for tile in (4, 8, 16):
            res = ip.apply(t1, "clahe", {"clip_limit": clip, "tile_grid": tile}, mask=brain)
            r = ra.cnr(res["output"], hip, csf, noise_mask=wm)
            rows.append({"clip_limit": clip, "tile_grid": tile, "cnr_hip_csf": r["cnr"],
                         "hip_mean": r["mean_a"], "csf_mean": r["mean_b"], "wm_std": r["sigma"]})
            outputs[(clip, tile)] = res["output"]
    return rows, base, outputs, (hip, csf, wm)


def exp_denoise(img, labels, brain, name):
    wm = ra.label_mask(labels, "white_matter")
    edge = boundary(ra.label_mask(labels, "hippocampus")) | boundary(ra.label_mask(labels, "lateral_ventricle"))
    base = ip.normalize(img, brain)
    s0, e0 = ra.roi_stats(base, wm)["std"], ra.edge_strength(base, edge)
    rows = [{"image": name, "algorithm": "원본", "params": "-", "wm_std": s0, "wm_std_ratio": 1.0,
             "edge_strength": e0, "edge_ratio": 1.0, "ms": 0.0}]
    outs = {}
    configs = [("gaussian", {"sigma": s}) for s in (0.5, 1.0, 2.0, 3.0)]
    configs += [("bilateral", {"diameter": 7, "sigma_color": c, "sigma_space": sp})
                for c in (10.0, 25.0, 50.0) for sp in (2.0, 4.0)]
    for algo, p in configs:
        res = ip.apply(img, algo, p, mask=brain)
        s, e = ra.roi_stats(res["output"], wm)["std"], ra.edge_strength(res["output"], edge)
        label = ", ".join(f"{k}={v}" for k, v in res["params"].items())
        rows.append({"image": name, "algorithm": algo, "params": label, "wm_std": s, "wm_std_ratio": s / s0,
                     "edge_strength": e, "edge_ratio": e / e0, "ms": res["elapsed_ms"]})
        outs[(algo, label)] = res["output"]
    return rows, base, outs


def exp_otsu(flair, labels):
    """마스크 방식별 비교: 후보가 피질 옆(거짓 양성 자리)인지, 뇌실 옆(뇌실 주변 고신호 자리)인지 센다."""
    wm = ra.label_mask(labels, "white_matter")
    near_cortex = ra.dilate(np.isin(labels, ra.LABEL_GROUPS["cortex"]), 2)
    near_vent = ra.dilate(np.isin(labels, ra.LABEL_GROUPS["lateral_ventricle"]), 3)
    variants = [("백질 전체", wm, 0)] + [(f"전체 깎기 {k}px", wm, k) for k in (1, 2)]
    variants += [(f"피질 쪽만 {k}px 제외", ra.white_matter_core(labels, k), 0) for k in (1, 2, 3)]
    rows, outs = [], {}
    for offset in (1.0, 1.2, 1.5):
        for name, mask, erode in variants:
            res = ip.apply(flair, "otsu", {"offset": offset, "min_size": 5, "erode_px": erode}, mask=mask)
            out, x = res["output"].astype(bool), res["extra"]
            n = max(int(out.sum()), 1)
            rows.append({"offset": offset, "mask": name, "region_pixels": x["region_pixels"],
                         "n_regions": x["n_regions"], "candidate_pixels": x["candidate_pixels"],
                         "candidate_fraction": x["candidate_fraction"],
                         "near_cortex_pct": float((out & near_cortex).sum() / n * 100),
                         "near_ventricle_pct": float((out & near_vent).sum() / n * 100),
                         "ventricle_side_pixels": int((out & near_vent).sum())})
            outs[(offset, name)] = out
    return rows, outs, wm


def exp_quality(t1, flair, brain_t1, brain_fl):
    rows, demo = [], {}
    for name, img, brain in (("T1", t1, brain_t1), ("FLAIR", flair, brain_fl)):
        ref_lap = ref_ghost = None
        for kind, level in [("원본", 0)] + [("움직임", s) for s in (1, 2, 4, 8)] + [("흐림", s) for s in (1.0, 2.0)]:
            if kind == "흐림":
                # 원본 밝기 범위를 유지하려고 정규화 전 영상에 직접 흐림 적용
                import cv2
                test = cv2.GaussianBlur(img.astype(np.float32), (0, 0), level)
            else:
                test = simulate_motion(img, level)
            x = ip.apply(test, "quality", mask=brain)["extra"]
            lap, ghost = x["laplacian_variance"], x["ghost_ratio_pct"]
            ref_lap = ref_lap or lap
            ref_ghost = ref_ghost or ghost
            rows.append({"image": name, "condition": kind, "level": level,
                         "laplacian_var": lap, "lap_ratio": lap / ref_lap,
                         "ghost_ratio_pct": ghost, "ghost_vs_original": ghost / ref_ghost})
            if name == "T1":
                demo[(kind, level)] = test
    return rows, demo


# ---------------------------------------------------------------- 그림
def figures(out, t1_base, clahe_outs, masks, den_base, den_outs, flair_ax, otsu_outs, wm_ax, motion_demo,
            clahe_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for f in ("AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "Malgun Gothic"):
        if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False

    # 1) CLAHE: 원본 vs clip 2/4/8 (tile 8) + 해마·CSF ROI 히스토그램
    hip, csf, _ = masks
    fig, ax = plt.subplots(1, 5, figsize=(19, 4.2))
    panels = [("원본(정규화)", t1_base)] + [(f"CLAHE clip={c}, tile=8", clahe_outs[(c, 8)]) for c in (2.0, 4.0, 8.0)]
    for a, (title, im) in zip(ax, panels):
        a.imshow(show(im), cmap="gray", vmin=0, vmax=255); a.set_title(title); a.axis("off")
        a.contour(show(hip), levels=[0.5], colors="lime", linewidths=0.6)
    for label, im, ls in (("원본", t1_base, "-"), ("clip=4", clahe_outs[(4.0, 8)], "--")):
        for m, c, n in ((hip, "tab:green", "해마"), (csf, "tab:blue", "뇌척수액")):
            ax[4].hist(im[m], bins=40, range=(0, 255), histtype="step", ls=ls, color=c, label=f"{n} {label}")
    ax[4].set_title("ROI 히스토그램"); ax[4].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig_clahe.png", dpi=110); plt.close(fig)

    # 2) 노이즈 제거: 확대 영역 비교
    rows_, cols_ = den_base.shape
    crop = (slice(rows_ // 2 - 40, rows_ // 2 + 40), slice(cols_ // 2 - 40, cols_ // 2 + 40))
    keys = [k for k in den_outs if k[0] == "gaussian" and "sigma=2.0" in k[1]]
    keys += [k for k in den_outs if k[0] == "bilateral" and "sigma_color=25.0" in k[1] and "sigma_space=4.0" in k[1]]
    keys += [k for k in den_outs if k[0] == "bilateral" and "sigma_color=50.0" in k[1] and "sigma_space=4.0" in k[1]]
    fig, ax = plt.subplots(1, 1 + len(keys), figsize=(4.2 * (1 + len(keys)), 4.4))
    ax[0].imshow(show(den_base[crop]), cmap="gray", vmin=0, vmax=255); ax[0].set_title("원본 (확대)")
    for a, k in zip(ax[1:], keys):
        a.imshow(show(den_outs[k][crop]), cmap="gray", vmin=0, vmax=255); a.set_title(f"{k[0]}\n{k[1]}", fontsize=9)
    for a in ax: a.axis("off")
    fig.tight_layout(); fig.savefig(out / "fig_denoise.png", dpi=110); plt.close(fig)

    # 3) Otsu: FLAIR 축상면 + 후보 영역
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.6))
    base = ip.normalize(flair_ax, wm_ax)
    ax[0].imshow(show(base), cmap="gray", vmin=0, vmax=255); ax[0].set_title("FLAIR 축상면")
    ax[0].contour(show(wm_ax), levels=[0.5], colors="yellow", linewidths=0.5)
    for a, key in zip(ax[1:], [(1.2, "백질 전체"), (1.2, "전체 깎기 2px"), (1.2, "피질 쪽만 2px 제외")]):
        o = show(otsu_outs[key].astype(float))
        a.imshow(show(base), cmap="gray", vmin=0, vmax=255)
        a.imshow(np.ma.masked_where(o == 0, o), cmap="autumn", alpha=0.9)
        a.set_title(f"Otsu offset={key[0]}, {key[1]}")
    for a in ax: a.axis("off")
    fig.tight_layout(); fig.savefig(out / "fig_otsu.png", dpi=110); plt.close(fig)

    # 4) 움직임 흉내 영상
    keys = [("원본", 0), ("움직임", 2), ("움직임", 8), ("흐림", 2.0)]
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.2))
    for a, k in zip(ax, keys):
        a.imshow(show(motion_demo[k]), cmap="gray"); a.set_title(f"{k[0]} {k[1] if k[1] else ''}"); a.axis("off")
    fig.tight_layout(); fig.savefig(out / "fig_motion.png", dpi=110); plt.close(fig)

    # 5) CLAHE 설정값별 CNR
    fig, a = plt.subplots(figsize=(6, 4))
    for tile in (4, 8, 16):
        pts = [(r["clip_limit"], r["cnr_hip_csf"]) for r in clahe_rows if r["tile_grid"] == tile]
        a.plot(*zip(*pts), marker="o", label=f"tile={tile}")
    a.axhline(clahe_rows[0]["cnr_hip_csf"], color="gray", ls="--", label="원본")
    a.set_xlabel("clip limit"); a.set_ylabel("CNR (해마 vs 뇌척수액, σ=백질)"); a.legend()
    fig.tight_layout(); fig.savefig(out / "fig_clahe_cnr.png", dpi=110); plt.close(fig)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--t1", type=Path, required=True)
    ap.add_argument("--flair", type=Path, required=True)
    ap.add_argument("--seg", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/experiments"))
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    out = args.out; out.mkdir(parents=True, exist_ok=True)

    # T1 분할을 FLAIR에 겹쳐도 되는지 먼저 확인 (다른 날 촬영 등으로 좌표가 어긋나면 중단)
    for name, path in (("T1", args.t1), ("FLAIR", args.flair)):
        align = ra.check_alignment(args.seg, path)
        print(f"[정합] {name}: {align}")
        if not align["aligned"]:
            sys.exit(f"{name}: {align['message']}")

    # MTA 관상면 (T1, FLAIR 각각의 격자에서)
    m_t1 = find_mta_slice(args.seg, args.t1)
    m_fl = find_mta_slice(args.seg, args.flair)
    t1 = slice_of(args.t1, m_t1["axis"], m_t1["slice_index"])
    lab_t1 = ra.labels_for_slice(args.seg, args.t1, m_t1["axis"], m_t1["slice_index"])
    fl_cor = slice_of(args.flair, m_fl["axis"], m_fl["slice_index"])
    lab_fl = ra.labels_for_slice(args.seg, args.flair, m_fl["axis"], m_fl["slice_index"])
    brain_t1, brain_fl = lab_t1 > 0, lab_fl > 0

    # FLAIR 축상면 (측뇌실 높이) — Fazekas 판독 위치
    ax_axis, ax_idx = axial_index_at(args.seg, args.flair, ra.LABEL_GROUPS["lateral_ventricle"])
    fl_ax = slice_of(args.flair, ax_axis, ax_idx)
    lab_ax = ra.labels_for_slice(args.seg, args.flair, ax_axis, ax_idx)

    clahe_rows, t1_base, clahe_outs, masks = exp_clahe(t1, lab_t1, brain_t1)
    den_t1, den_base, den_outs = exp_denoise(t1, lab_t1, brain_t1, "T1")
    den_fl, _, _ = exp_denoise(fl_cor, lab_fl, brain_fl, "FLAIR")
    otsu_rows, otsu_outs, wm_ax = exp_otsu(fl_ax, lab_ax)
    sharp_rows, motion_demo = exp_quality(t1, fl_cor, brain_t1, brain_fl)

    # ROI 기본 통계 (원본 vs CLAHE 기본값 clip=1·tile=4, 해마 ROI) — ROI 분석 예시
    # 픽셀 넓이는 원본 영상의 복셀 간격으로 계산 (해상도가 다른 MRI에서도 mm²가 맞도록)
    hip = masks[0]
    roi_cmp = ra.compare(t1_base, clahe_outs[(1.0, 4)], hip,
                         pixel_area_mm2=ra.slice_pixel_area_mm2(args.t1, m_t1["axis"]))

    write_csv(out / "clahe.csv", clahe_rows)
    write_csv(out / "denoise.csv", den_t1 + den_fl)
    write_csv(out / "otsu.csv", otsu_rows)
    write_csv(out / "quality.csv", sharp_rows)

    info = (f"- T1 MTA 관상면: axis={m_t1['axis']}, index={m_t1['slice_index']} (A-P {m_t1['world_ap_mm']} mm)\n"
            f"- FLAIR 관상면: axis={m_fl['axis']}, index={m_fl['slice_index']}\n"
            f"- FLAIR 축상면(측뇌실 높이): axis={ax_axis}, index={ax_idx}\n")
    b, a = roi_cmp["before"], roi_cmp["after"]
    summary = [
        "# 영상처리 알고리즘 비교 실험 결과", "",
        "데이터: Zenodo 10.5281/zenodo.7213153 (정상 성인 1명, CC BY 4.0) · ROI: SynthSeg 라벨을 각 단면 격자로 옮김", "",
        info,
        "## 1. CLAHE — 해마 vs 뇌척수액 CNR (잡음 σ = 백질 ROI 표준편차)", "",
        md_table(clahe_rows, ["clip_limit", "tile_grid", "cnr_hip_csf", "hip_mean", "csf_mean", "wm_std"]), "",
        "## 2. 노이즈 제거 — 백질 ROI 표준편차(잡음) vs 구조 경계 세기", "",
        "wm_std_ratio가 작을수록 잡음이 줄었고, edge_ratio가 1에 가까울수록 경계가 보존됨.", "",
        md_table(den_t1 + den_fl, ["image", "algorithm", "params", "wm_std_ratio", "edge_ratio", "ms"]), "",
        "## 3. Otsu — FLAIR 축상면 백질 안 고신호 후보 (마스크 방식 비교, min_size=5)", "",
        "near_cortex_pct: 후보 중 피질 2px 이내 비율(부분 용적 거짓 양성 자리), "
        "near_ventricle_pct: 측뇌실 3px 이내 비율(뇌실 주변 고신호 자리). 대상은 정상인이므로 후보가 적을수록 좋음.", "",
        md_table(otsu_rows, ["offset", "mask", "region_pixels", "n_regions", "candidate_pixels",
                             "candidate_fraction", "near_cortex_pct", "near_ventricle_pct",
                             "ventricle_side_pixels"]), "",
        "## 4. 품질 지표 — 움직임·흐림 흉내 영상 (라플라시안 분산 vs 배경 고스트 비율)", "",
        md_table(sharp_rows, ["image", "condition", "level", "laplacian_var", "lap_ratio",
                              "ghost_ratio_pct", "ghost_vs_original"]), "",
        "## 5. ROI 분석 예시 — 해마 ROI, 원본 vs CLAHE(기본값 clip=1, tile=4)", "",
        "| | 픽셀 수 | 넓이(mm²) | 평균 | 표준편차 | 최솟값 | 최댓값 |", "|---|---|---|---|---|---|---|",
        f"| 원본 | {b['n_pixels']} | {b['area_mm2']} | {b['mean']:.1f} | {b['std']:.1f} | {b['min']:.1f} | {b['max']:.1f} |",
        f"| CLAHE | {a['n_pixels']} | {a['area_mm2']} | {a['mean']:.1f} | {a['std']:.1f} | {a['min']:.1f} | {a['max']:.1f} |",
        "",
    ]
    (out / "summary.md").write_text("\n".join(summary), encoding="utf-8")
    if not args.no_figures:
        figures(out, t1_base, clahe_outs, masks, den_base, den_outs, fl_ax, otsu_outs, wm_ax, motion_demo,
                clahe_rows)
    print((out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

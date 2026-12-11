"""ADNI AD·CN 그룹 비교: DICOM → NIfTI → SynthSeg → 해마·뇌실·MTA 지표·Evans index.

ADNI 약관(재배포 금지) 때문에
- 원본·중간 파일·개인별 결과는 모두 data/adni/ 아래에만 둔다 (git 제외)
- 화면에는 그룹 요약(평균, 표준편차, 효과 크기, AUC)만 출력하고 대상자 ID는 출력하지 않는다
- 개인별 결과 표에는 ADNI ID 대신 익명 번호(AD_01, CN_01 …)만 쓴다

사용 (웹 환경 python, SYNTHSEG_DIR·SYNTHSEG_PYTHON 설정 필요)
    python scripts/adni_analyze.py --zips data/adni --selected data/adni/selected.csv
이미 끝난 증례는 건너뛰므로 중간에 멈춰도 다시 실행하면 이어서 한다.

결과 (data/adni/results/)
    cases.csv        증례별 지표 (익명 번호, 그룹, 나이, 성별, 지표)
    summary.md       그룹 비교 표 (보고서용)
    fig_groups.png   지표별 그룹 분포, fig_roc.png ROC 곡선
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import statistics
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai.dicom_converter import DicomConversionError, convert_series  # noqa: E402
from ai.inference import analyze_mri  # noqa: E402

# 비교할 지표: (키, 화면 이름, AD에서 예상 방향 +1=커짐 / -1=작아짐)
METRICS = [
    ("hippocampus_ml", "해마 부피 (mL, 좌+우)", -1),
    ("hippocampus_icv_pct", "해마 / 머리 안 전체 (%)", -1),
    ("inf_ventricle_ml", "측두각 부피 (mL, 좌+우)", +1),
    ("mta_ratio", "측두각/해마 비율 (좌우 평균)", +1),
    ("ventricle_icv_pct", "측뇌실 / 머리 안 전체 (%)", +1),
    ("evans_index", "Evans index", +1),
]
IMAGE_DIR = re.compile(r"^I?(\d+)$")


def unzip_all(zip_dir: Path, dest: Path) -> None:
    for z in sorted(zip_dir.glob("*.zip")):
        marker = dest / f".{z.name}.done"
        if marker.exists():
            continue
        with zipfile.ZipFile(z) as zf:
            zf.extractall(dest)
        marker.touch()


def find_series(root: Path) -> dict[str, Path]:
    """영상 ID 폴더(I123456) → 그 폴더 경로. 폴더 안에 DICOM 파일이 있는 것만."""
    found = {}
    for d in root.rglob("*"):
        m = IMAGE_DIR.match(d.name) if d.is_dir() else None
        if m and any(p.is_file() and not p.name.startswith(".") for p in d.iterdir()):
            found[m.group(1)] = d
    return found


def load_selected(path: Path) -> list[dict]:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    norm = {k.strip().lower(): k for k in rows[0]}
    pick = lambda *names: next(norm[n] for n in names if n in norm)  # noqa: E731
    k_id, k_grp = pick("image id", "image data id"), pick("research group", "group")
    k_age, k_sex = pick("age"), pick("sex", "gender")
    return [{"case_id": r["case_id"], "image_id": re.sub(r"\D", "", r[k_id]), "group": r[k_grp].strip().upper(),
             "age": float(r[k_age]), "sex": r[k_sex]} for r in rows]


def metrics_from(result: dict) -> dict:
    v = result["volumes_ml"]
    hip = v["hippocampus_left"] + v["hippocampus_right"]
    inf = v["inf_ventricle_left"] + v["inf_ventricle_right"]
    total = v["all_labels_total"]
    ratios = [s["ratio"] for s in result["mta"].get("index", {}).values() if s.get("ratio") is not None] \
        if result["mta"].get("available") else []
    return {
        "hippocampus_ml": round(hip, 3),
        "hippocampus_icv_pct": round(hip / total * 100, 4),
        "inf_ventricle_ml": round(inf, 3),
        "mta_ratio": round(statistics.mean(ratios), 4) if ratios else None,
        "ventricle_icv_pct": round((v["ventricle_left"] + v["ventricle_right"]) / total * 100, 4),
        "evans_index": result["evans"].get("evans_index") if result["evans"].get("available") else None,
        "all_labels_ml": round(total, 1),
        "inference_time_sec": result["inference_time_sec"],
    }


def auc(pos: list[float], neg: list[float]) -> float:
    """pos가 neg보다 클 확률 (동점 0.5). = Mann–Whitney U / (n1 n2)."""
    p, n = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((p > n).sum() + 0.5 * (p == n).sum()) / (p.size * n.size))


def cohen_d(a: list[float], b: list[float]) -> float:
    sa, sb = statistics.stdev(a), statistics.stdev(b)
    pooled = (((len(a) - 1) * sa ** 2 + (len(b) - 1) * sb ** 2) / (len(a) + len(b) - 2)) ** 0.5
    return (statistics.mean(a) - statistics.mean(b)) / pooled if pooled else float("nan")


def bootstrap_auc_ci(pos, neg, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos), np.asarray(neg)
    vals = [auc(rng.choice(pos, pos.size), rng.choice(neg, neg.size)) for _ in range(n)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def compare(rows: list[dict]) -> list[dict]:
    out = []
    for key, label, sign in METRICS:
        ad = [r[key] for r in rows if r["group"] == "AD" and r.get(key) is not None]
        cn = [r[key] for r in rows if r["group"] == "CN" and r.get(key) is not None]
        if len(ad) < 2 or len(cn) < 2:
            continue
        # 예상 방향으로 AD를 잘 가를수록 AUC가 1에 가깝게 (해마는 작을수록 AD)
        a_s, c_s = [sign * x for x in ad], [sign * x for x in cn]
        lo, hi = bootstrap_auc_ci(a_s, c_s)
        out.append({"key": key, "label": label, "n_ad": len(ad), "n_cn": len(cn),
                    "ad_mean": statistics.mean(ad), "ad_sd": statistics.stdev(ad),
                    "cn_mean": statistics.mean(cn), "cn_sd": statistics.stdev(cn),
                    "diff_pct": (statistics.mean(ad) - statistics.mean(cn)) / statistics.mean(cn) * 100,
                    "cohen_d": cohen_d(ad, cn), "auc": auc(a_s, c_s), "auc_lo": lo, "auc_hi": hi})
    return out


def write_summary(out: Path, rows: list[dict], comp: list[dict], failed: int) -> str:
    def grp(g):
        r = [x for x in rows if x["group"] == g]
        ages = [x["age"] for x in r]
        return f"{g} {len(r)}명 (나이 {statistics.mean(ages):.1f} ± {statistics.stdev(ages):.1f})" if len(r) > 1 else f"{g} {len(r)}명"
    lines = [
        "# ADNI AD·CN 그룹 비교 (SynthSeg 1.0, crop 160 + fast)", "",
        f"- 대상: {grp('AD')}, {grp('CN')}, 분석 실패 {failed}건",
        "- 데이터: ADNI2, 3T Siemens 시상면 3D MPRAGE, 70~85세, 성별·나이 짝짓기 (scripts/adni_select.py)",
        "- AUC: 지표 하나로 AD와 CN을 가르는 능력 (0.5 = 우연, 1 = 완벽). 95% 신뢰구간은 부트스트랩 2000회",
        "- 원본 영상과 개인별 값은 ADNI 약관에 따라 공개하지 않음", "",
        "| 지표 | AD 평균 ± SD | CN 평균 ± SD | 차이 | Cohen d | AUC (95% CI) |",
        "|---|---|---|---|---|---|",
    ]
    for c in comp:
        lines.append(f"| {c['label']} | {c['ad_mean']:.3f} ± {c['ad_sd']:.3f} | {c['cn_mean']:.3f} ± {c['cn_sd']:.3f} | "
                     f"{c['diff_pct']:+.1f}% | {c['cohen_d']:+.2f} | {c['auc']:.2f} ({c['auc_lo']:.2f}–{c['auc_hi']:.2f}) |")
    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text, encoding="utf-8")
    return text


def figures(out: Path, rows: list[dict], comp: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["AppleGothic", "NanumGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    n = len(comp)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.6))
    for ax, c in zip(np.atleast_1d(axes), comp):
        data = [[r[c["key"]] for r in rows if r["group"] == g and r.get(c["key"]) is not None] for g in ("CN", "AD")]
        ax.boxplot(data, tick_labels=["CN", "AD"], widths=0.5, showfliers=False)
        for i, d in enumerate(data, 1):
            ax.scatter(np.full(len(d), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(d)), d, s=10, alpha=0.6)
        ax.set_title(f"{c['label']}\nAUC {c['auc']:.2f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_groups.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    for c in comp:
        sign = next(s for k, _, s in METRICS if k == c["key"])
        ad = np.array([sign * r[c["key"]] for r in rows if r["group"] == "AD" and r.get(c["key"]) is not None])
        cn = np.array([sign * r[c["key"]] for r in rows if r["group"] == "CN" and r.get(c["key"]) is not None])
        th = np.unique(np.concatenate([ad, cn, [np.inf]]))[::-1]
        tpr = [(ad >= t).mean() for t in th]
        fpr = [(cn >= t).mean() for t in th]
        ax.plot([0, *fpr], [0, *tpr], label=f"{c['label']} ({c['auc']:.2f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xlabel("1 - 특이도 (CN을 AD로 잘못 분류)")
    ax.set_ylabel("민감도 (AD를 AD로)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_roc.png", dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", type=Path, default=Path("data/adni"), help="ADNI 다운로드 zip이 있는 폴더")
    ap.add_argument("--selected", type=Path, default=Path("data/adni/selected.csv"))
    ap.add_argument("--work", type=Path, default=Path("data/adni/work"))
    ap.add_argument("--out", type=Path, default=Path("data/adni/results"))
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    for p in (args.work, args.out):
        p.mkdir(parents=True, exist_ok=True)
        if "data" not in p.resolve().parts:
            sys.exit(f"ADNI 작업 폴더는 data/ 아래여야 합니다 (git 제외): {p}")

    cases = load_selected(args.selected)
    unzip_all(args.zips, args.work / "dicom")
    series = find_series(args.work / "dicom")
    print(f"선택 {len(cases)}건, 압축에서 찾은 영상 {len(series)}건, "
          f"일치 {sum(c['image_id'] in series for c in cases)}건")

    rows, failed = [], 0
    for i, c in enumerate(cases, 1):
        cache = args.work / "cases" / f"{c['case_id']}.json"
        if cache.exists():
            res = json.loads(cache.read_text())
        else:
            if c["image_id"] not in series:
                print(f"[{i}/{len(cases)}] {c['case_id']}: 압축에 영상 없음")
                failed += 1
                continue
            try:
                nifti = convert_series(series[c["image_id"]], args.work / "nifti", name=c["case_id"])
            except DicomConversionError as e:
                print(f"[{i}/{len(cases)}] {c['case_id']}: 변환 실패 ({str(e).splitlines()[0][:80]})")
                failed += 1
                continue
            r = analyze_mri(nifti, args.work / "seg" / c["case_id"])
            if r["status"] != "success":
                print(f"[{i}/{len(cases)}] {c['case_id']}: 분석 실패 ({r['message'][:80]})")
                failed += 1
                continue
            res = {**{k: c[k] for k in ("case_id", "group", "age", "sex")}, **metrics_from(r),
                   "synthseg_settings": r.get("synthseg_settings"), "tilt_deg": r["mta"].get("slice", {}).get("tilt_deg")}
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(res, ensure_ascii=False))
            print(f"[{i}/{len(cases)}] {c['case_id']}: 완료 ({res['inference_time_sec']}초)")
        rows.append(res)

    if not rows:
        sys.exit("분석된 증례가 없습니다.")
    keys = ["case_id", "group", "age", "sex", *[k for k, _, _ in METRICS], "all_labels_ml", "inference_time_sec"]
    with open(args.out / "cases.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    comp = compare(rows)
    print()
    print(write_summary(args.out, rows, comp, failed))
    if comp and not args.no_figures:
        figures(args.out, rows, comp)
        print(f"그림: {args.out / 'fig_groups.png'}, {args.out / 'fig_roc.png'}")
    shutil.rmtree(args.work / "tmp", ignore_errors=True)


if __name__ == "__main__":
    main()

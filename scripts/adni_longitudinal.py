"""ADNI 추적 MRI로 '이전 MRI와 비교' 검증: 같은 사람의 기준·추적 영상을 웹과 같은 코드로 비교한다.

- 1년 추적 쌍(1y): 1년당 해마 변화율이 AD에서 더 빠른지, 문헌값(정상 노인 약 1~1.5%/년, AD 약 3~5%/년)과
  맞는지, 빨간 칸이 AD에서 더 많이 뜨는지
- 3개월 재촬영 쌍(3m): 실제 변화가 거의 없는 쌍 → 측정 오차와 '가짜 빨간 칸' 비율

웹과 같은 함수: ai.inference.analyze_mri (SynthSeg 설정 동일), ai.longitudinal.compare_scans (12구간, 같은 표시 기준).
기준 영상 분할은 scripts/adni_analyze.py가 만든 data/adni/work/seg/<case_id>/ 것을 그대로 쓴다.

ADNI 약관(재배포 금지) 때문에 화면에는 그룹 요약만 출력하고, 쌍별 결과는 익명 번호로 data/adni/ 아래에만 저장한다.

사용 (웹 환경 python, SYNTHSEG_DIR·SYNTHSEG_PYTHON 설정 필요)
    python scripts/adni_longitudinal.py
이미 끝난 쌍은 건너뛰므로 중간에 멈춰도 다시 실행하면 이어서 한다.

결과 (data/adni/results_long/)
    pairs.csv     쌍별 결과 (익명 번호, 그룹, 구분, 간격, 변화율, 빨간 칸 수)
    summary.md    그룹 요약 (보고서용)
    fig_long.png  그룹별 1년당 해마 변화율, 빨간 칸 수
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from adni_analyze import auc, bootstrap_auc_ci, find_series, unzip_all  # noqa: E402
from ai.dicom_converter import DicomConversionError, convert_series  # noqa: E402
from ai.inference import analyze_mri  # noqa: E402
from ai.longitudinal import compare_scans  # noqa: E402

LITERATURE = "정상 노인 약 1~1.5%/년, 알츠하이머 약 3~5%/년 (Barnes 2009 메타분석)"


def ymd(text: str) -> str:
    for f in ("%m/%d/%Y", "%Y-%m-%d", "%m/%d/%y", "%Y/%m/%d"):
        try:
            return datetime.strptime(text.strip(), f).strftime("%Y%m%d")
        except ValueError:
            continue
    raise ValueError(f"날짜 형식을 모릅니다: {text!r}")


def baseline_seg(work: Path, case_id: str) -> Path:
    p = work / "seg" / case_id / f"{case_id}_synthseg.nii.gz"
    if not p.exists():
        raise FileNotFoundError(f"기준 분할이 없습니다 (adni_analyze.py 먼저): {case_id}")
    return p


def pair_result(comp: dict) -> dict:
    """비교 결과에서 요약 값만 (구간별 원자료는 저장하지 않는다)."""
    pt = comp["left"]["hippo_prior_ml"] + comp["right"]["hippo_prior_ml"]
    ct = comp["left"]["hippo_current_ml"] + comp["right"]["hippo_current_ml"]
    return {
        "hippo_change_pct_left": comp["left"]["hippo_change_pct"],
        "hippo_change_pct_right": comp["right"]["hippo_change_pct"],
        "annual_rate_left": comp["left"]["annual_rate_pct"],
        "annual_rate_right": comp["right"]["annual_rate_pct"],
        "hippo_change_pct_total": round((ct - pt) / pt * 100, 2),
        "flagged_left": sum(b["flagged"] for b in comp["left"]["bins"]),
        "flagged_right": sum(b["flagged"] for b in comp["right"]["bins"]),
        "flagged_total": comp["flagged_count"],
    }


def annual_total(row: dict) -> float | None:
    """1년 추적 쌍만 1년당 변화율을 계산한다. 3개월 재촬영은 오차 대조군이라 연율로 늘리지 않는다."""
    if row["kind"] != "1y":
        return None
    years = row["gap_days"] / 365.25
    return round(((1 + row["hippo_change_pct_total"] / 100) ** (1 / years) - 1) * 100, 2)


def describe(values: list[float]) -> str:
    if not values:
        return "—"
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):+.2f} ± {sd:.2f} (중앙값 {statistics.median(values):+.2f})"


def summarize(rows: list[dict], failed: int) -> str:
    lines = ["# ADNI 추적 MRI 검증 (이전 MRI와 비교)", "",
             f"분석된 쌍 {len(rows)}개, 실패 {failed}개. 웹과 같은 함수(analyze_mri, compare_scans)·같은 표시 기준.", ""]
    one = [r for r in rows if r["kind"] == "1y"]
    if one:
        lines += ["## 1년 추적", "",
                  "| 그룹 | 쌍 | 간격 (일) | 해마 변화 (%/년, 좌+우) | 빨간 칸 (24칸 중) | 빨간 칸 ≥1 |",
                  "|---|---|---|---|---|---|"]
        for g in ("CN", "AD"):
            rs = [r for r in one if r["group"] == g]
            if not rs:
                continue
            rates = [r["annual_rate_total"] for r in rs if r["annual_rate_total"] is not None]
            flags = [r["flagged_total"] for r in rs]
            lines.append(f"| {g} | {len(rs)} | {statistics.mean(r['gap_days'] for r in rs):.0f} | {describe(rates)} "
                         f"| {statistics.mean(flags):.1f} (범위 {min(flags)}~{max(flags)}) "
                         f"| {sum(f >= 1 for f in flags)}/{len(rs)} |")
        ad = [-r["annual_rate_total"] for r in one if r["group"] == "AD" and r["annual_rate_total"] is not None]
        cn = [-r["annual_rate_total"] for r in one if r["group"] == "CN" and r["annual_rate_total"] is not None]
        if ad and cn:
            lo, hi = bootstrap_auc_ci(ad, cn)
            lines += ["", f"1년당 해마 감소 속도로 AD·CN 구분: AUC {auc(ad, cn):.2f} (부트스트랩 95% 구간 {lo:.2f}~{hi:.2f}). "
                      "표본 안 그룹 비교값이며 진단 정확도가 아니다.",
                      f"문헌값: {LITERATURE}."]
        fa = [r["flagged_total"] for r in one if r["group"] == "AD"]
        fc = [r["flagged_total"] for r in one if r["group"] == "CN"]
        if fa and fc:
            lines.append(f"빨간 칸 수로 AD·CN 구분: AUC {auc(fa, fc):.2f}.")
    three = [r for r in rows if r["kind"] == "3m"]
    if three:
        changes = [abs(r["hippo_change_pct_total"]) for r in three]
        flags = [r["flagged_total"] for r in three]
        lines += ["", "## 3개월 재촬영 (실제 변화가 거의 없는 쌍 → 측정 오차)", "",
                  f"- 쌍 {len(three)}개 (AD {sum(r['group'] == 'AD' for r in three)}, CN {sum(r['group'] == 'CN' for r in three)}), "
                  f"간격 평균 {statistics.mean(r['gap_days'] for r in three):.0f}일",
                  f"- 해마 전체 변화의 절댓값: 평균 {statistics.mean(changes):.2f}%, 중앙값 {statistics.median(changes):.2f}%, "
                  f"최대 {max(changes):.2f}%",
                  f"- 빨간 칸: 평균 {statistics.mean(flags):.2f}칸 / 24칸, 1칸 이상 뜬 쌍 {sum(f >= 1 for f in flags)}/{len(three)}",
                  "- 3개월 간격은 1년당 변화율을 계산하지 않는다 (웹과 같은 규칙)."]
    return "\n".join(lines) + "\n"


def figure(out: Path, rows: list[dict]) -> None:
    """그룹 분포만 그린다 (상자그림). 약관상 보고서에는 사람별 값을 싣지 않으므로 개별 점은 찍지 않는다."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    one = [r for r in rows if r["kind"] == "1y" and r["annual_rate_total"] is not None]
    box = dict(showmeans=True, showfliers=False, widths=0.5, patch_artist=True,
               medianprops={"color": "black"}, meanprops={"marker": "^", "markerfacecolor": "white",
                                                         "markeredgecolor": "black"})
    colors = {"CN": "#4C9BE8", "AD": "#E8684A", "3m": "#B0B0B0"}
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))

    rates = [[r["annual_rate_total"] for r in one if r["group"] == g] for g in ("CN", "AD")]
    b = ax[0].boxplot(rates, tick_labels=[f"CN 1년 (n={len(rates[0])})", f"AD 1년 (n={len(rates[1])})"], **box)
    for patch, g in zip(b["boxes"], ("CN", "AD")):
        patch.set_facecolor(colors[g]); patch.set_alpha(0.6)
    ax[0].axhspan(-1.5, -1.0, color=colors["CN"], alpha=0.15, label="문헌 정상 노인 (−1~−1.5)")
    ax[0].axhspan(-5.0, -3.0, color=colors["AD"], alpha=0.15, label="문헌 AD (−3~−5)")
    ax[0].axhline(0, color="gray", lw=0.8)
    ax[0].set_ylabel("해마 부피 변화 (%/년, 좌+우)")
    ax[0].set_title("1년당 해마 변화율")
    ax[0].legend(fontsize=8, loc="lower left")

    groups = [("3m", "3개월 재촬영"), ("CN", "CN 1년"), ("AD", "AD 1년")]
    data = [[r["flagged_total"] for r in rows if r["kind"] == "3m"],
            *[[r["flagged_total"] for r in one if r["group"] == g] for g in ("CN", "AD")]]
    b = ax[1].boxplot(data, tick_labels=[f"{name} (n={len(d)})" for (_, name), d in zip(groups, data)], **box)
    for patch, (g, _) in zip(b["boxes"], groups):
        patch.set_facecolor(colors[g]); patch.set_alpha(0.6)
    ax[1].set_ylabel("빨간 칸 수 (24칸 중)")
    ax[1].set_title("이전 MRI 비교: 빨간 칸")
    fig.text(0.5, 0.005, "상자: 사분위 범위, 가로선: 중앙값, ▲: 평균. 수염은 1.5×IQR 안. 사람별 값은 표시하지 않음.",
             ha="center", fontsize=8, color="gray")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig_long.png", dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", type=Path, default=Path("data/adni"))
    ap.add_argument("--selected", type=Path, default=Path("data/adni/selected.csv"))
    ap.add_argument("--followup", type=Path, default=Path("data/adni/followup.csv"))
    ap.add_argument("--work", type=Path, default=Path("data/adni/work"))
    ap.add_argument("--out", type=Path, default=Path("data/adni/results_long"))
    args = ap.parse_args()
    for p in (args.work, args.out):
        p.mkdir(parents=True, exist_ok=True)
        if "data" not in p.resolve().parts:
            sys.exit(f"ADNI 작업 폴더는 data/ 아래여야 합니다 (git 제외): {p}")

    base_date = {r["case_id"]: ymd(r["Study Date"]) for r in csv.DictReader(open(args.selected, encoding="utf-8"))}
    pairs = list(csv.DictReader(open(args.followup, encoding="utf-8")))
    pairs.sort(key=lambda p: p["kind"] != "1y")   # 핵심인 1년 추적 먼저 (중간에 멈춰도 그룹 비교가 가능하게)
    unzip_all(args.zips, args.work / "dicom")
    series = find_series(args.work / "dicom")
    print(f"추적 쌍 {len(pairs)}개, 압축에서 찾은 추적 영상 {sum(p['followup_image_id'] in series for p in pairs)}개")

    rows, failed = [], 0
    for i, p in enumerate(pairs, 1):
        name = f"{p['case_id']}_{p['kind']}"
        cache = args.work / "pairs" / f"{name}.json"
        if cache.exists():
            row = json.loads(cache.read_text())
            row["annual_rate_total"] = annual_total(row)   # 계산 규칙이 바뀌어도 캐시 결과에 다시 적용
            rows.append(row)
            continue
        tag = f"[{i}/{len(pairs)}] {name}"
        if p["followup_image_id"] not in series:
            print(f"{tag}: 압축에 영상 없음")
            failed += 1
            continue
        try:
            nifti = convert_series(series[p["followup_image_id"]], args.work / "nifti_fu", name=name)
        except DicomConversionError as e:
            print(f"{tag}: 변환 실패 ({str(e).splitlines()[0][:80]})")
            failed += 1
            continue
        r = analyze_mri(nifti, args.work / "seg_fu" / name)
        if r["status"] != "success":
            print(f"{tag}: 분석 실패 ({r['message'][:80]})")
            failed += 1
            continue
        current_seg = Path(r["segmentation_path"])
        comp = compare_scans(baseline_seg(args.work, p["case_id"]), current_seg,
                             base_date[p["case_id"]], ymd(p["study_date"]))
        row = {"case_id": p["case_id"], "group": p["group"], "kind": p["kind"], "gap_days": int(p["gap_days"]),
               **pair_result(comp), "inference_time_sec": r["inference_time_sec"]}
        row["annual_rate_total"] = annual_total(row)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(row, ensure_ascii=False))
        rows.append(row)
        print(f"{tag}: 완료 ({r['inference_time_sec']}초)")

    if not rows:
        sys.exit("분석된 쌍이 없습니다.")
    keys = list(rows[0])
    with open(args.out / "pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    text = summarize(rows, failed)
    (args.out / "summary.md").write_text(text, encoding="utf-8")
    print()
    print(text)
    figure(args.out, rows)
    print(f"그림: {args.out / 'fig_long.png'}")


if __name__ == "__main__":
    main()

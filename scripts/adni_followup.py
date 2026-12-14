"""ADNI 추적 MRI 목록: 이미 고른 AD·CN 대상자(selected.csv)마다 기준 촬영 약 1년 뒤 영상을 고른다.

이전 MRI 비교(빨간 칸·1년당 해마 변화율)를 실제 추적 검사로 검증하기 위한 다운로드 목록이다.
ADNI 약관(재배포 금지) 때문에 화면에는 인원·간격 요약만 출력하고, 대상자 ID·영상 ID는 data/adni/ 파일로만 저장한다.

규칙
- 같은 대상자, 같은 설명(MPRAGE), 같은 장비 모델(Imaging Protocol의 Mfg Model)
- 1년 추적: 기준 뒤 300~480일 중 365일에 가장 가까운 것
- --rescan: 기준 뒤 60~150일 영상(3개월 재촬영)도 고른다 → 실제 변화가 거의 없는 쌍으로 측정 오차 추정

사용
    python scripts/adni_followup.py data/adni/idaSearch_<날짜>.csv [--rescan]

출력 (data/adni/)
    followup.csv              case_id, 구분(1y/3m), 간격(일), 영상 ID 등
    followup_image_ids.txt    IDA에 붙여 넣을 영상 ID (쉼표로 구분)
"""
from __future__ import annotations

import argparse
import csv
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

OUT = Path("data/adni")
DATE_FORMATS = ("%m/%d/%Y", "%Y-%m-%d", "%m/%d/%y", "%Y/%m/%d")
WINDOWS = {"1y": (300, 480, 365), "3m": (60, 150, 90)}


def parse_date(text: str):
    for f in DATE_FORMATS:
        try:
            return datetime.strptime(text.strip(), f)
        except ValueError:
            continue
    return None


def model(row: dict) -> str:
    m = re.search(r"Mfg Model=([^;]+)", row.get("Imaging Protocol", ""))
    return m.group(1).strip() if m else ""


def pick(base: dict, candidates: list[dict], window) -> tuple[int, dict] | None:
    lo, hi, target = window
    b = parse_date(base["Study Date"])
    found = []
    for r in candidates:
        t = parse_date(r["Study Date"])
        if t is None or r["Image ID"] == base["Image ID"] or r.get("Description") != base.get("Description"):
            continue
        if model(r) != model(base):
            continue
        gap = (t - b).days
        if lo <= gap <= hi:
            found.append((abs(gap - target), gap, r))
    if not found:
        return None
    _, gap, r = min(found, key=lambda x: (x[0], x[2]["Image ID"]))
    return gap, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("search_csv")
    ap.add_argument("--rescan", action="store_true", help="3개월 재촬영 쌍도 고른다")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.search_csv, newline="")))
    selected = list(csv.DictReader(open(OUT / "selected.csv", newline="")))
    by_subject = defaultdict(list)
    for r in rows:
        by_subject[r["Subject ID"]].append(r)

    kinds = ["1y"] + (["3m"] if args.rescan else [])
    out, gaps, missing = [], defaultdict(list), Counter()
    for base in selected:
        group = base["Research Group"]
        for kind in kinds:
            hit = pick(base, by_subject[base["Subject ID"]], WINDOWS[kind])
            if hit is None:
                missing[(group, kind)] += 1
                continue
            gap, r = hit
            gaps[(group, kind)].append(gap)
            out.append({"case_id": base["case_id"], "kind": kind, "gap_days": gap,
                        "base_image_id": base["Image ID"], "followup_image_id": r["Image ID"],
                        "subject": base["Subject ID"], "group": group, "visit": r["Visit"],
                        "study_date": r["Study Date"], "model": model(r)})

    with open(OUT / "followup.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    (OUT / "followup_image_ids.txt").write_text(",".join(r["followup_image_id"] for r in out))

    print(f"저장: {OUT / 'followup.csv'}, {OUT / 'followup_image_ids.txt'} (영상 {len(out)}개)")
    for (group, kind), g in sorted(gaps.items()):
        print(f"  {group} {kind}: {len(g)}명 · 간격 평균 {statistics.mean(g):.0f}일 (범위 {min(g)}~{max(g)})"
              f" · 해당 없음 {missing[(group, kind)]}명")


if __name__ == "__main__":
    main()

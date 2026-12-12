"""ADNI 검색 결과 CSV에서 AD·CN 대상자를 나이·성별 맞춰 고른다.

ADNI 약관(재배포 금지) 때문에 이 스크립트는 화면에 대상자 ID·개인별 값을 출력하지 않는다.
요약(인원, 평균 나이, 성별 수)만 출력하고, 고른 목록은 data/adni/ 아래 파일로만 저장한다.
data/는 git에 올리지 않는다.

사용
    python scripts/adni_select.py data/adni/<검색결과>.csv --n 30

출력 (data/adni/)
    selected.csv        고른 영상 목록 (원래 열 + 익명 번호 case_id: AD_01, CN_01 ...)
    image_ids.txt       IDA에 붙여 넣을 영상 ID (쉼표로 구분)
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

# IDA 검색 결과 CSV 열 이름은 버전마다 조금씩 달라서 후보 이름으로 찾는다
COLUMNS = {
    "image_id": ("image data id", "image id", "imageuid", "image_id"),
    "subject": ("subject", "subject id", "ptid", "subject_id"),
    "group": ("group", "research group", "dx group"),
    "sex": ("sex", "gender"),
    "age": ("age",),
    "visit": ("visit",),
    "description": ("description", "image description"),
    "type": ("type", "image type"),
    "date": ("acq date", "acquisition date", "scan date", "study date"),
}
EXCLUDE_DESC = re.compile(r"repeat|repe|mpr-r|\bnd\b", re.IGNORECASE)   # 재촬영본 등
DATE_FORMATS = ("%m/%d/%Y", "%Y-%m-%d", "%m/%d/%y", "%Y/%m/%d")


def find_columns(header: list[str]) -> dict[str, str]:
    norm = {h.strip().lower(): h for h in header}
    found = {}
    for key, names in COLUMNS.items():
        for n in names:
            if n in norm:
                found[key] = norm[n]
                break
    missing = [k for k in ("image_id", "subject", "group", "sex", "age") if k not in found]
    if missing:
        sys.exit(f"CSV에서 필요한 열을 찾지 못했습니다: {missing}. 열 이름: {list(norm)}")
    return found


def parse_date(text: str):
    for f in DATE_FORMATS:
        try:
            return datetime.strptime(text.strip(), f)
        except ValueError:
            continue
    return datetime.max


def first_scan_per_subject(rows: list[dict], col: dict) -> list[dict]:
    """한 사람당 가장 이른 원본 MPRAGE 1건."""
    keep = []
    for r in rows:
        desc = r.get(col.get("description", ""), "") or ""
        if EXCLUDE_DESC.search(desc):
            continue
        if "type" in col and r[col["type"]].strip().lower() not in ("original", ""):
            continue
        keep.append(r)
    by_subject: dict[str, dict] = {}
    for r in keep:
        s = r[col["subject"]]
        d = parse_date(r[col["date"]]) if "date" in col else datetime.max
        if s not in by_subject or d < by_subject[s][0]:
            by_subject[s] = (d, r)
    return [v[1] for v in by_subject.values()]


def match(ad: list[dict], cn: list[dict], col: dict, n: int, max_gap: float, seed: int):
    """AD 한 명마다 같은 성별·가장 가까운 나이의 CN을 짝지음 (중복 없이)."""
    rng = random.Random(seed)
    ad = ad[:]
    rng.shuffle(ad)
    pool = cn[:]
    pairs = []
    for a in ad:
        if len(pairs) >= n:
            break
        age_a = float(a[col["age"]])
        same = [c for c in pool if c[col["sex"]] == a[col["sex"]]]
        if not same:
            continue
        best = min(same, key=lambda c: abs(float(c[col["age"]]) - age_a))
        if abs(float(best[col["age"]]) - age_a) <= max_gap:
            pairs.append((a, best))
            pool.remove(best)
    return pairs


def summary(name: str, rows: list[dict], col: dict) -> str:
    ages = [float(r[col["age"]]) for r in rows]
    sexes = [r[col["sex"]] for r in rows]
    return (f"{name}: {len(rows)}명, 나이 {statistics.mean(ages):.1f} ± {statistics.pstdev(ages):.1f} "
            f"({min(ages):.0f}~{max(ages):.0f}), 성별 " +
            ", ".join(f"{s} {sexes.count(s)}" for s in sorted(set(sexes))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--n", type=int, default=30, help="그룹당 인원")
    ap.add_argument("--max-age-gap", type=float, default=3.0, help="짝지을 때 허용 나이 차이 (세)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/adni"))
    args = ap.parse_args()

    with open(args.csv, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        header = reader.fieldnames or []
    col = find_columns(header)
    print(f"전체 {len(rows)}건, 사용 열: {sorted(col)}")

    first = first_scan_per_subject(rows, col)
    ad = [r for r in first if r[col["group"]].strip().upper() == "AD"]
    cn = [r for r in first if r[col["group"]].strip().upper() == "CN"]
    print(f"한 사람당 1건으로 줄인 뒤: AD {len(ad)}명, CN {len(cn)}명")

    pairs = match(ad, cn, col, args.n, args.max_age_gap, args.seed)
    if len(pairs) < args.n:
        print(f"주의: 조건에 맞는 짝이 {len(pairs)}쌍뿐입니다 (요청 {args.n}). --max-age-gap을 늘려 보세요.")
    sel_ad = [a for a, _ in pairs]
    sel_cn = [c for _, c in pairs]
    print(summary("AD", sel_ad, col))
    print(summary("CN", sel_cn, col))
    gaps = [abs(float(a[col["age"]]) - float(c[col["age"]])) for a, c in pairs]
    if gaps:
        print(f"짝별 나이 차이: 평균 {statistics.mean(gaps):.1f}세, 최대 {max(gaps):.1f}세")

    args.out.mkdir(parents=True, exist_ok=True)
    out_rows = []
    for i, r in enumerate(sel_ad, 1):
        out_rows.append({"case_id": f"AD_{i:02d}", **r})
    for i, r in enumerate(sel_cn, 1):
        out_rows.append({"case_id": f"CN_{i:02d}", **r})
    with open(args.out / "selected.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", *header])
        w.writeheader()
        w.writerows(out_rows)
    ids = [r[col["image_id"]].strip() for r in out_rows]
    (args.out / "image_ids.txt").write_text(",".join(ids) + "\n", encoding="utf-8")
    print(f"저장: {args.out / 'selected.csv'}, {args.out / 'image_ids.txt'} (영상 {len(ids)}건)")


if __name__ == "__main__":
    main()

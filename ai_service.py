"""AI 분석 결과 저장과 '판독의 먼저, AI는 나중' 규칙.

업무 흐름(workflow_service, PR #12)의 검사 상태를 그대로 읽는다.
- 분석 실행: 점검 완료·배정·판독 중 검사에서 manager 또는 배정된 판독의 (결과는 바로 공개하지 않음)
- 판독 입력(MTA 항목, 수두증 확인 목록): 판독 잠금을 가진 판독의만, '판독 중' 상태에서만
- AI 결과 공개: 판독 제출·판독 완료 뒤에만 (manager 또는 배정된 판독의)
  → 판독의가 AI 숫자에 끌려가지 않게 하는 것이 이 서비스의 핵심 설계 (자동화 편향 방지)

순수 함수(I/O 없음)와 Firestore 함수를 나눠 테스트하기 쉽게 했다.
"""
from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy

from ai.mta import ITEM_GRADES, MTA_ITEMS, MTAError, mta_assessment

import workflow_service as _wf

RESULTS = "ai_results"      # 문서 ID = series_uid
READINGS = "ai_readings"    # 문서 ID = {study_uid}_{series_uid}

RUN_STATUSES = ("qc_complete", "assigned", "reading")

# 정상압 수두증(NPH) 확인 목록: iNPH Radscale 등 판독 척도의 항목을 판독의가 직접 확인
NPH_CHECKLIST = {
    "ventricle_enlarged": "뇌실이 커 보인다",
    "tight_convexity": "정수리 쪽 뇌 고랑이 좁다 (빽빽함)",
    "sylvian_dilated": "실비우스열이 넓다",
    "callosal_angle_acute": "뇌량각이 좁다 (후교련 높이 관상면에서 90° 미만)",
    "horn_without_atrophy": "측두각은 큰데 해마 위축은 심하지 않다",
}
NPH_PATTERN_MIN = 3   # 확인 목록 중 이 개수 이상이면 "수두증 패턴 확인 필요"

# ADNI AD·CN 각 30명(70~85세) 그룹 평균 ± SD (docs/ai-setup.md 9절). 개인 값이 아닌 집계값.
# 진단 기준값이 아니라 "어느 그룹 평균에 가까운지" 보여 주는 참고값이다.
ADNI_REFERENCE = {
    "mta_ratio": {"CN": (0.275, 0.167), "AD": (0.554, 0.341), "label": "측두각/해마 비율"},
    "hippocampus_pct": {"CN": (0.711, 0.075), "AD": (0.591, 0.063), "label": "해마 / 머리 안 전체 (%)"},
}

MEMO_MAX = 2000


class AIServiceError(ValueError):
    """화면에 그대로 보여 줄 수 있는 오류."""


# ---------- 업무 흐름 규칙 (순수 함수) ----------

def workflow_of(study: dict) -> dict:
    """검사 업무 상태 (기본값은 workflow_service와 같음). study가 None이어도 동작."""
    return _wf.workflow_of(study or {})


def _is_assignee(study, user) -> bool:
    return user.get("role") == "reviewer" and bool(user.get("uid")) \
        and workflow_of(study)["assignee_uid"] == user.get("uid")


def can_run(study: dict, user: dict) -> bool:
    """분석 실행 권한. 결과는 공개하지 않으므로 판독 전에 미리 돌려 둔다."""
    if workflow_of(study)["status"] not in RUN_STATUSES or not user.get("uid"):
        return False
    return user.get("role") == "manager" or _is_assignee(study, user)


def can_edit_reading(study: dict, user: dict) -> bool:
    w = workflow_of(study)
    return w["status"] == "reading" and _is_assignee(study, user) and w["lock_owner"] == user.get("uid")


def can_view_reading(study: dict, user: dict) -> bool:
    return user.get("role") == "manager" or _is_assignee(study, user)


def ai_visible(study: dict, user: dict) -> bool:
    """AI 정량 결과 공개 여부. 규칙은 업무 흐름 모듈 하나에서만 관리한다
    (판독 제출·완료 + 판독 요약 있음 + manager 또는 배정된 판독의)."""
    return _wf.ai_visible(study or {}, user)


# ---------- 영상 변경 감지 (순수 함수) ----------

def image_digest(sop_names) -> str:
    """시리즈를 이루는 영상 파일 이름(SOP UID) 목록의 지문. 영상이 추가·교체되면 바뀐다."""
    names = sorted(str(n) for n in sop_names)
    return hashlib.sha256("\n".join(names).encode()).hexdigest()[:16]


def is_stale(record: dict | None, current_digest: str | None) -> bool:
    """저장된 분석 결과·판독 입력이 지금 영상과 다른 영상으로 만든 것인지.

    지문이 없는 예전 기록은 판단할 수 없으므로 stale로 보지 않는다."""
    if not record or not current_digest or not record.get("image_digest"):
        return False
    return record["image_digest"] != current_digest


# ---------- 이전 MRI와 비교 (순수 함수) ----------

# 해마 위축 속도 문헌값 (Barnes 2009 메타분석): 정상 노인 약 1.4%/년, 알츠하이머 약 4.7%/년
ATROPHY_RATE_REF = {"정상 노인": 1.4, "알츠하이머": 4.7}


def can_view_prior(current: dict, prior: dict, user: dict) -> bool:
    """이전 검사를 비교용으로 열람해도 되는지 (#23 리뷰 조건).

    - 현재 검사의 manager 또는 배정된 판독의만
    - 같은 환자(익명 환자 코드가 비어 있지 않고 같음)의, 현재 검사보다 이른 다른 검사만
    - 열람만 허용한다. 이전 검사의 판독 입력·AI 결과·상태는 이 화면에서 바꾸지 않는다 (저장 함수는
      모두 그 검사 자체의 권한을 따로 확인한다).
    """
    if not user.get("uid") or not (user.get("role") == "manager" or _is_assignee(current, user)):
        return False
    pid, now, then = current.get("patient_id"), str(current.get("study_date") or ""), str(prior.get("study_date") or "")
    if not pid or prior.get("patient_id") != pid or not prior.get("_id") or prior.get("_id") == current.get("_id"):
        return False
    return len(now) == len(then) == 8 and now.isdigit() and then.isdigit() and then < now


def prior_series(study: dict, studies: dict, series_list: list, user: dict) -> list[dict]:
    """열람이 허용된 같은 환자의 이전 MRI 시리즈. 최근 검사부터."""
    out = []
    for s in series_list:
        other = studies.get(s.get("study_uid"))
        if not other or str(s.get("modality", "MR")).upper() != "MR" or not can_view_prior(study, other, user):
            continue
        out.append({**s, "study_date": str(other["study_date"])})
    return sorted(out, key=lambda s: s["study_date"], reverse=True)


def change_bins(comparison: dict, visible: bool) -> list[dict]:
    """화면에 보낼 구간 목록. 판독 제출 전(visible=False)에는 '어디가 달라졌는지'만 주고
    변화량 숫자는 빼서, 위치 안내는 하되 판단 값으로 판독의를 끌고 가지 않게 한다."""
    rows = []
    for side, label in (("right", "오른쪽"), ("left", "왼쪽")):
        for b in comparison[side]["bins"]:
            row = {"side": side, "side_label": label, "bin": b["bin"], "region": b["region"],
                   "position_pct": b["position_pct"], "flagged": b["flagged"],
                   "prior_y_mm": b["prior_y_mm"], "current_y_mm": b["current_y_mm"]}
            if visible:
                row.update(hippo_change_pct=b["hippo_change_pct"], horn_change_ml=b["horn_change_ml"],
                           reasons=b["reasons"])
            rows.append(row)
    return rows


# ---------- 판독 입력 (순수 함수) ----------

def parse_dicom_age(value) -> int | None:
    """DICOM PatientAge('075Y', '006M' 등) → 나이(년). 모르면 None."""
    m = re.fullmatch(r"(\d{3})([DWMY])", str(value or "").strip())
    if not m:
        return None
    n, unit = int(m.group(1)), m.group(2)
    years = n if unit == "Y" else n // 12 if unit == "M" else 0
    return years if 0 < years < 130 else None


def build_reading(left: dict, right: dict, age, checklist: dict, memo: str = "") -> dict:
    """판독의 입력을 검사하고 MTA 제안 점수를 붙인다. 잘못된 입력은 AIServiceError.

    항목 등급이 None(화면에서 '선택')이면 저장하지 않는다 → 보지 않고 저장하는 누락 방지."""
    missing = [f"{side} {MTA_ITEMS[k].split(' (')[0]}" for side, items in (("오른쪽", right), ("왼쪽", left))
               for k in MTA_ITEMS if (items or {}).get(k) is None]
    if missing:
        raise AIServiceError("MTA 항목을 모두 선택하세요: " + ", ".join(missing))
    try:
        age = None if age in (None, "", 0) else int(age)
        assessment = mta_assessment(left, right, age)
    except (MTAError, TypeError, ValueError) as e:
        raise AIServiceError(str(e)) from e
    unknown = set(checklist or {}) - set(NPH_CHECKLIST)
    if unknown:
        raise AIServiceError(f"알 수 없는 확인 항목: {', '.join(sorted(unknown))}")
    checks = {k: bool((checklist or {}).get(k, False)) for k in NPH_CHECKLIST}
    memo = str(memo or "").strip()
    if len(memo) > MEMO_MAX:
        raise AIServiceError(f"메모는 {MEMO_MAX}자 이하로 입력하세요.")
    n_nph = sum(checks[k] for k in NPH_CHECKLIST if k != "ventricle_enlarged")
    return {
        "mta_items": {"left": {k: int(left[k]) for k in MTA_ITEMS},
                      "right": {k: int(right[k]) for k in MTA_ITEMS}},
        "age": age,
        "mta": {"left": assessment["left"]["score"], "right": assessment["right"]["score"],
                "consistent": assessment["left"]["consistent"] and assessment["right"]["consistent"],
                # 좌우 각각 판정한 안내라 어느 쪽인지 붙인다 (양쪽 문구가 같으면 구별이 안 됐다)
                "notes": [f"환자 {label}: {assessment[side]['note']}"
                          for side, label in (("right", "오른쪽"), ("left", "왼쪽"))
                          if assessment[side]["note"]],
                "cutoff": assessment["cutoff"], "above_cutoff": assessment["above_cutoff"],
                "asymmetry": assessment["asymmetry"]},
        "nph_checklist": checks,
        "nph_pattern": checks["ventricle_enlarged"] and n_nph >= NPH_PATTERN_MIN,
        "memo": memo,
    }


# ---------- AI 결과 (순수 함수) ----------

def summarize_result(result: dict) -> dict:
    """analyze_dicom 결과에서 Firestore에 저장할 부분만 (파일 경로·측정선 좌표 제외)."""
    if result.get("status") != "success":
        return {"status": "error", "message": str(result.get("message", "알 수 없는 오류"))[:500]}
    mta = result.get("mta") or {}
    evans = result.get("evans") or {}
    out = {
        "status": "success",
        "model": result.get("model"),
        "synthseg_settings": result.get("synthseg_settings"),
        "input": result.get("input"),
        "volumes_ml": result.get("volumes_ml"),
        "volumes_pct": result.get("volumes_pct"),
        "mta": {"available": bool(mta.get("available")), "slice": mta.get("slice"),
                "index": mta.get("index"), "message": mta.get("message")},
        "evans": {k: evans.get(k) for k in ("available", "evans_index", "frontal_horn_mm", "inner_skull_mm",
                                            "cutoff", "above_cutoff", "interpretation", "slice", "message")},
        "inference_time_sec": result.get("inference_time_sec"),
    }
    if out["mta"]["slice"]:
        out["mta"]["slice"] = {k: v for k, v in out["mta"]["slice"].items() if k != "reference"}
    if out["evans"]["slice"]:
        out["evans"]["slice"] = {k: v for k, v in out["evans"]["slice"].items() if k != "reference"}
    try:
        json.dumps(out, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise AIServiceError(f"저장할 수 없는 분석 결과입니다: {e}") from e
    return out


def _closer_group(value: float, key: str) -> str:
    ref = ADNI_REFERENCE[key]
    z = {g: abs(value - ref[g][0]) / ref[g][1] for g in ("CN", "AD")}
    return "치매(AD) 평균 쪽" if z["AD"] < z["CN"] else "정상(CN) 평균 쪽"


def mean_mta_ratio(summary: dict) -> float | None:
    idx = (summary.get("mta") or {}).get("index") or {}
    vals = [s.get("ratio") for s in idx.values() if isinstance(s, dict) and s.get("ratio") is not None]
    return sum(vals) / len(vals) if vals else None


def compare(reading: dict, summary: dict) -> list[dict]:
    """판독의 입력과 AI 결과를 나란히 놓고, 방향이 다르면 재확인을 권한다 (판정이 아니라 알림)."""
    rows = []
    ratio = mean_mta_ratio(summary)
    pct = (summary.get("volumes_pct") or {}).get("hippocampus_total")
    if reading and ratio is not None:
        mta = reading["mta"]
        reader_abn = mta["above_cutoff"]
        side = _closer_group(ratio, "mta_ratio")
        agree = None if reader_abn is None else (reader_abn == (side.startswith("치매")))
        rows.append({"항목": "내측 측두엽 위축 (MTA)",
                     "판독의": f"좌 {mta['left']}점 · 우 {mta['right']}점"
                              + ("" if mta["cutoff"] is None else f" (기준 {mta['cutoff']}점, "
                                 + ("이상" if reader_abn else "정상") + ")"),
                     "AI": f"측두각/해마 비율 {ratio:.2f} → {side}",
                     "확인": "—" if agree is None else ("일치" if agree else "방향 다름 → 단면 재확인 권장")})
    if pct is not None:
        rows.append({"항목": "해마 크기 (머리 크기 보정)", "판독의": "—",
                     "AI": f"{pct:.2f}% → {_closer_group(pct, 'hippocampus_pct')}", "확인": "참고"})
    ev = summary.get("evans") or {}
    if ev.get("available"):
        reader_v = None if not reading else reading["nph_checklist"]["ventricle_enlarged"]
        agree = None if reader_v is None else reader_v == bool(ev.get("above_cutoff"))
        rows.append({"항목": "뇌실 확대 (Evans index)",
                     "판독의": "—" if reader_v is None else ("커 보임" if reader_v else "정상"),
                     "AI": f"{ev['evans_index']:.3f} (기준 {ev.get('cutoff', 0.3)})",
                     "확인": "—" if agree is None else ("일치" if agree else "방향 다름 → 확인")})
    return rows


def nph_hint(reading: dict | None, summary: dict) -> str | None:
    """뇌실 확대가 있을 때 원인 감별 안내 (진단이 아니라 확인할 것 안내)."""
    ev = summary.get("evans") or {}
    if not ev.get("above_cutoff"):
        return None
    pct = (summary.get("volumes_pct") or {}).get("hippocampus_total")
    cn_mean, cn_sd = ADNI_REFERENCE["hippocampus_pct"]["CN"]
    lines = [ev.get("interpretation") or ""]
    if pct is not None and pct >= cn_mean - cn_sd:
        lines.append(f"해마 크기({pct:.2f}%)는 정상 노인 범위입니다. 뇌실 확대가 위축만으로는 설명되지 않을 수 있어 "
                     "정상압 수두증 소견(정수리 고랑, 실비우스열, 뇌량각)을 확인하세요.")
    elif pct is not None:
        lines.append(f"해마도 작아(머리 대비 {pct:.2f}%) 위축에 따른 뇌실 확대와 잘 맞습니다.")
    if reading and reading.get("nph_pattern"):
        lines.append("판독의 확인 목록에서 수두증 패턴(3개 이상)이 표시되었습니다. 임상 증상과 함께 확인하세요.")
    return " ".join(l for l in lines if l)


# ---------- Firestore ----------

def _db(db):
    if db is not None:
        return db
    from firebase_service import get_db
    return get_db()


def _check_name(uid: str) -> str:
    from pydicom.uid import UID
    if not uid or not UID(str(uid)).is_valid:
        raise AIServiceError("올바르지 않은 UID입니다.")
    return str(uid)


def load_result(series_uid: str, db=None) -> dict | None:
    snap = _db(db).collection(RESULTS).document(_check_name(series_uid)).get()
    return snap.to_dict() if snap.exists else None


def load_results(db=None) -> dict[str, dict]:
    """저장된 AI 결과 전체 (문서 ID = series_uid). 교육용 작은 작업 공간이라 한 번에 읽는다."""
    return {d.id: (d.to_dict() or {}) for d in _db(db).collection(RESULTS).stream()}


AI_STATE_ORDER = {"완료": 0, "실패": 1, "미실행": 2}


def ai_overview(studies: list[dict], series_list: list[dict], results: dict[str, dict], user: dict) -> list[dict]:
    """대시보드용 MR 시리즈별 AI 진행 상태 (완료·실패·미실행).

    판독 전 비공개 규칙 때문에 정량 값은 넣지 않는다. 판독의는 배정된 검사만, 등록 담당은 빈 목록.
    순서: 지금 실행할 수 있는 미실행·실패 → 완료 (최근 분석 순) → 실행할 수 없는 나머지.
    """
    if user.get("role") not in ("reviewer", "manager"):
        return []
    by_study = {s.get("study_uid"): s for s in studies}
    rows = []
    for s in series_list:
        study = by_study.get(s.get("study_uid"))
        if study is None or str(s.get("modality", "MR")).upper() != "MR":
            continue
        if user["role"] == "reviewer" and not _is_assignee(study, user):
            continue
        r = results.get(s.get("series_uid"))
        state = "미실행" if r is None else ("완료" if r.get("status") == "success" else "실패")
        at = (r or {}).get("created_at")
        rows.append({
            "series_uid": s.get("series_uid"), "study_uid": s.get("study_uid"),
            "patient_id": s.get("patient_id", ""), "study_date": study.get("study_date", ""),
            "workflow_status": workflow_of(study)["status"], "ai_state": state,
            "runnable": state != "완료" and can_run(study, user),
            "analyzed_at": at.timestamp() if hasattr(at, "timestamp") else None,
        })
    def order(x):
        group = 0 if x["runnable"] else (1 if x["ai_state"] == "완료" else 2)
        return group, -(x["analyzed_at"] or 0), AI_STATE_ORDER[x["ai_state"]]
    rows.sort(key=order)
    return rows


def check_save_allowed(study: dict, series: dict, current_study: dict | None, user: dict) -> None:
    """분석 결과를 저장해도 되는지 (순수 함수).

    - 시리즈가 그 검사의 것인지 확인한다.
    - 분석은 1분 넘게 걸리므로, 시작할 때가 아니라 저장 직전에 DB에서 다시 읽은 검사 상태(current_study)로
      권한을 확인한다. 분석 중에 담당자가 바뀌거나, 영상이 추가돼 '접수'로 돌아가거나, 판독이 제출되면 저장하지 않는다.
    """
    study_uid = str(study.get("study_uid") or study.get("_id") or "")
    if not study_uid or str(series.get("study_uid") or "") != study_uid:
        raise AIServiceError("시리즈가 이 검사에 속하지 않습니다.")
    if current_study is None:
        raise AIServiceError("등록된 검사가 없습니다.")
    if not can_run(current_study, user):
        raise PermissionError("분석하는 동안 검사 상태나 담당자가 바뀌어 결과를 저장하지 않았습니다. 다시 확인하세요.")


def check_series_link(study_uid: str, series_uid: str, series_doc: dict | None) -> None:
    """DB에 등록된 시리즈가 실제로 그 검사에 속하는지 (화면에서 넘어온 값만 믿지 않음)."""
    if series_doc is None:
        raise AIServiceError("등록된 시리즈가 없습니다.")
    if str(series_doc.get("study_uid") or "") != str(study_uid):
        raise AIServiceError("시리즈가 이 검사에 속하지 않습니다.")


def save_result(study: dict, series: dict, user: dict, summary: dict, nifti_path: str,
                image_digest: str | None = None, db=None) -> None:
    """검사 상태·담당자와 시리즈 관계를 같은 트랜잭션에서 다시 확인하고 결과를 저장한다.
    확인과 저장 사이에 상태가 바뀌면 Firestore가 트랜잭션을 다시 실행하므로 오래된 확인으로 저장되지 않는다."""
    from firebase_admin import firestore
    db = _db(db)
    study_uid, series_uid = _check_name(series.get("study_uid")), _check_name(series.get("series_uid"))
    study_ref = db.collection("studies").document(study_uid)
    series_ref = db.collection("series").document(series_uid)
    ref = db.collection(RESULTS).document(series_uid)
    doc = {**deepcopy(summary), "study_uid": study_uid, "series_uid": series_uid,
           "nifti_path": str(nifti_path), "image_digest": image_digest, "file_count": series.get("file_count"),
           "run_by_uid": user["uid"], "run_by_role": user["role"],
           "created_at": firestore.SERVER_TIMESTAMP}

    @firestore.transactional
    def commit(tx):
        snap = study_ref.get(transaction=tx)
        series_snap = series_ref.get(transaction=tx)
        check_save_allowed(study, series, (snap.to_dict() or {}) if snap.exists else None, user)
        check_series_link(study_uid, series_uid, (series_snap.to_dict() or {}) if series_snap.exists else None)
        tx.set(ref, doc)

    commit(db.transaction())


def reading_id(study_uid: str, series_uid: str) -> str:
    return f"{_check_name(study_uid)}_{_check_name(series_uid)}"


def load_reading(study_uid: str, series_uid: str, db=None) -> dict | None:
    snap = _db(db).collection(READINGS).document(reading_id(study_uid, series_uid)).get()
    return snap.to_dict() if snap.exists else None


def save_reading(study_uid: str, series_uid: str, user: dict, reading: dict, db=None) -> None:
    """검사 상태·잠금과 시리즈 관계를 같은 트랜잭션에서 다시 확인하고 저장 (제출 뒤에는 바꿀 수 없음)."""
    from firebase_admin import firestore
    db = _db(db)
    study_ref = db.collection("studies").document(_check_name(study_uid))
    series_ref = db.collection("series").document(_check_name(series_uid))
    ref = db.collection(READINGS).document(reading_id(study_uid, series_uid))

    @firestore.transactional
    def commit(tx):
        snap = study_ref.get(transaction=tx)
        series_snap = series_ref.get(transaction=tx)
        if not snap.exists:
            raise AIServiceError("등록된 검사가 없습니다.")
        check_series_link(study_uid, series_uid, (series_snap.to_dict() or {}) if series_snap.exists else None)
        if not can_edit_reading(snap.to_dict() or {}, user):
            raise PermissionError("판독 잠금을 가진 판독의만 '판독 중' 상태에서 입력할 수 있습니다.")
        tx.set(ref, {**reading, "study_uid": study_uid, "series_uid": series_uid,
                     "reviewer_uid": user["uid"], "reviewer_email": user.get("email"),
                     "updated_at": firestore.SERVER_TIMESTAMP})

    commit(db.transaction())


NO_READING_NOTICE = ("AI 분석 화면에 저장된 MTA 판독 입력이 없습니다. 입력 없이도 제출할 수 있지만, "
                     "제출 뒤 '판독의 입력 vs AI' 비교표는 나오지 않습니다.")


def has_reading(study_uid: str, db=None) -> bool:
    """이 검사에 저장된 판독 입력(MTA)이 하나라도 있는지. 제출 화면의 안내에만 쓴다 (제출을 막지 않음)."""
    from google.cloud.firestore_v1.base_query import FieldFilter
    query = _db(db).collection(READINGS).where(filter=FieldFilter("study_uid", "==", _check_name(study_uid)))
    return any(True for _ in query.limit(1).stream())


def item_options() -> dict:
    """화면 선택지: {항목키: 설명}, {등급: 이름}"""
    return dict(MTA_ITEMS), dict(ITEM_GRADES)

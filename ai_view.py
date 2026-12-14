"""AI 분석 화면: 분석 실행 → 판독의 MTA·수두증 확인 입력 → 판독 제출 뒤 AI 결과와 비교."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st

import ai_service as svc
from firebase_service import require_role
from nav import AI_SERIES_KEY
from pacs_viewer import catalog_or_error, ordered_headers, series_directory, series_label

ROOT = Path(__file__).resolve().parent
STATUS_LABELS = {"received": "접수", "qc_complete": "점검 완료", "assigned": "배정", "reading": "판독 중",
                 "submitted": "판독 제출", "completed": "판독 완료"}


def coronal_image(nifti_path: str, world_ap_mm: float) -> np.ndarray:
    """NIfTI에서 앞뒤 좌표 world_ap_mm를 지나는 관상면 (위가 머리 위, 영상 왼쪽이 환자 오른쪽).

    화면이 다시 그려질 때마다 NIfTI 전체(수십 MB)를 다시 읽지 않도록 결과 단면을 캐시한다.
    같은 경로에 다시 분석한 결과가 덮어써지면 수정 시각이 바뀌어 새로 읽는다.
    """
    p = Path(nifti_path)
    return _coronal_cached(str(p), p.stat().st_mtime_ns, round(float(world_ap_mm), 2))


@st.cache_data(max_entries=32, show_spinner=False)
def _coronal_cached(nifti_path: str, mtime_ns: int, world_ap_mm: float) -> np.ndarray:
    # mtime_ns는 캐시 키로만 쓴다. 이름이 '_'로 시작하면 st.cache_data가 키에서 빼므로 주의.
    import nibabel as nib
    img = nib.as_closest_canonical(nib.load(nifti_path))
    inv = np.linalg.inv(img.affine)
    shape = np.array(img.shape[:3])
    center = img.affine @ np.array([*(shape / 2), 1.0])
    j = int(round((inv @ np.array([center[0], world_ap_mm, center[2], 1.0]))[1]))
    j = min(max(j, 0), int(shape[1]) - 1)
    sl = np.asarray(img.dataobj[:, j, :], dtype=np.float32).T[::-1, ::-1]   # 필요한 단면만 읽음
    lo, hi = np.percentile(sl, (1, 99.5))
    return (np.clip((sl - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def _series_age(series: dict):
    try:
        entries, _ = ordered_headers(series)
        return svc.parse_dicom_age(entries[0][1].get("PatientAge"))
    except Exception:  # noqa: BLE001 — 나이를 못 읽으면 직접 입력
        return None


def _current_digest(series):
    """지금 서버에 저장된 시리즈 영상의 지문 (못 읽으면 None)."""
    try:
        return svc.image_digest(p.stem for p in series_directory(series).glob("*.dcm") if p.is_file())
    except (ValueError, FileNotFoundError, OSError):
        return None


ANALYSIS_LOCK = ROOT / "data" / "ai" / ".analysis.lock"


def _run_analysis(study, series, user, digest):
    from ai.inference import analyze_dicom
    from ai.run_lock import AnalysisBusy, exclusive
    out_dir = ROOT / "data" / "ai" / series["series_uid"]
    try:
        # 서버 메모리(4 GB)에서 SynthSeg가 동시에 두 개 돌지 않게 한 번에 하나만 실행
        # 결과 저장까지 잠금 안에서 끝내야, 다음 분석이 같은 시리즈 파일을 덮어쓰는 중에 저장되지 않는다
        with exclusive(ANALYSIS_LOCK), st.spinner("AI 분석 중입니다 (서버에서 2분 정도 걸립니다)..."):
            result = analyze_dicom(series_directory(series), out_dir)
            summary = svc.summarize_result(result)
            svc.save_result(study, series, user, summary, result.get("nifti_path", ""), image_digest=digest)
    except AnalysisBusy as e:
        raise svc.AIServiceError(str(e)) from None
    return summary


def _reading_form(study_uid, series, result, user, age_default, saved, digest):
    st.markdown("**1) 관상면에서 해마 확인** — AI가 해마 몸통을 지나는 단면을 골랐습니다. 숫자는 아직 보여 주지 않습니다.")
    mta = (result or {}).get("mta") or {}
    if mta.get("available") and result.get("nifti_path") and Path(result["nifti_path"]).is_file():
        st.image(coronal_image(result["nifti_path"], mta["slice"]["world_ap_mm"]),
                 caption="MTA 평가 관상면 (영상 왼쪽 = 환자 오른쪽)", width=420)
        if mta["slice"].get("oblique"):
            st.warning(f"비스듬한 영상입니다 (기울기 {mta['slice']['tilt_deg']}°). MTA 판정이 달라질 수 있습니다.")
    else:
        st.info("관상면 영상을 표시할 수 없습니다. MRI 뷰어에서 해마를 확인하세요.")

    items, grades = svc.item_options()
    if svc.is_stale(saved, digest):
        st.info("영상이 추가되거나 바뀌어 이전 판독 입력은 불러오지 않았습니다. 새 영상으로 다시 평가하세요.")
        saved = None
    prev = (saved or {}).get("mta_items") or {}
    options = [None, *grades]
    # 입력란 이름에 영상 지문을 넣어, 영상이 바뀌면 예전 선택값이 남지 않게 한다
    with st.form(f"reading_{series['series_uid']}_{digest}"):
        st.markdown("**2) MTA 항목 평가** (좌우 각각)")
        cols = st.columns(2)
        values = {}
        for col, side, name in ((cols[0], "right", "환자 오른쪽"), (cols[1], "left", "환자 왼쪽")):
            col.markdown(f"*{name}*")
            values[side] = {k: col.selectbox(label, options,
                                             format_func=lambda g: "선택" if g is None else grades[g],
                                             index=options.index((prev.get(side) or {}).get(k)),
                                             key=f"{series['series_uid']}_{digest}_{side}_{k}")
                            for k, label in items.items()}
        age = st.number_input("나이 (기준 점수 계산용)", 0, 120, int(age_default or 0),
                              help="DICOM의 PatientAge에서 읽었습니다. 0이면 기준 비교를 하지 않습니다.")
        st.markdown("**3) 뇌실·정상압 수두증 확인 목록** (해당하는 것만 체크)")
        prev_c = (saved or {}).get("nph_checklist") or {}
        checks = {k: st.checkbox(label, value=bool(prev_c.get(k)), key=f"{series['series_uid']}_{digest}_nph_{k}")
                  for k, label in svc.NPH_CHECKLIST.items()}
        memo = st.text_area("판독 메모 (선택)", value=(saved or {}).get("memo", ""), max_chars=svc.MEMO_MAX)
        ok = st.form_submit_button("판독 입력 저장", type="primary")
    if ok:
        try:
            reading = svc.build_reading(values["left"], values["right"], age, checks, memo)
            reading["image_digest"] = digest
            svc.save_reading(study_uid, series["series_uid"], user, reading)
        except (svc.AIServiceError, PermissionError) as e:
            st.error(str(e))
        except Exception as e:  # noqa: BLE001
            st.error(f"판독 입력 저장 실패: {type(e).__name__}")
        else:
            st.success("저장했습니다. '검사 업무 관리'에서 판독을 제출하면 AI 결과가 공개됩니다.")
            _show_reading(reading)
            return reading
    if saved:
        _show_reading(saved)
    return saved


def _show_reading(reading):
    m = reading["mta"]
    st.write(f"MTA 제안 점수: 환자 오른쪽 **{m['right']}점**, 왼쪽 **{m['left']}점**"
             + ("" if m["cutoff"] is None else f" · 나이 기준 {m['cutoff']}점 → **{'이상' if m['above_cutoff'] else '정상 범위'}**"))
    for n in dict.fromkeys(m.get("notes") or []):  # 이전 저장본은 좌우 문구가 같아 중복될 수 있다
        st.warning(n)
    checked = [svc.NPH_CHECKLIST[k] for k, v in reading["nph_checklist"].items() if v]
    st.write("확인 목록: " + (", ".join(checked) if checked else "해당 없음"))
    if reading.get("memo"):
        st.caption(reading["memo"])


def _show_ai(result, reading):
    if result.get("status") != "success":
        st.error(f"AI 분석 실패: {result.get('message')}")
        return
    st.markdown("#### 판독의 입력 vs AI")
    rows = svc.compare(reading, result)
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    hint = svc.nph_hint(reading, result)
    if hint:
        st.warning(hint)
    v, p = result.get("volumes_ml") or {}, result.get("volumes_pct") or {}
    c = st.columns(3)
    c[0].metric("해마 (좌+우)", f"{v.get('hippocampus_left', 0) + v.get('hippocampus_right', 0):.2f} mL",
                f"머리 대비 {p.get('hippocampus_total', 0):.2f}%", delta_color="off", delta_arrow="off")
    ratio = svc.mean_mta_ratio(result)
    c[1].metric("측두각/해마 비율", "—" if ratio is None else f"{ratio:.2f}",
                "ADNI 정상 0.28 · 치매 0.55", delta_color="off", delta_arrow="off")
    ev = result.get("evans") or {}
    c[2].metric("Evans index", "—" if not ev.get("available") else f"{ev['evans_index']:.3f}",
                "기준 0.3", delta_color="off", delta_arrow="off")
    if ev.get("interpretation"):
        st.caption(ev["interpretation"])
    st.caption("참고값은 ADNI 70~85세 AD·CN 각 30명의 그룹 평균입니다. 진단 기준이 아니며 최종 판단은 판독의가 합니다. "
               f"분석: {result.get('model')} · {result.get('inference_time_sec')}초")


def _seg_path(series_uid: str) -> Path:
    return ROOT / "data" / "ai" / series_uid / f"{series_uid}_synthseg.nii.gz"


@st.cache_data(max_entries=16, show_spinner=False)
def _compare_cached(prior_seg: str, current_seg: str, mtimes: tuple, prior_date: str, current_date: str):
    # mtimes는 캐시 키로만 쓴다 (다시 분석해 분할 파일이 바뀌면 새로 계산). 이름이 '_'로 시작하면 키에서 빠짐.
    from ai.longitudinal import compare_scans
    return compare_scans(prior_seg, current_seg, prior_date, current_date)


def _change_bar(bins, visible, key):
    """하단 변화 바: 빨간 칸 = 이전 검사보다 달라진 구간. 칸을 누르면 그 위치로 이동."""
    import plotly.graph_objects as go
    n = max(b["bin"] for b in bins) + 1
    fig = go.Figure()
    for flagged, color in ((False, "#3a4250"), (True, "#e5484d")):
        pts = [b for b in bins if b["flagged"] == flagged]
        if not pts:
            continue
        hover = [f"{b['side_label']} 해마 {b['region']} (앞에서 {b['position_pct']}%)"
                 + ("" if not visible or b.get("hippo_change_pct") is None
                    else f"<br>해마 {b['hippo_change_pct']:+.0f}% · 측두각 {b['horn_change_ml']:+.2f} mL")
                 for b in pts]
        fig.add_trace(go.Scatter(
            x=[b["bin"] for b in pts], y=[b["side_label"] for b in pts], mode="markers",
            marker={"symbol": "square", "size": 24, "color": color}, hovertext=hover, hoverinfo="text",
            selected={"marker": {"opacity": 1}}, unselected={"marker": {"opacity": 0.75}},
            customdata=[[b["side"], b["bin"]] for b in pts], showlegend=False))
    fig.update_layout(height=150, margin={"l": 10, "r": 10, "t": 10, "b": 30}, clickmode="event+select",
                      xaxis={"tickvals": [0, n // 2, n - 1], "ticktext": ["머리 (앞)", "몸통", "꼬리 (뒤)"],
                             "range": [-0.6, n - 0.4], "fixedrange": True, "showgrid": False},
                      yaxis={"categoryorder": "array", "categoryarray": ["왼쪽", "오른쪽"], "fixedrange": True},
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    event = st.plotly_chart(fig, on_select="rerun", selection_mode="points", key=key, config={"displayModeBar": False})
    try:
        pts = event.selection.points
        return tuple(pts[0]["customdata"]) if pts else None
    except (AttributeError, KeyError, IndexError, TypeError):
        return None


def _show_longitudinal(study, series, studies, series_list, result, digest, visible, user):
    """이전 MRI와 비교: 달라진 해마 구간을 바로 찾아가게 한다 (판독 전에는 위치만, 수치는 제출 뒤)."""
    uid = series["series_uid"]
    if not result or result.get("status") != "success" or svc.is_stale(result, digest):
        st.info("현재 검사의 AI 분석이 끝나면 이전 MRI와 비교할 수 있습니다.")
        return
    priors = svc.prior_series(study, studies, series_list, user)
    if not priors:
        st.info("이 환자의 이전 MRI가 없습니다.")
        return
    from pacs_viewer import format_date
    prior = priors[0] if len(priors) == 1 else st.selectbox(
        "비교할 이전 검사", priors, key=f"prior_{uid}",
        format_func=lambda s: f"{format_date(s['study_date'])} · {series_label(s)}")
    if not svc.can_view_prior(study, studies.get(prior["study_uid"]) or {}, user):   # 선택값도 다시 확인
        st.error("이 이전 검사를 열람할 권한이 없습니다.")
        return
    st.caption("이전 검사는 비교용 읽기 전용입니다. 이전 검사의 판독·AI 결과는 여기서 바꿀 수 없습니다.")
    try:
        prior_result = svc.load_result(prior["series_uid"])
    except Exception as e:  # noqa: BLE001
        st.error(f"이전 검사 결과 조회 실패: {type(e).__name__}")
        return
    if not prior_result or prior_result.get("status") != "success":
        st.info(f"이전 검사({format_date(prior['study_date'])})의 AI 분석 결과가 없습니다. 이전 검사를 먼저 분석하세요.")
        return
    segs = (_seg_path(prior["series_uid"]), _seg_path(uid))
    if not all(p.exists() for p in segs):
        st.warning("분할 파일을 찾지 못해 비교할 수 없습니다. 다시 분석하세요.")
        return
    try:
        comp = _compare_cached(str(segs[0]), str(segs[1]), tuple(p.stat().st_mtime for p in segs),
                               prior["study_date"], str(study.get("study_date") or ""))
    except Exception as e:  # noqa: BLE001
        st.error(f"이전 검사 비교 실패: {type(e).__name__}: {e}")
        return

    bins = svc.change_bins(comp, visible)
    red = [b for b in bins if b["flagged"]]
    st.caption(f"이전 검사 {format_date(prior['study_date'])}와 비교 · 해마를 앞(머리)→뒤(꼬리) {comp['n_bins']}구간으로 나눔 · "
               f"**빨간 칸 {len(red)}개** = 이전보다 해마가 줄었거나 측두각이 넓어진 곳"
               + ("" if visible else " (변화량 숫자는 판독 제출 뒤 공개)"))
    clicked = _change_bar(bins, visible, key=f"long_chart_{uid}")
    state_key, click_key = f"long_sel_{uid}", f"long_click_{uid}"
    # 막대에서 고른 칸은 다시 그려도 '선택됨'으로 남는다 → 새로 누른 칸일 때만 이동 (버튼 이동을 덮어쓰지 않게)
    if clicked and clicked != st.session_state.get(click_key):
        st.session_state[state_key] = clicked
    st.session_state[click_key] = clicked
    order = [(b["side"], b["bin"]) for b in red]
    current = st.session_state.get(state_key) or (order[0] if order else None)
    if order:
        c1, c2, _ = st.columns([1, 1, 3])
        i = order.index(current) if current in order else -1
        if c1.button("◀ 이전 빨간 칸", key=f"long_prev_{uid}"):
            current = order[(i - 1) % len(order)]
        if c2.button("다음 빨간 칸 ▶", key=f"long_next_{uid}"):
            current = order[(i + 1) % len(order)]
        st.session_state[state_key] = current
    if current is None:
        st.success("이전 검사보다 뚜렷하게 달라진 구간이 없습니다.")
        current = ("left", comp["n_bins"] // 2)
    b = next(x for x in bins if (x["side"], x["bin"]) == tuple(current))
    left, right = st.columns(2)
    try:
        left.image(coronal_image(prior_result["nifti_path"], b["prior_y_mm"]), width="stretch",
                   caption=f"이전 {format_date(prior['study_date'])}")
        right.image(coronal_image(result["nifti_path"], b["current_y_mm"]), width="stretch",
                    caption=f"현재 {format_date(study.get('study_date'))}")
    except (FileNotFoundError, OSError, ValueError, KeyError) as e:
        st.warning(f"영상을 불러오지 못했습니다: {type(e).__name__}")
    st.caption(f"{b['side_label']} 해마 {b['region']} (앞에서 {b['position_pct']}%) · 같은 해마 위치의 관상면 "
               "(영상 왼쪽 = 환자 오른쪽)" + (" · " + ", ".join(b["reasons"]) if visible and b.get("reasons") else ""))
    if visible:
        cols = st.columns(2)
        for col, side, label in ((cols[0], "right", "오른쪽"), (cols[1], "left", "왼쪽")):
            s = comp[side]
            rate = s.get("annual_rate_pct")
            col.metric(f"{label} 해마 변화", "—" if s["hippo_change_pct"] is None else f"{s['hippo_change_pct']:+.1f}%",
                       "" if rate is None else f"1년당 {rate:+.1f}%", delta_color="off", delta_arrow="off")
        ref = svc.ATROPHY_RATE_REF
        st.caption(f"해마 위축 속도 문헌값: 정상 노인 약 {ref['정상 노인']}%/년, 알츠하이머 약 {ref['알츠하이머']}%/년 "
                   "(Barnes 2009 메타분석). 장비·촬영 조건이 다르면 차이가 커질 수 있습니다.")


def show_ai_analysis(user):
    require_role(user, "reviewer", "manager")
    st.caption("NEUROSCOPE / AI ANALYSIS")
    st.title("AI 분석")
    st.caption("판독의가 먼저 판독하고, AI 결과는 판독 제출 뒤에 교차 확인용으로 공개합니다. 교육용이며 진단에 쓰지 않습니다.")
    catalog = catalog_or_error()
    if catalog is None:
        return
    _, studies, series_list = catalog
    studies = {s["_id"]: s for s in studies}
    mr = [s for s in series_list if s.get("study_uid") in studies and str(s.get("modality", "MR")).upper() == "MR"]
    if user["role"] == "reviewer":
        mr = [s for s in mr if svc.workflow_of(studies[s["study_uid"]])["assignee_uid"] == user["uid"]]
    if not mr:
        st.info("볼 수 있는 MRI 시리즈가 없습니다. 판독의는 배정된 검사만 보입니다.")
        return
    choices = {s["series_uid"]: s for s in mr}
    if st.session_state.get(AI_SERIES_KEY) not in choices:  # 대시보드에서 넘어온 값이 권한 밖이면 버린다
        st.session_state.pop(AI_SERIES_KEY, None)
    uid = st.selectbox("MRI 시리즈", list(choices), key=AI_SERIES_KEY,
                       format_func=lambda u: f"{series_label(choices[u])} · "
                       f"{STATUS_LABELS.get(svc.workflow_of(studies[choices[u]['study_uid']])['status'])}")
    series = choices[uid]
    study_uid = series["study_uid"]
    study = studies[study_uid]
    status = svc.workflow_of(study)["status"]
    st.write("검사 상태:", STATUS_LABELS.get(status, status))

    digest = _current_digest(series)
    try:
        result = svc.load_result(uid)
        reading = svc.load_reading(study_uid, uid) if svc.can_view_reading(study, user) else None
    except Exception as e:  # noqa: BLE001
        st.error(f"AI 결과 조회 실패: {type(e).__name__}")
        return

    st.subheader("① AI 분석 실행")
    if result is None:
        if svc.can_run(study, user):
            if st.button("AI 분석 실행", type="primary", key=f"run_{uid}"):
                try:
                    result = _run_analysis(study, series, user, digest)
                except (svc.AIServiceError, PermissionError, ValueError, FileNotFoundError) as e:
                    st.error(str(e))
                except Exception as e:  # noqa: BLE001
                    st.error(f"AI 분석 실패: {type(e).__name__}")
                else:
                    st.rerun()
        else:
            st.info("점검 완료·배정·판독 중 상태에서 관리자 또는 배정된 판독의가 실행할 수 있습니다.")
    elif svc.is_stale(result, digest):
        st.warning("분석 뒤에 영상이 추가되거나 바뀌었습니다. 지금 결과는 이전 영상 기준이라 다시 분석해야 합니다.")
        if svc.can_run(study, user) and st.button("다시 분석", type="primary", key=f"rerun_{uid}"):
            try:
                _run_analysis(study, series, user, digest)
            except (svc.AIServiceError, PermissionError, ValueError, FileNotFoundError) as e:
                st.error(str(e))
            except Exception as e:  # noqa: BLE001
                st.error(f"AI 분석 실패: {type(e).__name__}")
            else:
                st.rerun()
    elif result.get("status") == "success":
        st.success("AI 분석이 끝났습니다." + ("" if svc.ai_visible(study, user) else " 결과는 판독 제출 뒤 공개됩니다."))
    else:
        st.error(f"AI 분석 실패: {result.get('message')}")

    st.subheader("② 이전 MRI와 비교")
    _show_longitudinal(study, series, studies, series_list, result, digest, svc.ai_visible(study, user), user)

    st.subheader("③ 판독의 입력")
    if svc.can_edit_reading(study, user):
        reading = _reading_form(study_uid, series, result, user, _series_age(series), reading, digest)
    elif reading:
        _show_reading(reading)
    elif status in ("assigned",) and user["role"] == "reviewer":
        st.info("'검사 업무 관리'에서 판독을 시작하면 입력할 수 있습니다.")
    else:
        st.info("저장된 판독 입력이 없습니다.")

    st.subheader("④ AI 결과 (교차 확인)")
    if not svc.ai_visible(study, user):
        st.info("AI 결과는 판독 제출 뒤에 공개됩니다. 먼저 영상을 보고 판단한 뒤 AI와 비교하세요.")
    elif result is None:
        st.info("AI 분석 결과가 없습니다.")
    elif svc.is_stale(result, digest):
        st.warning("AI 결과가 이전 영상 기준이라 비교하지 않습니다. 다시 분석한 뒤 확인하세요.")
    else:
        _show_ai(result, reading)

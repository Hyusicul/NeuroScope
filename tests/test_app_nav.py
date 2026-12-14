"""사이드바 로고 버튼으로 대시보드에 돌아가는지 app.py를 실제로 실행해 확인한다.

로그인과 각 화면은 가짜 함수로 바꿔 Firebase 없이 메뉴 전환만 본다.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

import pacs_viewer as _pv  # noqa: E402  (픽스처가 가짜로 바꾸기 전에 실제 함수를 잡아 둔다)

REAL_DASHBOARD = _pv.show_dashboard


@pytest.fixture
def app(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    import ai_view
    import dicom_service
    import firebase_service
    import pacs_viewer
    import workflow_view

    state = {"role": "manager"}
    monkeypatch.setattr(firebase_service, "require_login",
                        lambda: {"uid": "u1", "email": "m@example.com", "role": state["role"]})
    monkeypatch.setattr(firebase_service, "show_account", lambda user: None)
    for module, name, label in [
        (pacs_viewer, "show_dashboard", "PAGE:대시보드"),
        (pacs_viewer, "show_patients", "PAGE:환자 관리"),
        (pacs_viewer, "show_viewer", "PAGE:MRI 뷰어"),
        (dicom_service, "show_upload", "PAGE:영상 등록"),
        (ai_view, "show_ai_analysis", "PAGE:AI 분석"),
        (workflow_view, "show_workflow", "PAGE:검사 업무 관리"),
    ]:
        monkeypatch.setattr(module, name, lambda *a, _l=label, **k: st.write(_l))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.state = state
    return at


def _page(at):
    return [m.value for m in at.markdown if str(m.value).startswith("PAGE:")]


def test_logo_returns_to_dashboard(app):
    at = app.run()
    assert _page(at) == ["PAGE:대시보드"]
    at.sidebar.radio[0].set_value("AI 분석").run()
    assert _page(at) == ["PAGE:AI 분석"]
    at.button(key="brand_home").click().run()
    assert at.sidebar.radio[0].value == "대시보드"
    assert _page(at) == ["PAGE:대시보드"]


def test_menu_resets_when_role_has_no_such_menu(app):
    at = app.run()
    at.sidebar.radio[0].set_value("AI 분석").run()
    app.state["role"] = "registrar"          # 등록 담당에는 AI 분석 메뉴가 없다
    at.run()
    assert not at.exception
    assert at.sidebar.radio[0].value == "대시보드"
    assert _page(at) == ["PAGE:대시보드"]


def test_dashboard_shortcut_opens_ai_with_series(monkeypatch, app):
    """대시보드 '실행하러 가기' → AI 분석 메뉴, 그 시리즈가 선택된 상태."""
    import streamlit as st
    import ai_service
    import ai_view
    import pacs_viewer

    studies = [{"study_uid": "s1", "study_date": "20261210",
                "workflow": {"status": "assigned", "assignee_uid": "r1"}}]
    series = [{"series_uid": "x1", "study_uid": "s1", "patient_id": "MRI-abc", "modality": "MR"}]
    monkeypatch.setattr(pacs_viewer, "catalog_or_error", lambda user=None: ([], studies, series))
    monkeypatch.setattr(ai_service, "load_results", lambda db=None: {})
    monkeypatch.setattr(pacs_viewer, "show_dashboard", REAL_DASHBOARD)   # 픽스처의 가짜 대신 실제 화면
    monkeypatch.setattr(ai_view, "show_ai_analysis",
                        lambda user: st.write(f"PAGE:AI 분석 series={st.session_state.get('ai_series')}"))
    at = app.run()
    assert not at.exception
    assert not any("연동 예정" in str(m.value) for m in at.markdown)
    at.button(key="ai_go_x1").click().run()
    assert at.sidebar.radio[0].value == "AI 분석"
    assert _page(at) == ["PAGE:AI 분석 series=x1"]

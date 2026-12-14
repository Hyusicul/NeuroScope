"""AI 분석이 실패한 시리즈는 '다시 분석'으로 다시 실행할 수 있어야 한다.

12/14 서버에서 메모리 부족으로 실패한 결과가 남자, 대시보드는 '실행하러 가기'를 보여 주는데
AI 화면에는 실행 버튼이 없어 다시 돌릴 방법이 없었다.
"""
import pytest
from streamlit.testing.v1 import AppTest

import ai_service as svc
import ai_view

FAILED = {"status": "error", "message": "SynthSeg 실행 실패 (code -6)", "image_digest": "d1"}
SERIES = [{"series_uid": "x1", "study_uid": "s1", "patient_id": "MRI-abc", "modality": "MR"}]


def _app():
    import ai_view
    ai_view.show_ai_analysis({"uid": "m1", "role": "manager"})


@pytest.fixture
def page(monkeypatch):
    calls = []

    def make(status="assigned"):
        studies = [{"_id": "s1", "study_uid": "s1", "workflow": {"status": status, "assignee_uid": "r1"}}]
        monkeypatch.setattr(ai_view, "catalog_or_error", lambda user=None: ([], studies, SERIES))
        monkeypatch.setattr(ai_view, "_current_digest", lambda s: "d1")
        monkeypatch.setattr(ai_view, "_run_analysis", lambda *a, **k: calls.append("run"))
        monkeypatch.setattr(ai_view, "_show_longitudinal", lambda *a, **k: None)
        monkeypatch.setattr(svc, "load_result", lambda uid: FAILED)
        monkeypatch.setattr(svc, "load_reading", lambda *a: None)
        return AppTest.from_function(_app, default_timeout=30), calls
    return make


def test_failed_result_shows_retry_and_runs(page):
    at, calls = page()
    at.run()
    assert not at.exception
    assert any("AI 분석 실패" in e.value for e in at.error)
    at.button(key="retry_x1").click().run()
    assert calls == ["run"]


def test_failed_result_no_retry_when_not_allowed(page):
    """판독 제출 뒤에는 AI를 다시 돌릴 수 없다 (RUN_STATUSES)."""
    at, calls = page(status="submitted")
    at.run()
    assert not at.exception
    assert not [b for b in at.button if b.key == "retry_x1"]

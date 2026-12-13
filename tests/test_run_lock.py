import os
import time

import pytest

from ai.run_lock import AnalysisBusy, exclusive


def test_second_run_is_rejected_while_first_runs(tmp_path):
    lock = tmp_path / "a.lock"
    with exclusive(lock):
        assert lock.exists()
        with pytest.raises(AnalysisBusy):
            with exclusive(lock):
                pass
    assert not lock.exists()


def test_lock_released_after_error(tmp_path):
    lock = tmp_path / "a.lock"
    with pytest.raises(ValueError):
        with exclusive(lock):
            raise ValueError("분석 실패")
    assert not lock.exists()
    with exclusive(lock):          # 다시 실행 가능
        pass


def test_stale_lock_from_crashed_server_is_replaced(tmp_path):
    lock = tmp_path / "a.lock"
    lock.write_text("123 0\n")
    old = time.time() - 3600
    os.utime(lock, (old, old))
    with exclusive(lock, stale_sec=1800):
        assert lock.read_text().split()[0] == str(os.getpid())


def test_recent_lock_is_respected(tmp_path):
    lock = tmp_path / "a.lock"
    lock.write_text("123 0\n")
    with pytest.raises(AnalysisBusy):
        with exclusive(lock, stale_sec=1800):
            pass
    assert lock.exists()           # 남의 잠금은 지우지 않음


def test_lock_held_until_result_saved(tmp_path, monkeypatch):
    """AI 화면: 분석뿐 아니라 결과 저장이 끝날 때까지 잠금을 유지한다 (#21 리뷰)."""
    import ai.inference
    import ai_service as svc
    import ai_view
    lock = tmp_path / "a.lock"
    monkeypatch.setattr(ai_view, "ANALYSIS_LOCK", lock)
    monkeypatch.setattr(ai_view, "series_directory", lambda s: tmp_path)
    monkeypatch.setattr(ai.inference, "analyze_dicom", lambda d, o: {"status": "error", "message": "x"})
    seen = []
    monkeypatch.setattr(svc, "save_result", lambda *a, **k: seen.append(lock.exists()))
    ai_view._run_analysis({}, {"series_uid": "1.2.3"}, {"uid": "m1", "role": "manager"}, None)
    assert seen == [True]          # 저장하는 동안 잠금이 있었음
    assert not lock.exists()       # 끝나면 풀림

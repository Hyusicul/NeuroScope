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

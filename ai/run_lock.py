"""AI 분석을 서버에서 한 번에 하나만 돌리기 위한 잠금 파일.

JCloud 서버는 RAM 4 GB라 SynthSeg 두 개가 동시에 돌면 스왑으로 몇 배 느려지거나 멈출 수 있다.
여러 사용자가 동시에 "AI 분석 실행"을 눌러도 하나만 돌고, 나머지는 바로 안내를 받는다.

- 운영체제와 상관없이 동작하도록 O_CREAT | O_EXCL (파일이 없을 때만 생성)을 쓴다.
- 서버가 분석 도중 꺼져 잠금 파일이 남아도, stale_sec이 지나면 오래된 잠금으로 보고 지운다.
  기본값은 SynthSeg 실행 시간 제한(900초)보다 넉넉하게 잡았다.
"""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path

STALE_SEC = 1800


class AnalysisBusy(RuntimeError):
    """다른 AI 분석이 진행 중."""


def _is_stale(path: Path, stale_sec: float) -> bool:
    try:
        return time.time() - path.stat().st_mtime > stale_sec
    except FileNotFoundError:
        return True


@contextmanager
def exclusive(path: str | Path, stale_sec: float = STALE_SEC):
    """with exclusive(잠금 파일): 블록 안은 서버 전체에서 하나만 실행된다. 이미 실행 중이면 AnalysisBusy."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if not _is_stale(path, stale_sec):
                raise AnalysisBusy("다른 AI 분석이 진행 중입니다. 끝난 뒤 다시 실행하세요.") from None
            path.unlink(missing_ok=True)   # 서버가 꺼지며 남은 오래된 잠금
    else:
        raise AnalysisBusy("다른 AI 분석이 진행 중입니다. 끝난 뒤 다시 실행하세요.")
    try:
        os.write(fd, f"{os.getpid()} {time.time():.0f}\n".encode())
        os.close(fd)
        yield
    finally:
        path.unlink(missing_ok=True)

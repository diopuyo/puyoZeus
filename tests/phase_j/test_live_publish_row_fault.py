"""配信 worker は、1 行の公開で例外が出ても止まらず、その行を HOLD にして次の正しい行で戻る (11/25 の見直しの 3)。

以前は例外 1 回で sse-publisher のスレッドが終わり、認識・評価は回り続けるのに表示が最後の 1 枚で固まった。
再現は schema に合わない行 (式の枠の見本の数が上限超え) を 1 回入れる形 (claude_jobs/release_review_20261125/t_publisher_dead.py)。
"""
from __future__ import annotations

import time
from typing import Any, Callable

import pytest

from src.phase_j.live_publish import LivePublisher, ROW_FAULT_TRACEBACK_LIMIT
from src.phase_j.validator import validate_snapshot

ASSETS = {name: 'test' for name in ('app_build_id', 'recognition_model_hash',
          'recognition_config_hash', 'prediction_model_hash', 'calibration_hash')}
WAIT_SEC = 5.0
POLL_SEC = 0.02
BAD_SAMPLES = 13   # schema の上限 (12) を超える = 公開の表が fail closed になる
FAULT_REASON = 'prediction_worker_fault'
FAULT_LOG = '1行の公開が失敗'


def alignment(samples: int) -> dict[str, dict[str, Any]]:
    return {side: dict(ready=False, samples=samples, offset=[0, 0]) for side in ('1P', '2P')}


def pending(samples: int, phase: str = 'verifying', progress: int = 0) -> dict[str, Any]:
    return dict(phase=phase, progress=progress, epoch=0,
                score_roi_alignment=alignment(samples), at=time.perf_counter())


def wait_until(check: Callable[[], bool]) -> bool:
    deadline = time.perf_counter() + WAIT_SEC
    while time.perf_counter() < deadline:
        if check():
            return True
        time.sleep(POLL_SEC)
    return False


def display(publisher: LivePublisher) -> dict[str, Any]:
    return publisher.hub.latest.display


@pytest.mark.parametrize('completion_driven', [False, True])
def test_bad_row_becomes_hold_and_next_good_row_recovers(
        completion_driven: bool, capsys: pytest.CaptureFixture[str]) -> None:
    publisher = LivePublisher(ASSETS, '127.0.0.1', 0, evaluation_driven=True,
                              completion_driven=completion_driven)
    publisher.start()
    try:
        publisher.input_pending(pending(0))
        assert wait_until(lambda: display(publisher).get('input_status') == 'verifying')
        publisher.input_pending(pending(BAD_SAMPLES))
        assert wait_until(lambda: publisher.row_fault_count >= 1)
        assert wait_until(lambda: display(publisher).get('primary_hold_reason') == FAULT_REASON)
        assert display(publisher)['status'] == 'hold'
        assert validate_snapshot(publisher.hub.latest).is_valid
        assert publisher.thread.is_alive() and publisher.error is None
        seq = publisher.hub.latest.identity['stream_seq']
        publisher.input_pending(pending(0, phase='calibrating', progress=10))
        assert wait_until(lambda: display(publisher).get('input_status') == 'calibrating')
        assert display(publisher).get('primary_hold_reason') != FAULT_REASON
        assert publisher.hub.latest.identity['stream_seq'] > seq
        assert isinstance(publisher.last_row_fault, ValueError)
    finally:
        publisher.close()   # 1 行の失敗は close() の例外にしない
    assert FAULT_LOG in capsys.readouterr().err


def test_same_fault_traceback_is_capped(capsys: pytest.CaptureFixture[str]) -> None:
    """周期の公開は同じ悪い行を何度も試すが、同じ種類の traceback は上限まで。"""
    publisher = LivePublisher(ASSETS, '127.0.0.1', 0)
    repeats = ROW_FAULT_TRACEBACK_LIMIT + 4
    for _ in range(repeats):
        publisher._note_row_fault(ValueError('同じ失敗'))
    assert publisher.row_fault_count == repeats
    assert capsys.readouterr().err.count(FAULT_LOG) == ROW_FAULT_TRACEBACK_LIMIT


def test_fault_hold_failure_still_stops_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """HOLD の公開まで失敗した時は、今までどおり worker が止まり close() が例外になる。"""
    publisher = LivePublisher(ASSETS, '127.0.0.1', 0, evaluation_driven=True)

    def broken(row: dict[str, Any], hold: float | None) -> None:
        raise RuntimeError('HOLD も出せない')

    monkeypatch.setattr(publisher, '_publish_fault_hold', broken)
    publisher.start()
    publisher.input_pending(pending(BAD_SAMPLES))
    assert wait_until(lambda: not publisher.thread.is_alive())
    assert isinstance(publisher.error, RuntimeError)
    with pytest.raises(RuntimeError, match='配信workerが失敗'):
        publisher.close()

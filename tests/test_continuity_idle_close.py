"""連鎖をつなぐ旗の時、閉じる合図を取りこぼした記録を時間 (a) と試合の境目 (b) で閉じる (11/25 の見直しの 1)。

合成の入力: 連鎖数つきの記録を、コマ落ち (2,2,3 コマおき) の時刻で流す。旗 OFF は今と同じ (何も閉じない)。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.continuity_idle_close import (
    IDLE_CLOSE_SEC, IDLE_ENV, IDLE_SEC_ENV, MATCH_END_ENV, REASON_IDLE, REASON_MATCH_END,
    DROP_ENV, ChainIdleClose, configure_chain_input_stride, idle_close_sec, match_end_close_enabled,
)

FPS = 30.0
DROP_PATTERN = (2, 2, 3)      # 本物の OBS の確かめで評価へ届いた行の間隔
STEP_GAP_SEC = 2.27           # 評価セット 26 区間の、連鎖数が増える間隔の最大
STUCK_START_SEC = 64.7        # コマ落ちの再現で開いたままだった 1 連鎖の出始め
STUCK_SEC = 13.8              # その記録が開いたままだった秒数
FORMULA_STAY_SEC = 0.7        # 最後の段の式が残る秒数
FRAME_TOLERANCE_SEC = max(DROP_PATTERN) / FPS
OVERRIDE_SEC = 3.5


def drop_times(start: float, end: float) -> list[float]:
    """start から end まで、2,2,3 コマおきの時刻。"""
    times, frame, k = [], int(round(start * FPS)), 0
    while frame / FPS <= end:
        times.append(frame / FPS)
        frame += DROP_PATTERN[k % len(DROP_PATTERN)]
        k += 1
    return times


def event(count: int) -> SimpleNamespace:
    return SimpleNamespace(chain_count=count, trigger_sec=0.0)


def test_flags_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(IDLE_ENV, raising=False)
    monkeypatch.delenv(DROP_ENV, raising=False)
    monkeypatch.delenv(MATCH_END_ENV, raising=False)
    assert idle_close_sec() is None and not match_end_close_enabled()
    closer = ChainIdleClose(idle_close_sec(), match_end_close_enabled())
    assert not closer.enabled
    for now in drop_times(0.0, STUCK_SEC):
        assert closer.close_reason('1P', now, event(1), None, now < STUCK_SEC / 2) is None


def test_flag_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(IDLE_ENV, '1')
    monkeypatch.setenv(MATCH_END_ENV, '1')
    monkeypatch.delenv(IDLE_SEC_ENV, raising=False)
    assert idle_close_sec() == IDLE_CLOSE_SEC and match_end_close_enabled()
    monkeypatch.setenv(IDLE_SEC_ENV, str(OVERRIDE_SEC))
    assert idle_close_sec() == OVERRIDE_SEC


def test_idle_closes_stuck_record_under_frame_drop() -> None:
    closer = ChainIdleClose(IDLE_CLOSE_SEC, False)
    closed_at = None
    for now in drop_times(STUCK_START_SEC, STUCK_START_SEC + STUCK_SEC):
        # 同じ式が出続けているだけでは動きに数えない
        formula = (40, 1) if now < STUCK_START_SEC + FORMULA_STAY_SEC else None
        if closer.close_reason('1P', now, event(1), formula, True) == REASON_IDLE:
            closed_at = now
            break
    assert closed_at is not None
    assert IDLE_CLOSE_SEC <= closed_at - STUCK_START_SEC <= IDLE_CLOSE_SEC + FRAME_TOLERANCE_SEC
    assert closer.closed == {REASON_IDLE: 1, REASON_MATCH_END: 0}


def test_real_chain_with_longest_step_gap_is_not_split() -> None:
    closer = ChainIdleClose(IDLE_CLOSE_SEC, False)
    steps = [STEP_GAP_SEC * k for k in range(8)]
    for now in drop_times(0.0, steps[-1]):
        count = sum(1 for step in steps if step <= now)
        assert closer.close_reason('2P', now, event(count), None, True) is None


def test_new_formula_value_counts_as_move_without_count_change() -> None:
    closer = ChainIdleClose(IDLE_CLOSE_SEC, False)
    assert closer.close_reason('1P', 0.0, event(1), (40, 1), True) is None
    assert closer.close_reason('1P', 2.0, event(1), (40, 8), True) is None      # 次の段の式 (連鎖数はまだ)
    assert closer.close_reason('1P', 4.0, event(1), (40, 8), True) is None      # 2.0 秒しか経っていない
    assert closer.close_reason('1P', 2.0 + IDLE_CLOSE_SEC, event(1), (40, 8), True) == REASON_IDLE


def test_record_is_forgotten_when_closed_elsewhere() -> None:
    closer = ChainIdleClose(IDLE_CLOSE_SEC, False)
    assert closer.close_reason('1P', 0.0, event(1), None, True) is None
    assert closer.close_reason('1P', 1.0, None, None, True) is None             # ほかの合図で閉じた
    assert closer.close_reason('1P', IDLE_CLOSE_SEC + 0.5, event(1), None, True) is None   # 新しい記録は数え直し


def test_match_end_only_closes_outside_match() -> None:
    closer = ChainIdleClose(None, True)
    for now in drop_times(0.0, STUCK_SEC):
        assert closer.close_reason('2P', now, event(10), None, True) is None    # 試合中は (b) だけでは閉じない
    assert closer.close_reason('2P', STUCK_SEC + 0.1, event(10), None, False) == REASON_MATCH_END
    assert closer.close_reason('1P', STUCK_SEC + 0.1, None, None, False) is None
    assert closer.closed == {REASON_IDLE: 0, REASON_MATCH_END: 1}


def test_sides_are_independent_and_reset_forgets() -> None:
    closer = ChainIdleClose(IDLE_CLOSE_SEC, False)
    closer.close_reason('1P', 0.0, event(1), None, True)
    closer.close_reason('2P', 2.0, event(1), None, True)
    assert closer.close_reason('1P', IDLE_CLOSE_SEC + 0.5, event(1), None, True) == REASON_IDLE
    assert closer.close_reason('2P', IDLE_CLOSE_SEC + 0.5, event(1), None, True) is None
    closer.reset()
    assert closer.close_reason('2P', 9.0, event(1), None, True) is None


def pipeline_like(closer: ChainIdleClose | None) -> SimpleNamespace:
    """認識の本体のうち、閉じる配線が触る欄だけを持つ物。"""
    from src.recognition_pipeline import RecognitionPipeline
    ns = SimpleNamespace(_chain_idle_close=closer, _chain_continuity=True,
                         _active_chain_1p=event(1), _active_chain_2p=None,
                         _formula_last_read_1p=None, _formula_last_read_2p=None,
                         _formula_accum_1p=None, _formula_accum_2p=None,
                         _last_chain_event_for_settle_1p=None, _last_chain_event_for_settle_2p=None)
    ns._stash_and_clear_active_chain = lambda side: RecognitionPipeline._stash_and_clear_active_chain(ns, side)
    ns.close = lambda now, active: RecognitionPipeline._close_chain_on_idle(ns, '1P', now, active)
    return ns


def test_pipeline_keeps_record_when_flags_off() -> None:
    off = pipeline_like(None)
    for now in drop_times(0.0, STUCK_SEC):
        assert not off.close(now, now < STUCK_SEC / 2)
    assert off._active_chain_1p is not None


def test_pipeline_clears_record_on_idle_and_match_end() -> None:
    idle = pipeline_like(ChainIdleClose(IDLE_CLOSE_SEC, False))
    assert not idle.close(0.0, True)
    assert idle.close(IDLE_CLOSE_SEC, True)
    assert idle._active_chain_1p is None and idle._last_chain_event_for_settle_1p is not None
    end = pipeline_like(ChainIdleClose(None, True))
    assert not end.close(0.0, True)
    assert not end.close(STUCK_SEC, True)
    assert end.close(STUCK_SEC + 0.1, False)
    assert end._active_chain_1p is None


@pytest.mark.parametrize('stride', [1, 2])
def test_only_on_drop_uses_source_stride(stride: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(IDLE_ENV, raising=False)
    monkeypatch.setenv(DROP_ENV, '1')
    closer = ChainIdleClose(idle_close_sec(), False, only_on_drop=True)
    pipe = pipeline_like(closer)
    configure_chain_input_stride(SimpleNamespace(pipe=pipe), stride)
    from src.recognition_pipeline import RecognitionPipeline
    close = RecognitionPipeline._close_chain_on_idle
    assert not close(pipe, '1P', 0.0, True, 0)
    assert not close(pipe, '1P', IDLE_CLOSE_SEC, True, stride)
    assert not close(pipe, '1P', IDLE_CLOSE_SEC, True, stride)  # 同じ番号
    assert close(pipe, '1P', IDLE_CLOSE_SEC, True, 3 * stride)


@pytest.mark.parametrize('transition', ['new_chain', 'absent', 'rewind', 'reset', 'other_side'])
def test_drop_evidence_belongs_to_one_chain(transition: str) -> None:
    closer = ChainIdleClose(IDLE_CLOSE_SEC, False, only_on_drop=True)
    closer.set_input_stride(1)
    first = event(1)
    assert closer.close_reason('1P', 0., first, None, True, 0) is None
    assert closer.close_reason('1P', 0.1, first, None, True, 3) is None
    side, index = '1P', 4
    if transition == 'new_chain':
        first = SimpleNamespace(chain_count=1, trigger_sec=0.2)
    elif transition == 'absent':
        closer.close_reason(side, 0.2, None, None, True, index)
    elif transition == 'rewind':
        index = 0
    elif transition == 'reset':
        closer.reset()
    else:
        side = '2P'
    assert closer.close_reason(side, 0.3, first, None, True, index) is None
    assert closer.close_reason(side, STUCK_SEC, first, None, True, index + 1) is None


def test_drop_without_stride_and_independent_match_end() -> None:
    closer = ChainIdleClose(IDLE_CLOSE_SEC, True, only_on_drop=True)
    assert closer.close_reason('1P', 0., event(1), None, True, 0) is None
    assert closer.close_reason('1P', STUCK_SEC, event(1), None, True, 100) is None
    assert closer.close_reason('1P', STUCK_SEC, event(1), None, False, 101) == REASON_MATCH_END

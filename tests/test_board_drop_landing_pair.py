"""コマ落ち後の着地は、前後で同じ組と支えを読めた時だけ取り込む。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src import board_persist_adopt as persist
from src.board import Board, COLOR_BLUE, COLOR_EMPTY, COLOR_GREEN, COLOR_RED, COLOR_YELLOW
from src.board_state_machine import BoardState, BoardStateMachine, DetectorSignals
from src.production_config import BOARD_DROP_LANDING_PAIR_DEFAULT


COLUMN, FLOOR, LOWER, UPPER = 1, 12, 11, 10
FRAME = persist.FRAME_SEC
FIRST_READ = 1.0
TWO_FRAME_GAP = 2 * FRAME


def settled_pair() -> tuple[Board, Board]:
    prior = Board()
    prior.set(FLOOR, COLUMN, COLOR_BLUE)
    received = prior.copy()
    received.set(LOWER, COLUMN, COLOR_YELLOW)
    received.set(UPPER, COLUMN, COLOR_YELLOW)
    return prior, received


def signals(board: Board, time: float) -> DetectorSignals:
    return DetectorSignals(time, board, True, raw_cnn_board=board)


@pytest.mark.parametrize(('mode', 'gap', 'detect', 'accepted'), [
    ('1', TWO_FRAME_GAP, BoardState.TSUMO_FALL, True),
    ('1', 4 * FRAME, BoardState.TSUMO_FALL, True),
    ('0', TWO_FRAME_GAP, BoardState.TSUMO_FALL, False),
    ('1', FRAME, BoardState.TSUMO_FALL, False),
    ('1', 6 * FRAME, BoardState.TSUMO_FALL, False),
    ('1', TWO_FRAME_GAP, BoardState.OJAMA_FALL, False),
])
def test_board_update_after_drop(monkeypatch: pytest.MonkeyPatch, mode: str, gap: float,
                                 detect: BoardState, accepted: bool) -> None:
    for flag in (persist.ENV, persist.ENV_SETTLED_CELLS):
        monkeypatch.setenv(flag, '1')
    monkeypatch.setenv(persist.ENV_DROP_LANDING_PAIR, mode)
    # おじゃま落下の確定は別の旗で起こるので、ここではコマ落ち側の条件だけを確かめる。
    monkeypatch.setenv(persist.ENV_OJAMA_FALL_SETTLE_RT, '0')
    machine = BoardStateMachine(stable_frame_count=3)
    prior, received = settled_pair()
    machine.context.confirmed_board = prior
    machine.context.state = BoardState.STABLE
    machine._detectors = [SimpleNamespace(detect=lambda ctx, sig: detect if sig.time_sec > FIRST_READ else None)]
    first_frame = int(round(FIRST_READ / FRAME))
    machine.update(first_frame, signals(received, FIRST_READ))
    updated = machine.update(first_frame + int(round(gap / FRAME)), signals(received, FIRST_READ + gap))
    assert updated.confirmed_board is not None
    if accepted:
        assert updated.state == BoardState.STABLE
        np.testing.assert_array_equal(updated.confirmed_board._grid, received._grid)
    else:
        assert updated.state == detect
        assert updated.confirmed_board.get(UPPER, COLUMN) == COLOR_EMPTY


@pytest.mark.parametrize('obstacle', ['first_read', 'other_color', 'no_support', 'changed', 'score', 'light', 'erasable'])
def test_pair_requires_current_and_previous_physical_evidence(monkeypatch: pytest.MonkeyPatch, obstacle: str) -> None:
    monkeypatch.setenv(persist.ENV_SETTLED_CELLS, '1')
    monkeypatch.setenv(persist.ENV_DROP_LANDING_PAIR, '1')
    prior, received = settled_pair()
    before = received.copy()
    if obstacle == 'other_color':
        before.set(UPPER, COLUMN, COLOR_GREEN)
    if obstacle == 'no_support':
        for board in (prior, received, before):
            board.set(FLOOR, COLUMN, COLOR_EMPTY)
    if obstacle == 'changed':
        received.set(FLOOR, COLUMN, COLOR_RED)
    if obstacle == 'erasable':
        for board in (prior, received, before):
            board.set(FLOOR, COLUMN, COLOR_YELLOW)
            board.set(FLOOR, COLUMN + 1, COLOR_YELLOW)
    ctx = SimpleNamespace(confirmed_board=prior, state=BoardState.STABLE, stable_recovery_counters={})
    if obstacle != 'first_read':
        persist.step(ctx, signals(before, FIRST_READ))
    current = replace(signals(received, FIRST_READ + TWO_FRAME_GAP),
                      own_score_delta=int(obstacle == 'score'), effect_gate_window_active=obstacle == 'light')
    assert not persist.drop_pair_has_settled(ctx, current, ctx)


def test_release_default_is_on(monkeypatch: pytest.MonkeyPatch) -> None:
    assert BOARD_DROP_LANDING_PAIR_DEFAULT
    monkeypatch.delenv(persist.ENV_DROP_LANDING_PAIR, raising=False)
    monkeypatch.setenv(persist.ENV_SETTLED_CELLS, '1')
    prior, received = settled_pair()
    ctx = SimpleNamespace(confirmed_board=prior, state=BoardState.STABLE, stable_recovery_counters={})
    persist.step(ctx, signals(received, FIRST_READ))
    assert persist.drop_pair_has_settled(ctx, signals(received, FIRST_READ + TWO_FRAME_GAP), ctx)

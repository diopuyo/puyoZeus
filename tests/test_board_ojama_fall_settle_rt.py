"""おじゃまの落下の開始と継続で、確認した色ぷよの組を取り込む。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src import board_persist_adopt as persist
from src.board import Board, COLOR_BLUE, COLOR_EMPTY, COLOR_GREEN, COLOR_OJAMA, COLOR_RED
from src.board_state_machine import BoardState, BoardStateMachine, DetectorSignals
from src.production_config import BOARD_OJAMA_FALL_SETTLE_RT_DEFAULT


COLUMN, OTHER_COLUMN = 1, 3
UPPER, LOWER, SUPPORT = 3, 4, 5
FLOOR = persist.BOTTOM_ROW
FRAME = persist.FRAME_SEC
FIRST_READ = 1.0


def scene(upper: int = UPPER) -> tuple[Board, Board]:
    confirmed = Board()
    lower = upper + 1
    for row in range(lower + 1, FLOOR + 1):
        confirmed.set(row, COLUMN, COLOR_OJAMA)
    read = confirmed.copy()
    read.set(upper, COLUMN, COLOR_GREEN)
    read.set(lower, COLUMN, COLOR_BLUE)
    return confirmed, read


def run_pair(confirmed: Board, before: Board, now: DetectorSignals, start: BoardState) -> BoardStateMachine:
    machine = BoardStateMachine(stable_frame_count=3)
    machine.context.confirmed_board = confirmed.copy()
    machine.context.state = start
    machine._detectors = [SimpleNamespace(
        detect=lambda ctx, sig: BoardState.OJAMA_FALL if sig.time_sec > FIRST_READ else None,
    )]
    first_frame = round(FIRST_READ / FRAME)
    machine.update(first_frame, DetectorSignals(FIRST_READ, before, True, raw_cnn_board=before))
    machine.update(round(now.time_sec / FRAME), now)
    assert machine.context.state == BoardState.OJAMA_FALL
    assert machine.context.confirmed_board is not None
    return machine


@pytest.fixture
def enable_persist(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (persist.ENV, persist.ENV_SETTLED_CELLS):
        monkeypatch.setenv(key, '1')


@pytest.mark.parametrize(('flag', 'start', 'gap', 'accepted'), [
    ('1', BoardState.TSUMO_FALL, 4 * FRAME, True),
    ('1', BoardState.OJAMA_FALL, 2 * FRAME, True),
    ('1', BoardState.OJAMA_FALL, 5 * FRAME, True),
    ('0', BoardState.OJAMA_FALL, 2 * FRAME, False),
    (None, BoardState.OJAMA_FALL, 2 * FRAME, True),
    ('1', BoardState.OJAMA_FALL, FRAME, False),
    ('1', BoardState.OJAMA_FALL, 6 * FRAME, False),
])
def test_color_pair_during_ojama(monkeypatch: pytest.MonkeyPatch, enable_persist: None,
                                 flag: str | None, start: BoardState, gap: float, accepted: bool) -> None:
    assert BOARD_OJAMA_FALL_SETTLE_RT_DEFAULT
    if flag is None:
        monkeypatch.delenv(persist.ENV_OJAMA_FALL_SETTLE_RT, raising=False)
    else:
        monkeypatch.setenv(persist.ENV_OJAMA_FALL_SETTLE_RT, flag)
    confirmed, before = scene()
    raw = before.copy()
    raw.set(FLOOR, OTHER_COLUMN, COLOR_OJAMA)
    now = DetectorSignals(FIRST_READ + gap, raw, True, raw_cnn_board=raw)
    machine = run_pair(confirmed, before, now, start)
    expected = before if accepted else confirmed
    np.testing.assert_array_equal(machine.context.confirmed_board._grid, expected._grid)
    assert machine.context.confirmed_board.get(FLOOR, OTHER_COLUMN) == COLOR_EMPTY


@pytest.mark.parametrize('obstacle', (
    'color', 'support', 'upper', 'changed', 'corrected', 'erasable', 'effect', 'score', 'slide', 'from_chain',
))
def test_ojama_pair_needs_repeated_supported_colors(monkeypatch: pytest.MonkeyPatch, enable_persist: None,
                                                    obstacle: str) -> None:
    monkeypatch.setenv(persist.ENV_OJAMA_FALL_SETTLE_RT, '1')
    confirmed, before = scene()
    if obstacle == 'support':
        confirmed.set(SUPPORT, COLUMN, COLOR_EMPTY)
        before.set(SUPPORT, COLUMN, COLOR_OJAMA)
    if obstacle == 'erasable':
        for board in (confirmed, before):
            board.set(SUPPORT, COLUMN, COLOR_BLUE)
            board.set(SUPPORT + 1, COLUMN, COLOR_BLUE)
            board.set(SUPPORT + 2, COLUMN, COLOR_BLUE)
    raw = before.copy()
    if obstacle == 'color':
        before.set(UPPER, COLUMN, COLOR_RED)
    if obstacle == 'upper':
        raw.set(UPPER - 1, COLUMN, COLOR_OJAMA)
    if obstacle == 'changed':
        raw.set(FLOOR, COLUMN, COLOR_RED)
    cnn = raw.copy()
    if obstacle == 'corrected':
        cnn.set(LOWER, COLUMN, COLOR_RED)
    now = replace(DetectorSignals(FIRST_READ + 3 * FRAME, cnn, True, raw_cnn_board=raw),
                  effect_gate_window_active=obstacle == 'effect', own_score_delta=int(obstacle == 'score'),
                  slide_motion=obstacle == 'slide')
    start = BoardState.CHAIN if obstacle == 'from_chain' else BoardState.OJAMA_FALL
    machine = run_pair(confirmed, before, now, start)
    np.testing.assert_array_equal(machine.context.confirmed_board._grid, confirmed._grid)


def test_waits_for_the_pair_near_the_top(monkeypatch: pytest.MonkeyPatch, enable_persist: None) -> None:
    monkeypatch.setenv(persist.ENV_OJAMA_FALL_SETTLE_RT, '1')
    confirmed, raw = scene(UPPER - 1)
    now = DetectorSignals(FIRST_READ + 3 * FRAME, raw, True, raw_cnn_board=raw)
    machine = run_pair(confirmed, raw, now, BoardState.TSUMO_FALL)
    np.testing.assert_array_equal(machine.context.confirmed_board._grid, confirmed._grid)

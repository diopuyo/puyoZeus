"""W78 の生観測、取り消し範囲、監視終了の回帰試験。"""
from __future__ import annotations

import json
import logging

import pytest

from src.board import COLOR_BLUE, COLOR_EMPTY, COLOR_OJAMA, COLOR_RED, COLOR_UNKNOWN, Board
from src.board_state_machine import BoardState, StateContext
from src.landing_empty_retract import EMPTY_READS_REQUIRED, LandingEmptyRetract

UPPER = (0, 1)
VISIBLE = (1, 1)
NEIGHBOR = (1, 2)
SUPPORT = (2, 1)
LANDING_FRAME = 100
LANDING_SEC = 10.0


class Landing:
    def __init__(self, upper_color: int = COLOR_BLUE) -> None:
        self.before = Board()
        self.before.set(*SUPPORT, COLOR_RED)
        placed = self.before.copy()
        placed.set(*UPPER, upper_color)
        placed.set(*VISIBLE, COLOR_RED)
        placed.set(*NEIGHBOR, COLOR_BLUE)
        self.ctx = StateContext(
            state=BoardState.STABLE, confirmed_board=placed, pending_board=placed.copy(),
        )
        self.memory = {UPPER: upper_color, VISIBLE: COLOR_RED, NEIGHBOR: COLOR_BLUE, SUPPORT: COLOR_RED}
        self.ctx.stable_recovery_counters.update(dict.fromkeys(self.memory, 2))
        self.ctx.recovery_cells.update(self.memory)
        self.watch = LandingEmptyRetract()
        self.read(0, 0, COLOR_RED, BoardState.TSUMO_FALL, self.before)

    def read(
        self, offset: int, seconds: float, color: int, previous: BoardState = BoardState.STABLE,
        before: Board | None = None, *, support: int = COLOR_RED,
    ) -> tuple[tuple[int, int], ...]:
        raw = Board()
        raw.set(*UPPER, COLOR_UNKNOWN)
        raw.set(*VISIBLE, color)
        raw.set(*NEIGHBOR, COLOR_BLUE)
        raw.set(*SUPPORT, support)
        return self.watch.step(
            self.ctx, previous, before, raw, LANDING_FRAME + offset,
            LANDING_SEC + seconds, "1P", self.memory,
        )


@pytest.mark.parametrize("upper_color", [COLOR_BLUE, COLOR_UNKNOWN])
def test_retract_clears_both_boards_w25_and_recovery(
    upper_color: int, caplog: pytest.LogCaptureFixture,
) -> None:
    landing = Landing(upper_color)
    original = landing.ctx.confirmed_board
    with caplog.at_level(logging.WARNING, logger="src.landing_empty_retract"):
        assert landing.read(1, 0.03, COLOR_RED) == ()
        for index, offset in enumerate((0.1, 0.2, 0.25), start=2):
            assert landing.read(index, offset, COLOR_EMPTY) == ()
        assert landing.read(6, 0.4, COLOR_EMPTY) == (VISIBLE, UPPER)
    assert original is not None and original.get(*VISIBLE) == COLOR_RED
    for board in (landing.ctx.confirmed_board, landing.ctx.pending_board):
        assert board is not None
        assert board.get(*VISIBLE) == board.get(*UPPER) == COLOR_EMPTY
        assert board.get(*NEIGHBOR) == COLOR_BLUE
        assert board.get(*SUPPORT) == COLOR_RED
    assert landing.memory == {UPPER: COLOR_EMPTY, VISIBLE: COLOR_EMPTY, NEIGHBOR: COLOR_BLUE, SUPPORT: COLOR_RED}
    assert set(landing.ctx.stable_recovery_counters) == landing.ctx.recovery_cells == {NEIGHBOR, SUPPORT}
    records = [json.loads(record.message.split(" ", 1)[1]) for record in caplog.records]
    assert [(row["row"], row["color"]) for row in records] == [(1, COLOR_RED), (0, upper_color)]
    assert records[0]["raw"] == [COLOR_RED, *([COLOR_EMPTY] * 4)]
    assert records[1]["raw"] == [COLOR_UNKNOWN] * 5


@pytest.mark.parametrize(("state", "support"), [
    (BoardState.STABLE, COLOR_EMPTY),
    (BoardState.STABLE, COLOR_BLUE),
    (BoardState.OJAMA_FALL, COLOR_RED),
])
def test_upper_pair_survives_unreliable_empty_reads(state: BoardState, support: int) -> None:
    landing = Landing()
    original = landing.ctx.confirmed_board
    pending = landing.ctx.pending_board
    memory = landing.memory.copy()
    for offset in range(1, EMPTY_READS_REQUIRED + 1):
        unreliable = offset == 1
        landing.ctx.state = state if unreliable else BoardState.STABLE
        observed = support if unreliable else COLOR_RED
        assert landing.read(offset, offset / 30, COLOR_EMPTY, support=observed) == ()
    assert landing.ctx.confirmed_board is original
    assert landing.ctx.pending_board is pending
    assert landing.memory == memory
    assert original is not None and landing.watch.publication_board(original, Board(), original) is original


def test_upper_pair_survives_another_observed_color_before_empty_reads() -> None:
    landing = Landing()
    original = landing.ctx.confirmed_board
    assert landing.read(1, 1 / 30, COLOR_BLUE) == ()
    for offset in range(2, EMPTY_READS_REQUIRED + 2):
        assert landing.read(offset, offset / 30, COLOR_EMPTY) == ()
    assert landing.ctx.confirmed_board is original
    assert original is not None and landing.watch.publication_board(original, Board(), original) is original


@pytest.mark.parametrize(("sequence", "retract"), [
    ([(0.02, COLOR_RED), (0.04, COLOR_RED), *[(t, COLOR_EMPTY) for t in (0.1, 0.2, 0.3, 0.4)]], False),
    ([(0.03, COLOR_EMPTY), (0.06, COLOR_EMPTY), (0.09, COLOR_UNKNOWN), (0.12, COLOR_EMPTY), (0.15, COLOR_EMPTY)], False),
    ([(t, COLOR_EMPTY) for t in (0.333, 0.37, 0.42, 0.5)], True),
    ([(t, COLOR_EMPTY) for t in (0.334, 0.37, 0.42, 0.5)], False),
    ([(t, COLOR_EMPTY) for t in (0.32, 0.37, 0.42, 0.501)], False),
])
def test_observation_boundaries(sequence: list[tuple[float, int]], retract: bool) -> None:
    landing = Landing()
    outcomes = [landing.read(i, t, color) for i, (t, color) in enumerate(sequence, start=1)]
    assert sum(bool(cells) for cells in outcomes) == int(retract)


@pytest.mark.parametrize("interruption", [BoardState.CHAIN, BoardState.GRAVITY_SETTLE, BoardState.MENU])
def test_state_interrupts_the_watch(interruption: BoardState) -> None:
    landing = Landing()
    for index in range(1, 8):
        landing.ctx.state = interruption if index == 3 else BoardState.STABLE
        assert landing.read(index, index / 30, COLOR_EMPTY) == ()


def test_ojama_overwrite_is_preserved() -> None:
    landing = Landing()
    assert landing.ctx.confirmed_board is not None
    for index in range(1, 8):
        if index == 3:
            landing.ctx.confirmed_board.set(*VISIBLE, COLOR_OJAMA)
        assert landing.read(index, index / 30, COLOR_EMPTY) == ()
    assert landing.ctx.confirmed_board.get(*VISIBLE) == COLOR_OJAMA


def test_color_correction_keeps_the_cell_in_its_landing() -> None:
    landing = Landing(COLOR_UNKNOWN)
    assert landing.ctx.confirmed_board is not None
    landing.ctx.confirmed_board.set(*UPPER, COLOR_BLUE)
    for index in (1, 2, 3):
        assert landing.read(index, index / 30, COLOR_EMPTY) == ()
    assert landing.read(4, 4 / 30, COLOR_EMPTY) == (VISIBLE, UPPER)


def test_new_landing_starts_its_own_count_and_preserves_previous_upper_cell() -> None:
    landing = Landing()
    for index in (1, 2, 3):
        assert landing.read(index, index / 30, COLOR_EMPTY) == ()
    before = landing.ctx.confirmed_board
    assert before is not None
    before = before.copy()
    before.set(*VISIBLE, COLOR_EMPTY)
    assert landing.read(4, 4 / 30, COLOR_EMPTY, BoardState.TSUMO_FALL, before) == ()
    for index in (5, 6, 7):
        assert landing.read(index, index / 30, COLOR_EMPTY) == ()
    assert landing.read(8, 8 / 30, COLOR_EMPTY) == ()
    confirmed = landing.ctx.confirmed_board
    assert confirmed is not None and confirmed.get(*UPPER) == COLOR_BLUE
    assert confirmed.get(*VISIBLE) == COLOR_RED
    published = landing.watch.publication_board(confirmed, before, confirmed)
    assert published is not None and published.get(*VISIBLE) == COLOR_EMPTY
    assert published.get(*UPPER) == COLOR_BLUE


def test_visible_only_retraction_requires_current_empty_and_keeps_internal_boards() -> None:
    lower = (3, 1)
    upper = (2, 1)
    before = Board()
    confirmed = before.copy()
    confirmed.set(*lower, COLOR_RED)
    confirmed.set(*upper, COLOR_BLUE)
    pending = confirmed.copy()
    ctx = StateContext(state=BoardState.STABLE, confirmed_board=confirmed, pending_board=pending)
    memory = {lower: COLOR_RED, upper: COLOR_BLUE}
    ctx.stable_recovery_counters[lower] = 2
    ctx.recovery_cells.add(lower)
    watch = LandingEmptyRetract()
    raw = Board()
    raw.set(*upper, COLOR_BLUE)
    assert watch.step(ctx, BoardState.TSUMO_FALL, before, raw, LANDING_FRAME, LANDING_SEC, "1P", memory) == ()
    for offset in range(1, 5):
        assert watch.step(ctx, BoardState.STABLE, confirmed, raw, LANDING_FRAME + offset,
                          LANDING_SEC + offset / 30, "1P", memory) == ()
    published = watch.publication_board(confirmed, raw, confirmed)
    assert published is not None and published.get(*lower) == COLOR_EMPTY
    assert published.get(*upper) == COLOR_BLUE
    assert ctx.confirmed_board is confirmed and ctx.confirmed_board.get(*lower) == COLOR_RED
    assert ctx.pending_board is pending and ctx.pending_board.get(*lower) == COLOR_RED
    assert memory[lower] == COLOR_RED
    assert ctx.stable_recovery_counters[lower] == 2 and lower in ctx.recovery_cells

    assert watch.publication_board(confirmed, confirmed, confirmed) is confirmed
    assert watch.publication_board(confirmed, raw, pending) is not pending
    corrected = confirmed.copy()
    corrected.set(*lower, COLOR_BLUE)
    assert watch.publication_board(corrected, raw, corrected) is corrected
    assert watch.publication_board(confirmed, raw, confirmed) is confirmed

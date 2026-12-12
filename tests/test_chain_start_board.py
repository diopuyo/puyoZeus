"""発火前の観測を使い、最初の式と一致しない盤面を採用しない。"""
from types import SimpleNamespace

import pytest

from src.board import Board
from src.board_state_machine import BoardState
from src.chain import ChainSimulator
from src.chain_start_board import ChainStartBoard


def firing_board() -> Board:
    rows = [[0] * 6 for _ in range(13)]
    rows[-1][:4] = [1] * 4
    return Board.from_list(rows)


def test_prefers_last_matching_observation_before_formula() -> None:
    history = ChainStartBoard()
    history.push(1.0, firing_board())
    history.push(1.03, Board())
    event = SimpleNamespace(trigger_sec=1.0)
    reading = SimpleNamespace(valid=True, product=40)
    found = history.find(event, reading, 1.06, ChainSimulator())
    assert found is not None
    assert (found._grid == firing_board()._grid).all()
    assert history.find(event, reading, 1.1, ChainSimulator()) is None


def test_does_not_adopt_current_or_mismatching_board() -> None:
    history = ChainStartBoard()
    history.push(1.0, Board())
    history.push(1.1, firing_board())
    event = SimpleNamespace(trigger_sec=1.0)
    reading = SimpleNamespace(valid=True, product=40)
    assert history.find(event, reading, 1.1, ChainSimulator()) is None


def test_invalid_read_does_not_consume_first_formula_check() -> None:
    history = ChainStartBoard()
    history.push(1.0, firing_board())
    event = SimpleNamespace(trigger_sec=1.0)
    assert history.find(event, SimpleNamespace(valid=False), 1.1, ChainSimulator()) is None
    assert history.find(event, SimpleNamespace(valid=True, product=40), 1.1, ChainSimulator()) is not None


@pytest.mark.parametrize('verified,confirmed_ok,old_stamp,want_confirmed', [
    (True, True, 1.0, True), (False, True, 1.0, False),
    (True, False, 1.0, False), (True, True, 1.1, False),
])
def test_confirmed_start_is_preferred_after_drop_end(verified: bool, confirmed_ok: bool,
                                                     old_stamp: float, want_confirmed: bool) -> None:
    history = ChainStartBoard()
    raw = firing_board()
    confirmed = firing_board() if confirmed_ok else Board()
    confirmed._grid[-1, -1] = 2
    history.observe_after_drop_end(0.9, SimpleNamespace(verified_chain_end='next' if verified else None,
                                                       state=BoardState.CHAIN, confirmed_board=None))
    history.push(1.0, raw)
    history.observe_after_drop_end(old_stamp, SimpleNamespace(verified_chain_end=None,
                                                              state=BoardState.STABLE, confirmed_board=confirmed))
    found = history.find(SimpleNamespace(trigger_sec=1.1), SimpleNamespace(valid=True, product=40),
                         1.1, ChainSimulator())
    assert found is not None
    assert (found._grid == (confirmed if want_confirmed else raw)._grid).all()
    history.push(1.2, raw)
    next_found = history.find(SimpleNamespace(trigger_sec=1.3), SimpleNamespace(valid=True, product=40),
                              1.3, ChainSimulator())
    assert next_found is not None and (next_found._grid == raw._grid).all()

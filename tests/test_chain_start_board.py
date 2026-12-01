"""発火前の観測を使い、最初の式と一致しない盤面を採用しない。"""
from types import SimpleNamespace

from src.board import Board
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

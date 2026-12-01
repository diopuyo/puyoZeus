"""連鎖をつなぐ旗の時、終わった連鎖を古い盤から計算し直した「こだま」の記録を作らない決まり (W72 の残り、2026-11-23) の試験。"""
from types import SimpleNamespace

from src.board import Board
from src.chain import ChainSimulator
from src.chain_echo_guard import ECHO_CELL_TOL, ECHO_SEC, ChainEchoGuard, cells_unexplained
from src.recognition_pipeline import RecognitionPipeline

ROWS, COLS = 13, 6


def board(cells: dict) -> Board:
    rows = [[0] * COLS for _ in range(ROWS)]
    for (r, c), v in cells.items():
        rows[r][c] = v
    return Board.from_list(rows)


# 下の段に赤 4 つ (消える) と、その上の青 1 つ (落ちる)。
BEFORE = board({(12, 0): 1, (12, 1): 1, (12, 2): 1, (12, 3): 1, (11, 0): 2, (12, 5): 3})
AFTER = board({(12, 0): 2, (12, 5): 3})


def guard() -> ChainEchoGuard:
    return ChainEchoGuard(ChainSimulator(exclude_hidden_row_from_pop=True))


def test_echo_when_drop_is_the_finished_chain() -> None:
    g = guard()
    g.observe('1P', True, 10.0)
    assert g.is_echo('1P', SimpleNamespace(before_board=BEFORE), AFTER, 10.4)


def test_ojama_fallen_after_chain_is_not_a_difference() -> None:
    fallen = board({(12, 0): 2, (12, 5): 3, (12, 1): 9, (12, 2): 9, (11, 5): 9})
    assert cells_unexplained(AFTER, fallen) == 0
    g = guard()
    g.observe('1P', True, 10.0)
    assert g.is_echo('1P', SimpleNamespace(before_board=BEFORE), fallen, 10.4)


def test_new_chain_after_the_last_one_is_not_an_echo() -> None:
    """前の連鎖の後にさらにぷよが消えている (本物の新しい連鎖) なら合わない。"""
    more = board({(12, 5): 3})
    g = guard()
    g.observe('2P', True, 10.0)
    assert cells_unexplained(AFTER, more) == 1 <= ECHO_CELL_TOL   # 1 マスは読みの揺れの内
    much_more = board({})
    stale = board({(12, 0): 1, (12, 1): 1, (12, 2): 1, (12, 3): 1, (11, 0): 2, (12, 5): 3,
                   (10, 0): 4, (9, 0): 4, (8, 0): 4, (11, 1): 4})
    assert not g.is_echo('2P', SimpleNamespace(before_board=stale), much_more, 10.4)


def test_no_recent_record_is_not_an_echo() -> None:
    g = guard()
    g.observe('1P', True, 10.0)
    assert not g.is_echo('1P', SimpleNamespace(before_board=BEFORE), AFTER, 10.0 + ECHO_SEC + 0.1)
    assert not g.is_echo('2P', SimpleNamespace(before_board=BEFORE), AFTER, 10.4)   # 側ごと
    g.observe('1P', True, 20.0)
    g.reset()
    assert not g.is_echo('1P', SimpleNamespace(before_board=BEFORE), AFTER, 20.4)


def test_missing_boards_are_not_echo() -> None:
    g = guard()
    g.observe('1P', True, 10.0)
    assert not g.is_echo('1P', SimpleNamespace(before_board=None), AFTER, 10.4)
    assert not g.is_echo('1P', SimpleNamespace(before_board=BEFORE), None, 10.4)


def test_pipeline_methods_follow_the_flag() -> None:
    on = SimpleNamespace(_chain_echo_guard=guard(), _active_chain_1p=SimpleNamespace(), _active_chain_2p=None)
    RecognitionPipeline._observe_chain_echo(on, 10.0)
    assert RecognitionPipeline._is_chain_echo(on, '1P', SimpleNamespace(before_board=BEFORE), AFTER, 10.4)
    assert not RecognitionPipeline._is_chain_echo(on, '2P', SimpleNamespace(before_board=BEFORE), AFTER, 10.4)
    off = SimpleNamespace(_chain_echo_guard=None, _active_chain_1p=SimpleNamespace(), _active_chain_2p=None)
    RecognitionPipeline._observe_chain_echo(off, 10.0)
    assert not RecognitionPipeline._is_chain_echo(off, '1P', SimpleNamespace(before_board=BEFORE), AFTER, 10.4)

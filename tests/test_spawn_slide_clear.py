"""NEXT が動いたコマの窒息の升の片付け (PUYO_SPAWN_SLIDE_CLEAR、既定 OFF) を検査する。"""
from types import SimpleNamespace

import pytest

from src import spawn_slide_clear as spawn
from src.board import Board
from src.board_state_machine import BoardState

RED, BLUE, YELLOW, OJAMA = 1, 2, 4, 9


def ctx(cells: dict, state: BoardState = BoardState.STABLE) -> SimpleNamespace:
    b = Board()
    for (r, c), v in cells.items():
        b.set(r, c, v)
    counters = {(1, 2): 3, (0, 2): 2, (5, 0): 1}
    return SimpleNamespace(confirmed_board=b, state=state, stable_recovery_counters=counters,
                           recovery_cells={(1, 2), (5, 0)})


def test_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(spawn.ENV, raising=False)
    assert not spawn.enabled()
    monkeypatch.setenv(spawn.ENV, '1')
    assert spawn.enabled()


def test_clears_spawned_pair_on_high_column() -> None:
    # 配信 11/20 第 25 試合 1P: 3 列目が 11 段目まで積まれ、出たばかりの組 (紫/赤) が 13・12 段目に入った
    c = ctx({(0, 2): 5, (1, 2): RED, (2, 2): YELLOW, (3, 2): OJAMA, (1, 0): BLUE})
    assert spawn.apply(c)
    b = c.confirmed_board
    assert (b.get(0, 2), b.get(1, 2), b.get(2, 2), b.get(3, 2), b.get(1, 0)) == (0, 0, YELLOW, OJAMA, BLUE)
    assert c.stable_recovery_counters == {(5, 0): 1}
    assert c.recovery_cells == {(5, 0)}


def test_noop_when_empty_or_busy_or_none() -> None:
    assert not spawn.apply(ctx({(2, 2): YELLOW}))
    busy = ctx({(1, 2): RED, (2, 2): YELLOW}, state=BoardState.CHAIN)
    assert not spawn.apply(busy) and busy.confirmed_board.get(1, 2) == RED
    settle = ctx({(1, 2): RED}, state=BoardState.GRAVITY_SETTLE)
    assert not spawn.apply(settle)
    none = SimpleNamespace(confirmed_board=None, state=BoardState.STABLE)
    assert not spawn.apply(none)


def test_landing_third_cell_cleared() -> None:
    # 10/2 第 58 試合 2P: 置いた組 (4,4)・(7,3) と同じコマで、出たばかりの組の (1,2) も書かれた
    c = ctx({(2, 2): YELLOW, (3, 2): YELLOW})
    spawn.remember(c)
    for (r, col), v in {(1, 2): 5, (4, 4): 5, (7, 3): 3}.items():
        c.confirmed_board.set(r, col, v)
    assert spawn.apply_landing(c)
    b = c.confirmed_board
    assert (b.get(1, 2), b.get(4, 4), b.get(7, 3)) == (0, 5, 3)


def test_landing_real_death_shapes_kept() -> None:
    # 組を 3 列目の上に置いた (窒息の升を含めて 2 マス)・おじゃまで埋まった・前から埋まっていた は変えない
    for added in ({(1, 2): RED, (0, 2): BLUE}, {(1, 2): RED, (1, 3): BLUE},
                  {(1, 2): OJAMA, (1, 1): OJAMA, (1, 3): OJAMA}, {(1, 2): RED, (5, 0): OJAMA, (6, 0): OJAMA}):
        c = ctx({(2, 2): YELLOW})
        spawn.remember(c)
        for (r, col), v in added.items():
            c.confirmed_board.set(r, col, v)
        assert not spawn.apply_landing(c), added
        assert c.confirmed_board.get(1, 2) != 0
    c = ctx({(1, 2): RED, (2, 2): YELLOW})
    spawn.remember(c)
    c.confirmed_board.set(5, 0, RED)
    c.confirmed_board.set(6, 0, BLUE)
    assert not spawn.apply_landing(c)
    first = ctx({(1, 2): RED, (5, 0): RED, (6, 0): BLUE})      # 前のコマの控えが無い
    assert not spawn.apply_landing(first)

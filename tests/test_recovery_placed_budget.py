"""置き終わったツモの色の勘定 (PUYO_RECOVERY_PLACED_BUDGET、既定 OFF、W70) を検査する。"""
from types import SimpleNamespace

import pytest

from src import recovery_placed_budget as budget
from src.board import Board

RED, BLUE, GREEN, YELLOW = 1, 2, 3, 4
NOW = 10.0


def ctx(queue: list) -> SimpleNamespace:
    return SimpleNamespace(next_queue=list(queue), placed_budget={})


def board(cells: dict) -> Board:
    b = Board()
    for (r, c), v in cells.items():
        b.set(r, c, v)
    return b


def test_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(budget.ENV, raising=False)
    assert not budget.enabled()
    monkeypatch.setenv(budget.ENV, '1')
    assert budget.enabled()


def test_on_next_books_placed_pair_not_falling_or_next() -> None:
    c = ctx([(RED, BLUE), (GREEN, GREEN), (YELLOW, YELLOW)])   # 置き終わった・落下中・NEXT
    budget.on_next(c, NOW)
    assert sorted(e[0] for e in c.placed_budget[budget.LEFT]) == [RED, BLUE]
    assert budget.allowed(c, [(11, 0, GREEN), (10, 0, YELLOW)], NOW) == set()   # 落下中・NEXT の色は通さない
    short = ctx([(RED, BLUE), (GREEN, GREEN)])
    budget.on_next(short, NOW)
    assert not short.placed_budget.get(budget.LEFT)


def test_allowed_from_bottom_up_to_count_and_expires() -> None:
    c = ctx([(RED, RED), (GREEN, GREEN), (YELLOW, YELLOW)])
    budget.on_next(c, NOW)
    cands = [(5, 1, RED), (7, 1, RED), (6, 1, RED), (7, 2, BLUE)]
    assert budget.allowed(c, cands, NOW) == {(7, 1), (6, 1)}            # 赤 2 つまで・下の段から・青は無し
    assert budget.allowed(c, cands, NOW+budget.TTL_SEC+0.1) == set()   # 失効


def test_spawn_area_never_allowed() -> None:
    # 配信 11/20 第 25 試合: 出たばかりの組 (3 列目の 12・13 段目) が置き終わった組と同じ色で入った
    c = ctx([(RED, BLUE), (GREEN, GREEN), (YELLOW, YELLOW)])
    budget.on_next(c, NOW)
    spawn = [(1, 2, RED), (0, 2, BLUE), (1, 1, RED), (1, 3, BLUE), (0, 5, RED)]
    assert budget.allowed(c, spawn, NOW) == set()
    assert budget.allowed(c, [(1, 0, RED), (2, 2, BLUE)], NOW) == {(1, 0), (2, 2)}   # 端の 12 段目・11 段目は通す
    assert budget.allowed(c, spawn+[(2, 2, RED)], NOW) == {(2, 2)}                   # 除外は勘定を減らさない


def test_consume_and_recent_netting() -> None:
    c = ctx([(RED, BLUE), (GREEN, GREEN), (YELLOW, YELLOW)])
    budget.on_next(c, NOW)
    budget.consume_added(c, board({}), board({(12, 0): RED}), NOW+0.2)
    assert [e[0] for e in c.placed_budget[budget.LEFT]] == [BLUE]
    # 着地の合流が NEXT の動きより先: 盤に先に入った 2 色は、後から来た組の分と相殺して積まない
    d = ctx([(RED, BLUE), (GREEN, GREEN)])
    budget.consume_added(d, board({}), board({(12, 0): RED, (12, 1): BLUE}), NOW)
    d.next_queue.append((YELLOW, YELLOW))
    budget.on_next(d, NOW+0.3)
    assert not d.placed_budget[budget.LEFT]
    e = ctx([(RED, BLUE), (GREEN, GREEN)])
    budget.consume_added(e, board({}), board({(12, 0): RED}), NOW)
    e.next_queue.append((YELLOW, YELLOW))
    budget.on_next(e, NOW+budget.RECENT_SEC+0.5)                     # 相殺の窓を過ぎた分は積む
    assert sorted(x[0] for x in e.placed_budget[budget.LEFT]) == [RED, BLUE]


def test_clear_and_cap() -> None:
    c = ctx([(RED, RED)])
    for i in range(10):
        c.next_queue.append((BLUE, GREEN) if i % 2 else (YELLOW, RED))
        budget.on_next(c, NOW+i*0.1)
    assert len(c.placed_budget[budget.LEFT]) == budget.MAX_ENTRIES
    budget.clear(c)
    assert c.placed_budget == {}

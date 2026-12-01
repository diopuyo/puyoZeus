"""セカンドの手数に最後の 1 手を足す旗 (PUYO_RETR_SECOND_LAST_MOVE、既定 OFF) を検査する。"""
from types import SimpleNamespace

import numpy as np
import pytest

from src.phase_j import live_retr_second_lastmove as last
from src.phase_j._live_ex_frozen.src import dl1k_retr as retr
from src.phase_j.live_retr_use_cols import CALC
from tests.test_retr_use_cols import CMO, use_record

RATE = 70
PROFILE = [700*k for k in range(1, 17)]   # 撃った側の手ごとの累積最大 (得点)
FAR = 100.                                # 撃った側の連鎖がずっと先に終わる (返しの方が先に終わる)


@pytest.fixture
def restore(monkeypatch: pytest.MonkeyPatch) -> None:
    """凍結の関数の差し替えを試験ごとに元へ戻す。"""
    monkeypatch.setattr(retr, 'hands_in', retr.hands_in)
    monkeypatch.setattr(retr, 'second_of', retr.second_of)
    monkeypatch.setattr(retr, last.INSTALLED_ATTR, False, raising=False)
    monkeypatch.setattr(retr, 'seed_pairs', lambda *a: ([[1, 2]]*retr.DEPTH, 'ok'))
    monkeypatch.setattr(retr, 'encode', lambda board, pairs: ([0], [[1, 2]]))


def case(ret_kind: str = 'board_chain', end_o: float = FAR) -> tuple:
    """受け側 s = 0 の返し、撃った側 o = 1 は連鎖中 (終わり = now + end_o)。盤は EX の予測の盤。"""
    board = np.zeros((retr.ROWS, retr.COLS), dtype=np.int64)
    engine = SimpleNamespace(retr_ama=SimpleNamespace(profile=lambda *a: PROFILE))
    value = dict(board_prediction_active=[True, True], boards=[board.ravel(), board.ravel()])
    ret = dict(kind=ret_kind, steps=2)
    now = 10.
    return engine, value, 0, now, [None, now+end_o], [False, True], ret, RATE, None


def test_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(last.ENV, raising=False)
    assert not last.enabled()
    monkeypatch.setenv(last.ENV, '1')
    assert last.enabled()


def test_return_ends_first_gives_zero_off_and_one_move_on(restore: None) -> None:
    sec, d, why = retr.second_of(*case())
    assert (sec, d['N'], why) == (0., 0, 'n0') and d['T'] < 0
    assert last.install() and not last.install()   # 2 回目は何もしない
    sec, d, why = retr.second_of(*case())
    assert (sec, d['N'], why) == (float(PROFILE[0]//RATE), 1, 'ama')


def test_more_time_adds_exactly_one(restore: None) -> None:
    off = retr.second_of(*case(end_o=0.))
    last.install()
    on = retr.second_of(*case(end_o=0.))
    assert off[1]['N'] >= 1 and on[1]['N'] == off[1]['N']+last.LAST_MOVE
    assert on[0] == float(PROFILE[min(on[1]['N'], retr.DEPTH)-1]//RATE)


def test_no_return_and_outside_second_unchanged(restore: None) -> None:
    last.install()
    sec, d, why = retr.second_of(*case(ret_kind='none'))
    assert (sec, d['N'], why) == (0., 0, 'no_return')
    board = np.zeros((retr.ROWS, retr.COLS), dtype=np.int64)
    assert retr.hands_in(board, -1.) == 0        # second_of の外 (受け側の小連鎖など) は +1 しない


def test_use_cols_second_follows_recorded_policy() -> None:
    u = use_record(10.)
    u['sec'] = dict(u['sec'], back=10.+FAR, end_o=10.+FAR)   # 撃った側が戻る前に返しが終わる → N = 0
    assert CALC.values(u, None, 10.)['second'] == 0.
    u['policy'] = dict(u['policy'], last_move=True)
    assert CALC.values(u, None, 10.)['second'] == float(CMO[0]//u['rate'])

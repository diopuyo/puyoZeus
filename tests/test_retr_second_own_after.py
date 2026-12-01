"""受け側が連鎖中の時のセカンドの時間の旗 (PUYO_RETR_SECOND_OWN_AFTER、既定 OFF) を検査する。"""
from types import SimpleNamespace

import numpy as np
import pytest

from src.phase_j import live_retr_second_own_after as own
from src.phase_j._live_ex_frozen.src import dl1k_retr as retr
from src.phase_j._live_ex_frozen.src import dl1k_retr_fix as fix
from src.phase_j._live_ex_frozen.src.prefire_context_v410 import duration
from src.phase_j.live_retr_use_cols import CALC

RATE = 70
H = 3
NOW = 10.
END_S = 11.                                   # 受け側の小連鎖の終わり
END_O = 15.                                   # 撃った側の連鎖の終わり (受け側の小連鎖より長い)
PROFILE = [700*k for k in range(1, 17)]       # 受け側の連鎖の後の cummax (得点)
PROFILE_O = [1400*k for k in range(1, 17)]    # 撃った側の cummax


def own_diag(**changes: object) -> dict:
    return dict(dict(end_s=END_S, h=H, own_after=PROFILE[H-1]//RATE, own_after_why='ama'), **changes)


@pytest.fixture
def restore(monkeypatch: pytest.MonkeyPatch) -> list:
    """凍結の関数の差し替えを試験ごとに元へ戻す。Run.second は渡された ret を記録するだけの物にする。"""
    seen: list = []
    monkeypatch.setattr(retr, own.INSTALLED_ATTR, False, raising=False)
    monkeypatch.setattr(retr.Ama, 'profile', lambda self, *a, **k: PROFILE)
    monkeypatch.setattr(retr._RetrRun, 'second', lambda self, s, ret, rem: seen.append(ret))

    def after_chain(engine: object, side: int, board: object, h: int, rate: int, pending: int) -> tuple:
        profile = retr.Ama.profile(None, [0], [[1, 2]])
        return profile[h-1]//rate, 0, 'ama'
    monkeypatch.setattr(fix, 'after_chain', after_chain)
    return seen


def run(why: str = 'own_chain', **diag: object) -> SimpleNamespace:
    return SimpleNamespace(why=[why, None], diag=[own_diag(**diag), None], now=NOW)


def test_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(own.ENV, raising=False)
    assert not own.enabled()
    monkeypatch.setenv(own.ENV, '1')
    assert own.enabled()


def test_after_ret_rules() -> None:
    ret = own.after_ret(own_diag(), PROFILE, NOW)
    assert ret == dict(kind='after_small', start=END_S, end=END_S, after=dict(kind='ama', cummax=PROFILE, h=H))
    assert own.after_ret(own_diag(end_s=NOW-1.), PROFILE, NOW)['start'] == NOW   # 終わりの予測が過ぎていれば今から
    for diag, profile in ((own_diag(own_after_why='h0'), PROFILE), (own_diag(own_after=0), PROFILE),
                          (own_diag(h=0), PROFILE), (own_diag(end_s=None), PROFILE), (own_diag(), None)):
        assert own.after_ret(diag, profile, NOW) is None


def test_busy_becomes_after_small_only_for_own_chain_side(restore: list) -> None:
    retr._RetrRun.second(run(), 0, dict(kind='busy'), 5.)
    assert restore[-1]['kind'] == 'busy'                       # 差し込む前は busy のまま
    assert own.install() and not own.install()                  # 2 回目は何もしない
    fix.after_chain(None, 0, None, H, RATE, 0)
    retr._RetrRun.second(run(), 0, dict(kind='busy'), 5.)
    assert restore[-1]['kind'] == 'after_small' and restore[-1]['after']['cummax'] == PROFILE
    fix.after_chain(None, 0, None, H, RATE, 0)
    retr._RetrRun.second(run(why='carry'), 0, dict(kind='busy'), 5.)
    assert restore[-1]['kind'] == 'busy'                       # 連鎖中の経路 (own_chain) 以外は触らない
    fix.after_chain(None, 1, None, H, RATE, 0)
    retr._RetrRun.second(run(), 0, dict(kind='busy'), 5.)
    assert restore[-1]['kind'] == 'busy'                       # 別の側の探索の結果は使わない
    retr._RetrRun.second(run(), 0, dict(kind='busy'), 5.)
    assert restore[-1]['kind'] == 'busy'                       # 結果は 1 回で使い捨て


def second_case(ret: dict) -> tuple:
    board = np.zeros((retr.ROWS, retr.COLS), dtype=np.int64)
    engine = SimpleNamespace(retr_ama=SimpleNamespace(profile=lambda *a: PROFILE_O))
    value = dict(board_prediction_active=[True, True], boards=[board.ravel(), board.ravel()])
    return engine, value, 0, NOW, [END_S, END_O], [True, True], ret, RATE, None


def test_second_counts_attacker_moves_until_after_chain_return(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retr, 'seed_pairs', lambda *a: ([[1, 2]]*retr.DEPTH, 'ok'))
    monkeypatch.setattr(retr, 'encode', lambda board, pairs: ([0], [[1, 2]]))
    sec, d, why = retr.second_of(*second_case(dict(kind='busy')))
    assert (sec, d['N'], why) == (0., 0, 'n0') and d['ret_end'] == END_S
    sec, d, why = retr.second_of(*second_case(own.after_ret(own_diag(), PROFILE, NOW)))
    end = END_S+H*retr.SEC_PER_HAND+duration(retr.steps_from_score(PROFILE[H-1]))
    assert d['ret_end'] == end and d['T'] == end-END_O and d['N'] >= 1 and why == 'ama'
    assert sec == float(PROFILE_O[min(d['N'], retr.DEPTH)-1]//RATE)


def own_use(policy: dict, ret_kind: str, ret_end: float) -> dict:
    return dict(cat='own', hmode='deadline', D=END_O, Dnow=NOW, S=END_S, h=H, I=200, fixed=20, cm=PROFILE,
                rate=RATE, h2=5, kind='own', now=NOW, policy=policy,
                sec=dict(why='ama', back=END_O, ret_end=ret_end, ret_kind=ret_kind, res_o=True, end_o=END_O,
                         lvl=20, cmo=PROFILE_O, N=1, T=1.))


def test_use_cols_own_after_matches_t0_and_off_is_unchanged() -> None:
    policy = dict(top50=True, refire=True)
    end = END_S+H*retr.SEC_PER_HAND+duration(retr.steps_from_score(PROFILE[H-1]))
    off = own_use(policy, 'busy', END_S)
    assert CALC.return_end(off, None, NOW, H, PROFILE[H-1]//RATE) == END_S          # 旗 OFF は今までどおり
    on = own_use(dict(policy, own_after=True), 'after_small', end)
    assert CALC.return_end(on, None, NOW, H, PROFILE[H-1]//RATE) == end              # t0 では second_of と同じ値
    assert CALC.return_end(on, None, NOW, 0, 0) == END_S                             # 組む手が無ければ連鎖の終わり
    assert CALC.return_end(on, None, END_S+1., H, PROFILE[H-1]//RATE) == (
        (END_S+1.)+H*retr.SEC_PER_HAND+duration(retr.steps_from_score(PROFILE[H-1])))

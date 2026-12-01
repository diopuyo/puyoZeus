"""返しの使う時点の 12 列 (PUYO_RETR_USE_COLS、既定 OFF) の保持・側ごとの元・欠測・旗 OFF を検査する。"""
import math

import pytest

from src.phase_j.live_ex_hold import LiveExHold
from src.phase_j.live_light_hold import kept_result
from src.phase_j.live_retr_use_cols import CALC, ENV, RESULT_KEY, USE_COLUMNS, fill, side_values
from src.phase_j._live_ex_frozen.src.dl1k_columns import COLUMNS
from src.phase_j._live_ex_frozen.src.dl1k_retr import COLUMNS as RETR_COLUMNS, SECOND_COLUMNS

CM = [70*k for k in range(1, 17)]
CMO = [140*k for k in range(1, 17)]


def use_record(now: float) -> dict:
    """通常の経路 (攻め側が連鎖中・締め切りから h) の材料。"""
    return dict(cat='basic', hmode='deadline', D=now+2.0, S=now, h=3, I=80, rate=70, kind='ama', fixed=0,
                cm=CM, h2=5, now=now, steps=None,
                sec=dict(why='ama', back=now+2.0, ret_end=None, ret_kind='ama', res_o=True, end_o=now+2.0,
                         lvl=20, cmo=CMO, N=1, T=1.),
                policy=dict(top50=True, refire=True))


def source(input_t: float, uses: list) -> dict:
    extra = dict.fromkeys(COLUMNS, 1.)
    extra.update(dict.fromkeys((*RETR_COLUMNS, *SECOND_COLUMNS), math.nan))
    extra.update(retR_c_p1=3., av_ex_p1=input_t+.2, av_ex_p2=input_t+.2)
    return dict(extra=extra, input_t=input_t, eligible_at=input_t+.2, result={RESULT_KEY: uses})


def event(t: float, **changes: object) -> dict:
    return dict(dict(group=(1, 1), t=t, row_key=str(t), fight=True,
                     reset={'p1': False, 'p2': False}), **changes)


def expected(u: dict, t1: float) -> dict:
    v = CALC.values(u, None, t1)
    return {f'{stem}_p1': float(v[k]) for stem, k in zip(
        ('retR_c_use', 'retR_h_use', 'retR_r_use', 'retR_lethal_use', 'retR_second_use', 'retR_net2_use'),
        ('C', 'h', 'R', 'lethal', 'second', 'net2'))}


def same(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


@pytest.fixture
def use_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, '1')


def test_original_and_held_use_row_time(use_on: None) -> None:
    hold, u = LiveExHold(), use_record(10.)
    values = hold.adopt(event(10.4), source(10., [u, None]), 'ok')
    assert all(same(values[c], v) for c, v in expected(u, 10.4).items())
    assert all(math.isnan(values[c]) for c in USE_COLUMNS if c.endswith('_p2'))
    held = hold.adopt(event(10.85), None, 'not_yet')
    assert held['ex_hold_mode_p1'] == 'held'
    assert all(same(held[c], v) for c, v in expected(u, 10.85).items())
    assert expected(u, 10.85) != expected(u, 10.4)   # 時刻だけで h・C が変わる例になっている
    assert set(USE_COLUMNS) <= set(hold.columns) and set(USE_COLUMNS) <= set(hold.learning)


def test_hold_expiry_and_missing_record(use_on: None) -> None:
    hold = LiveExHold()
    hold.adopt(event(10.4), source(10., [None, None]), 'ok')
    values = hold.adopt(event(10.5), None, 'stale')
    assert all(math.isnan(values[c]) for c in USE_COLUMNS)
    hold = LiveExHold()
    hold.adopt(event(10.4), source(10., [use_record(10.), None]), 'ok')
    expired = hold.adopt(event(10.95), None, 'not_yet')
    assert all(math.isnan(expired[c]) for c in USE_COLUMNS)


def test_records_pruned_to_referenced(use_on: None) -> None:
    hold = LiveExHold()
    hold.adopt(event(10.4), source(10., [use_record(10.), None]), 'ok')
    hold.adopt(event(10.9), source(10.5, [use_record(10.5), None]), 'ok')
    assert set(hold._retr_uses) == {10.5}


def test_c_missing_gives_missing(use_on: None) -> None:
    values = {'ex_hold_source_input_t_p1': 10., 'ex_hold_source_input_t_p2': 10., 'retR_c_p1': math.nan}
    fill(values, {10.: [use_record(10.), use_record(10.)]}, 10.4)
    assert all(math.isnan(values[c]) for c in USE_COLUMNS if c.endswith('_p1'))
    assert all(math.isnan(v) for v in side_values(dict(use_record(10.), kind=None), 3., 10.4).values())


def test_off_leaves_columns_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV, raising=False)
    hold = LiveExHold()
    values = hold.adopt(event(10.4), source(10., [use_record(10.), None]), 'ok')
    assert not set(USE_COLUMNS) & set(values)
    assert not set(USE_COLUMNS) & set(hold.columns)
    assert not hasattr(hold, '_retr_uses')


def test_light_choices_keep_only_records(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, '1')
    assert kept_result({'retr_use': [1], 'big': 2}) == {'retr_use': [1]}
    assert kept_result({'big': 2}) == {}
    assert kept_result(None) == {}
    assert kept_result(object()) == {}
    monkeypatch.setenv(ENV, '0')
    assert kept_result({'retr_use': [1], 'big': 2}) == {}


def test_small_shift_and_second_zero_cases() -> None:
    # 締め切り 12.0・小連鎖の終わり 10.6 → h0 = floor((12.0 − 10.6) / 0.733) = 1 (timing と同じ)
    u = dict(cat='small', hmode='small', D=12., Dnow=10., S=None, h=1, h_basic=3, I=60, fixed=10, cm=CM, rate=70,
             h2=4, kind='small', small_end=10.6, now=10., unresolved=False,
             sec=dict(why='ama', back=12., ret_end=None, ret_kind='after_small', res_o=True, end_o=12., lvl=10,
                      cmo=CMO, N=1, T=1., after_kind='ama', small_end=10.6),
             policy=dict(top50=True, refire=False))
    v0, v1 = CALC.values(u, None, 10.), CALC.values(u, None, 11.)
    assert v0['h'] == 1. and v0['C'] == 10+CM[0]//70
    assert v1['h'] == 0. and v1['C'] == 10. and v1['R'] == 50.   # 0.4 秒しか残らず探索分が 0 になる
    h0 = dict(use_record(10.), kind='h0', h=0)
    assert CALC.values(h0, None, 10.5)['second'] == 0.

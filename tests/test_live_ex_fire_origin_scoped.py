"""再通知の基点を使う射影と、観測側の完走判定を検査する。"""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from src.phase_j import live_ex_compute
from src.phase_j._live_ex_frozen.src import prefire_post_b3
from src.phase_j._live_ex_frozen.src.b3_score_ledger import ChainRecord
from src.phase_j._live_ex_frozen.src.dl1k_engine import ExEngine
from src.phase_j._live_ex_frozen.src.prefire_pending_v47 import ConnectedLedger
from src.phase_j.live_ex_engine import LiveExEngine
from src.phase_j.live_ex_origin import value_chain_scope


SCOPED = 'PUYO_RETR_FIRE_ORIGIN_SCOPED'
ORIGINAL, RENOTICE, STABLE, REQUEST = 2., 4., 4.1, 4.2
BOARD = np.zeros((13, 6), dtype=np.int8)
SCORE = 700


def chain(stamp: float) -> dict:
    return dict(signature=(stamp, 1, SCORE), started=stamp, finished=False,
                generated_at_fire=3, carry_at_fire=19, best=dict(scores=[SCORE]),
                result=dict(board=BOARD.ravel().tolist(), evidence_times=[stamp], conflict=False),
                observed=[dict(count=1)], pool=[])


def set_fixture(engine: ExEngine, reply: bool) -> None:
    state = engine.state
    state.game_idx, state.game_start_t = 1, 0.
    state.sl = ConnectedLedger()
    state.sl.core.origin_sec = 0.
    state.sl.core.st[0].generated_total = 3
    state.sl.core.chains.append(ChainRecord(0, 1, ORIGINAL, t_end=3.))
    state.sl_snap = dict(available_at=RENOTICE, generated_p1=3, generated_p2=0,
                         pending_p1=0, pending_p2=0, margin_origin_sec=0., rate=70.)
    engine.ledger_history = [(0., 1, 0, 50, 0), (3., 3, 0, 19, 0)]
    for side in state.sides:
        side.board = BOARD.copy()
        side.board_t = ORIGINAL
    if reply:
        engine.chains[1] = chain(RENOTICE)
    forecast = SimpleNamespace(chain_id=ORIGINAL, has_prediction=True)
    engine.retr_fire = SimpleNamespace(observe=lambda *_: None,
        current=lambda side, now: forecast if side == 0 and now < STABLE else None)


def observe(engine: ExEngine, stamp: float, game: int, raw: list[dict]) -> None:
    engine.state.t = stamp
    for i, (side, row) in enumerate(zip(engine.state.sides, raw)):
        side.state = row['state']['state']
        engine._finish_chain(i, stamp, row)
    if stamp == RENOTICE:
        engine.chains[0] = chain(stamp)


def run(monkeypatch: pytest.MonkeyPatch, scoped: bool, stable_key: bool, reply: bool) -> tuple:
    monkeypatch.setenv(SCOPED, str(int(scoped)))
    wrapper = LiveExEngine({}, None, stable_key=stable_key)
    engine = wrapper.engine
    set_fixture(engine, reply)
    engine.observe = lambda stamp, game, raw: observe(engine, stamp, game, raw)
    p2 = 'CHAIN' if reply else 'OJAMA_FALL'
    try:
        first = wrapper.observe(packet(RENOTICE, 'CHAIN', p2))
        first_value = live_ex_compute.compute(engine)['proof']
        wrapper.observe(packet(STABLE, 'STABLE', p2))
        probe = wrapper.observe(packet(REQUEST, 'CHAIN', p2))
        value = live_ex_compute.compute(engine)['proof']
        current = dict(engine.chains[0])
        return first, first_value, probe, value, current
    finally:
        wrapper.close()


def packet(stamp: float, left: str, right: str) -> dict:
    return dict(t=stamp, game=1, raw=[dict(state=dict(state=status)) for status in (left, right)])


@pytest.mark.parametrize('stable_key', [False, True])
@pytest.mark.parametrize('reply', [False, True])
def test_renotification(monkeypatch: pytest.MonkeyPatch, stable_key: bool, reply: bool) -> None:
    monkeypatch.setenv('PUYO_EX_RETR', '1')
    monkeypatch.setenv('PUYO_EX_XC', '0')
    monkeypatch.setenv('PUYO_RETR_FIRE_ORIGIN_HOLD', '1')
    monkeypatch.setenv('PUYO_LIGHT_ROBUST_CELLS', '0')
    monkeypatch.setattr(live_ex_compute, 'add_retr', lambda *_: None)
    monkeypatch.setattr(live_ex_compute, 'retr_details', lambda *_: None)
    monkeypatch.setattr(live_ex_compute, 'proof_of', lambda engine, value: deepcopy(value))
    monkeypatch.setattr(live_ex_compute, 'search_of', lambda *_: (None, None, None))

    off_first, off_value, off_probe, off_end, off_chain = run(monkeypatch, False, stable_key, reply)
    on_first, on_value, on_probe, on_end, on_chain = run(monkeypatch, True, stable_key, reply)

    assert off_first.fight and on_first == off_first
    assert off_value is not None and off_value == on_value
    assert off_value['generated_at_fire'][0] == 1
    assert off_probe.key == on_probe.key
    assert off_probe.fight is reply
    assert off_chain['finished'] and off_chain['started'] == ORIGINAL
    assert on_probe.fight
    assert not on_chain['finished'] and on_chain['started'] == RENOTICE
    assert 'retr_origin' not in on_chain and 'physical_end_sec' not in on_chain
    assert (on_chain['generated_at_fire'], on_chain['carry_at_fire']) == (3, 19)
    assert off_end is not None and off_end == on_end


def test_identity_uses_the_observed_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('PUYO_EX_RETR', '1')
    monkeypatch.setenv('PUYO_RETR_FIRE_ORIGIN_HOLD', '1')
    monkeypatch.setenv(SCOPED, '1')
    monkeypatch.setenv('PUYO_EX_CHAIN_IDENTITY', '1')
    wrapper = LiveExEngine({}, None)
    engine = wrapper.engine
    set_fixture(engine, reply=True)
    engine.state.colors.known = lambda: (None, (1, 2, 3, 4))
    engine.observe = lambda stamp, game, raw: observe(engine, stamp, game, raw)
    notice = dict(trigger_sec=REQUEST, chain_count=2, total_score=SCORE)
    monkeypatch.setattr(prefire_post_b3, 'advance', lambda current, *_: current['result'])
    monkeypatch.setattr(prefire_post_b3, 'error', lambda *_: 0.)

    def initial(side: int, event: dict, stamp: float, colors: tuple) -> dict:
        current = chain(event['trigger_sec'])
        current['pool'] = [dict(current['best'], final=current['result']['board'], log_weight=0.)]
        return current

    def observe_renotification(stamp: float, game: int, raw: list[dict]) -> None:
        observe(engine, stamp, game, raw)
        engine._chains(stamp, raw)

    engine._initial = initial
    try:
        engine.step(RENOTICE, 1, packet(RENOTICE, 'CHAIN', 'CHAIN')['raw'])
        on_board = engine.chains[0]
        on_board['pool'] = [dict(on_board['best'], final=on_board['result']['board'], log_weight=0.)]
        on_board['_identity_observation'] = dict(t=RENOTICE, trigger=RENOTICE, count=2, tsumo=None)
        # 次コマの計算用写しにも、実際の通知と同じ同一性の根拠が届く。
        engine.step(STABLE, 1, packet(STABLE, 'STABLE', 'CHAIN')['raw'])
        new = packet(REQUEST, 'CHAIN', 'CHAIN')['raw']
        new[0]['chain_event'] = dict(namespace=notice)
        engine.observe = observe_renotification
        engine.step(REQUEST, 1, new)
        assert engine.probe().key[2][0] == RENOTICE
        with value_chain_scope(engine):
            assert engine.chains[0]['signature'][0] == REQUEST
        assert engine.chains[0] is on_board
    finally:
        wrapper.close()


def test_restores_after_exception_without_retr_on_probe_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('PUYO_EX_RETR', '0')
    monkeypatch.setenv('PUYO_RETR_FIRE_ORIGIN_HOLD', '1')
    monkeypatch.setenv(SCOPED, '1')
    wrapper = LiveExEngine({}, None, stable_key=True)
    engine = wrapper.engine
    set_fixture(engine, reply=False)
    engine.observe = lambda stamp, game, raw: observe(engine, stamp, game, raw)
    try:
        engine.step(RENOTICE, 1, packet(RENOTICE, 'CHAIN', 'OJAMA_FALL')['raw'])
        live = engine.chains
        with pytest.raises(RuntimeError, match='試験の失敗'):
            with value_chain_scope(engine):
                assert engine.chains[0]['started'] == ORIGINAL
                raise RuntimeError('試験の失敗')
        assert engine.chains is live and engine.chains[0]['started'] == RENOTICE
        assert 'retr_origin' not in engine.chains[0]
    finally:
        wrapper.close()

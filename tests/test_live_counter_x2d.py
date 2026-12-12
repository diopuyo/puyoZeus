"""予告の先読みと返しの列が配信・学習の向きで同じ値になることを確認する。"""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.b3_column_spec import COUNTER_X2D_SPECS, Kind, build_column_specs, swap_sides
from src.b3_counter_x2d import (CounterForecast, RETD_COLUMNS, SIDES, X2D_COLUMNS, RetDHistory, RetDResult,
                               retd_publish_time, visible_return)
from src.phase_j._live_ex_frozen.src import dl1k_retr as retr
from src.phase_j.live_24h import Live24h
from src.phase_j.live_counter_retd import RetDComputer
from src.phase_j.live_ex_hold import LiveExHold
from tests.test_live_24h_hold import source as hold_source
from tests.test_live_24h_model import Worker, extra, model, result
from tests.test_live_retr_visible import setup_case


def ledger(generated: tuple[float, float], inflight: tuple[float, float],
           active: tuple[int, int], predicted: tuple[float, float],
           pending: tuple[float, float]) -> dict[str, float]:
    return {f'{stem}_{side}': value for stem, pair in (
        ('sl_generated', generated), ('sl_inflight', inflight), ('chain_active', active),
        ('chain_pred_ojama', predicted), ('net_pending', pending),
    ) for side, value in zip(SIDES, pair)}


def test_counter_forecast_uses_pre_chain_ledger_and_signed_pending() -> None:
    calc = CounterForecast()
    calc.observe(ledger((10, 20), (math.nan, 0), (0, 0), (math.nan, math.nan), (6, 0)))
    row = ledger((10, 22), (4, 0), (1, 1), (12, 8), (0, 7))
    calc.observe(row)
    expected = dict(fc_rem_p1=8, fc_rem_p2=6, fc_net_p1=-9, fc_net_p2=9,
                    fc_pending_p1=0, fc_pending_p2=9)
    assert calc.values(row) == expected
    committed = ledger((14, 22), (0, 0), (1, 1), (12, 8), (0, 7))
    calc.observe(committed)
    assert calc.values(committed) == expected
    ended = ledger((20, 23), (0, 0), (0, 1), (12, math.nan), (0, 7))
    calc.observe(ended)
    values = calc.values(ended)
    assert values['fc_rem_p1'] == 0
    assert all(math.isnan(value) for key, value in values.items() if key != 'fc_rem_p1')
    restarted = ledger((22, 23), (0, 0), (1, 0), (7, math.nan), (0, 0))
    calc.observe(restarted)
    assert calc.values(restarted)['fc_rem_p1'] == 5


def test_counter_symmetry_preserves_side_independent_value() -> None:
    assert tuple(spec.name for spec in COUNTER_X2D_SPECS) == X2D_COLUMNS
    assert all(spec.dtype == 'f8' and spec.kind is Kind.SIDE_ABS for spec in COUNTER_X2D_SPECS)
    prev = ledger((10, 30), (0, 0), (0, 0), (0, 0), (0, 0))
    row = ledger((12, 31), (3, 1), (1, 1), (24, 30), (4, 0))
    right, left = CounterForecast(), CounterForecast()
    input_specs = build_column_specs(True, True)
    right.observe(prev)
    left.observe(swap_sides(prev, input_specs))
    right.observe(row)
    mirrored = swap_sides(row, input_specs)
    left.observe(mirrored)
    values = dict(right.values(row), retD_c_p1=2, retD_c_p2=5, retD_r_p1=-9, retD_r_p2=13,
                  df_sl_net=4, mode_exchange=1, elapsed_first_move=28.5)
    swapped = swap_sides(values)
    mirrored_fc = left.values(mirrored)
    assert mirrored_fc == {k: swapped[k] for k in mirrored_fc}
    assert swapped['fc_net_p1'] == -values['fc_net_p1']
    assert swapped['retD_c_p1'] == 5 and swapped['retD_r_p2'] == -9
    assert (swapped['mode_exchange'], swapped['elapsed_first_move']) == (1, 28.5)
    assert swap_sides(swapped) == values


@pytest.mark.parametrize('reason, hands, capacity, expected', [
    ('ama', 1, 1, (1, 39)), ('ama', 2, 2, (2, 38)), ('ama', 3, 3, (3, 37)),
    ('ama', 12, 10, (3, 37)), ('h0', 0, 0, (0, 40)),
    ('board_chain', 7, 26, (26, 14)), ('carry', 7, 10, (10, 30)),
])
def test_visible_return(reason: str, hands: int, capacity: int, expected: tuple[int, int]) -> None:
    assert visible_return(reason, capacity, 40-capacity, hands, [75, 149, 220, 700], 70) == expected


def test_retd_is_taken_from_the_same_ama_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('PUYO_COUNTER_X2D_COLS', '1')
    monkeypatch.setenv('PUYO_RETR_OWN_CHAIN', '0')
    engine, value = setup_case(monkeypatch)
    engine._resolving = lambda side: side == 1
    calls = []
    engine.retr_ama.profile = lambda *args: calls.append(args) or [70, 140, 210, 700] + [700]*12
    on, why = retr.compute_retr(engine, value, counter_x2d=True)
    assert why[0] == 'ama' and on['retR_h_p1'] > 3
    assert len(calls) == 2
    assert (on['retR_c_p1'], on['retD_c_p1'], on['retD_r_p1']) == (10, 3, 97)
    assert retr.swap(on)['retD_r_p2'] == 97
    off, off_why = retr.compute_retr(engine, value)
    assert why == off_why and not set(RETD_COLUMNS).intersection(off)
    assert len(calls) == 4


def test_ret_r_hold_does_not_attach_ret_d() -> None:
    baseline = LiveExHold()
    counter = LiveExHold()
    src = dict(hold_source(), serial=1, captured_at=10.0)
    new = dict(src, extra=dict(src['extra'], **dict.fromkeys(RETD_COLUMNS, 7.0)))
    args = (10.2, .2, 10.2, dict(key=(1, 1), fight=True))
    off, reason = baseline.available(*args, src, 'available', 1)
    on, on_reason = counter.available(*args, new, 'available', 1)
    assert reason == on_reason and off['serial'] == on['serial']
    assert not set(RETD_COLUMNS).intersection(on['extra'])


def test_ret_d_history_uses_latest_eligible_input_in_the_same_game() -> None:
    history = RetDHistory()
    older = RetDResult(4, 1.0, 7, retd_publish_time(1., 0.), (3, 4, -2, 8), 10.0)
    latest = RetDResult(5, 1.1, 7, retd_publish_time(1.1, 300.), (math.nan,)*4, 10.2)
    boundary = RetDResult(6, 2.0, 8, retd_publish_time(2., 0.), (9, 7, 3, 2), 11.0)
    history.results.extend((older, latest, boundary))
    assert history.select(1.4, 7) == older
    assert history.select(1.8, 7, admitted_at=10.1) == older
    assert history.select(1.8, 7, input_index=4) == older
    assert history.select(1.8, 7) == latest
    assert history.select(2.1, 8) is None and history.select(2.1, 7) is None
    assert history.select(4.0, 8) == boundary and history.select(4.001, 8) is None
    assert older.columns(orientation=1) == dict(retD_c_p1=4, retD_c_p2=3, retD_r_p1=8, retD_r_p2=-2)


def test_ret_d_cannot_use_an_output_received_after_row_admission() -> None:
    history = RetDHistory()
    result = RetDResult(4, 1.0, 7, 1.276, (3., 4., -2., 8.), completed_at=10., available_at=10.2)
    history.results.append(result)
    assert history.select(1.4, 7, admitted_at=10.1) is None
    assert history.select(1.4, 7, admitted_at=10.2) == result


def test_ret_d_computes_even_on_nonfight_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    from src.phase_j import live_counter_retd

    class Engine:
        def __init__(self) -> None:
            state = SimpleNamespace(sl_snap={'available_at': 0.}, sides=[SimpleNamespace(board=None)] * 2)
            self.engine = SimpleNamespace(projection=lambda: {'rate': 70}, state=state)

        def observe(self, packet: dict) -> SimpleNamespace:
            calls.append(packet['t'])
            for side in self.engine.state.sides:
                side.board = packet.get('board')
            return SimpleNamespace(fight=False)

        def close(self) -> None:
            calls.append('closed')

    def compute_retr(engine: object, value: dict, counter_x2d: bool = False) -> tuple[dict, list[str]]:
        assert counter_x2d and value['rate'] == 70
        return dict(zip(RETD_COLUMNS, (3., 4., 5., 6.))), ['ama', 'ama']

    monkeypatch.setattr(live_counter_retd, 'create_engine', lambda settings, epoch: Engine())
    monkeypatch.setattr(retr, 'compute_retr', compute_retr)
    worker = RetDComputer({})
    try:
        missing = worker.calculate(dict(t=0., game=2), epoch=1, index=0)
        assert all(math.isnan(value) for value in missing.values) and worker.error is None
        for index, t in enumerate((1., 1.1)):
            value = worker.calculate(dict(t=t, game=2, board=[0]), epoch=1, index=index+1)
            assert value.index == index+1 and value.values == (3., 4., 5., 6.)
    finally:
        worker.close()
    assert calls == [0., 1., 1.1, 'closed']


@pytest.mark.parametrize('model_columns', [(), ('fc_net_p1', 'retD_c_p1')])
def test_x2d_live_rows_only_use_declared_columns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                            model_columns: tuple[str, ...]) -> None:
    monkeypatch.setenv('PUYO_COUNTER_X2D_COLS', '1')
    predicted = []
    candidate = model(predicted)
    candidate.static = candidate.exchange = SimpleNamespace(columns=model_columns)
    worker = Worker(extra(retD_c_p1=999))
    worker.retd_available = lambda row: RetDResult(7, 2.5, 2, 2.776, (3., 4., 21., 5.))
    owner = Live24h(tmp_path, candidate, {}, lambda _: worker, use_ama=True,
                   temperature_enabled=False, counter_fire_shift_enabled=False, midgame_board_layer_enabled=False)
    row = ledger((10, 20), (0, 0), (1, 0), (12, 0), (0, 6))
    try:
        assert owner.predict(dict(result(), row=row)) == .8
        assert set(predicted[-1]).intersection(X2D_COLUMNS) == set(model_columns)
    finally:
        owner.close()
    audit = [json.loads(line) for line in (tmp_path / 'live_24h.jsonl').read_text(encoding='utf-8').splitlines()]
    learning = next(item['learning'] for item in audit if item['kind'] == 'prediction')
    assert set(X2D_COLUMNS).issubset(learning)
    assert (learning['fc_net_p1'], learning['retD_c_p1']) == (-18, 3)
    assert tuple(name for name in learning if name in X2D_COLUMNS) == X2D_COLUMNS

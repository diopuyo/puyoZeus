"""配信の勝率が段の変わり目と終了行で指示どおりに変わることを確認する。"""
import math

import pytest

from src.b3_display_shqs import SHqS, step_key
from src.b3_eval_adapter import MAX_HOLD_SEC
from src.b3_live_display import B3Display


def chain(step: float, active: int, next_step: float = 0, next_active: int = 0) -> dict:
    return dict(chain_n_steps_p1=step, chain_active_p1=active,
                chain_n_steps_p2=next_step, chain_active_p2=next_active)


def test_shqs_observes_both_sides_and_keeps_the_row_ema() -> None:
    display = B3Display(shqs_enabled=True)
    display.boundary(1)
    rows = [chain(0, 0), chain(1, 1), chain(1, 1), chain(1, 1, 1, 1),
            chain(1, 0, 1, 1), chain(0, 0)]
    values = [.25, .75, .125, .625, .5, .75]
    expected = [.25, .75, .75, .625, .5, .6171875]
    for index, (row, q, want) in enumerate(zip(rows, values, expected)):
        t = index / 4
        display.prediction(q, int(row['chain_active_p1']), t, row=row)
        assert display.update(t)[1] == want
        assert display.raw == q
        assert display.update(t + .125)[1] == want
    display.boundary(2)
    display.prediction(.125, 1, 2., row=chain(1, 1))
    assert display.update(2.)[1] == .125


def test_shqs_revises_a_row_without_advancing_ema() -> None:
    display = B3Display(shqs_enabled=True)
    display.prediction(.5, 0, 0., row=chain(0, 0))
    display.prediction(.75, 1, .25, row=chain(1, 1))
    assert display.update(.25)[1] == .75
    display.probability = .25
    assert display.update(.375)[1] == .25
    display.prediction(.5, 0, .5, row=chain(0, 0))
    assert display.update(.5)[1] == .4375


def test_shqs_skips_missing_rows_within_a_game() -> None:
    display = B3Display(shqs_enabled=True)
    row = chain(1, 1)
    display.prediction(.75, 1, 0., row=row)
    assert display.update(MAX_HOLD_SEC + 1)[1] == .5
    display.prediction(.25, 1, MAX_HOLD_SEC + 2, row=row)
    assert display.update(MAX_HOLD_SEC + 2)[1] == .75


def test_shqs_keeps_missing_step_and_accepts_certain_outcome() -> None:
    smooth = SHqS()
    assert smooth.push(.5, step_key(chain(math.nan, 1))) == .5
    assert smooth.push(.125, step_key(chain(math.nan, 1))) == .5
    display = B3Display(shqs_enabled=True)
    display.prediction(.75, 1, 0., row=chain(1, 1))
    display.update(0.)
    assert display.update(.25, death_source='confirmed_death', death_probability=0.)[1] == 0.


def test_shqs_uses_the_opt_in_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('PUYO_DISPLAY_SHQS', raising=False)
    assert B3Display().shqs is None
    monkeypatch.setenv('PUYO_DISPLAY_SHQS', '1')
    assert B3Display().shqs is not None

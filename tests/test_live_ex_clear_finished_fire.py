"""両側 STABLE を取り逃した時の発火鍵と、撃ち合い途中の対照。"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.phase_j.live_ex_origin import ScopedExEngine
from src.phase_j.live_ex_stable_key import ENV_CLEAR_FINISHED_FIRE, StableKeyExEngine

OLD_FIRE, END, NEW_FIRE, NOW = 84.449, 85.950, 86.389, 86.451


def make_engine(end: float | None) -> StableKeyExEngine:
    engine = object.__new__(StableKeyExEngine)
    engine.state = SimpleNamespace(game_idx=1, t=NOW)
    engine.fight = OLD_FIRE
    engine.chains = [dict(started=OLD_FIRE, signature=(OLD_FIRE, 1, 240)), None]
    boundary = None if end is None else SimpleNamespace(t=end)
    engine.retr_fire = SimpleNamespace(sides=[SimpleNamespace(boundary=boundary),
                                             SimpleNamespace(boundary=None)])
    engine._origin_values = SimpleNamespace(game=1)
    return engine


def raw_notice(trigger: float) -> dict:
    return dict(state=dict(state='CHAIN'),
                chain_event=dict(namespace=dict(trigger_sec=trigger, chain_count=1, total_score=240)))


def test_clear_finished_exchange_without_both_stable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_CLEAR_FINISHED_FIRE, '1')
    engine = make_engine(END)
    raw = [raw_notice(OLD_FIRE), raw_notice(NEW_FIRE)]
    with patch.object(ScopedExEngine, '_chains') as relay:
        engine._chains(NOW, raw)
        assert engine.chains == [None, None]
        assert engine.fight is None
        assert engine._origin_values is None
        assert relay.call_args.args[1] == [dict(raw[0], chain_event=None), raw[1]]
        assert raw[0]['chain_event']['namespace']['trigger_sec'] == OLD_FIRE
        engine._chains(NOW, raw)
        assert relay.call_args.args[1][0]['chain_event'] is None
        engine.state.game_idx = 2
        engine._chains(NOW, raw)
        assert relay.call_args.args[1] == raw


@pytest.mark.parametrize(('end', 'new_fire', 'enabled'), [
    (END, NEW_FIRE, False), (None, NEW_FIRE, True),
    (NOW + 0.1, NEW_FIRE, True), (END, END - 0.1, True), (END, NOW + 0.1, True),
])
def test_keep_exchange_without_a_new_fire_after_observed_end(
    monkeypatch: pytest.MonkeyPatch, end: float | None, new_fire: float, enabled: bool,
) -> None:
    monkeypatch.setenv(ENV_CLEAR_FINISHED_FIRE, str(int(enabled)))
    engine = make_engine(end)
    raw = [raw_notice(OLD_FIRE), raw_notice(new_fire)]
    with patch.object(ScopedExEngine, '_chains') as relay:
        engine._chains(NOW, raw)
        assert engine.fight == OLD_FIRE
        assert engine.chains[0]['started'] == OLD_FIRE
        assert relay.call_args.args[1] == raw

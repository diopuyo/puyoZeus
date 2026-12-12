"""観測用の連鎖を保ち、発火基点を値の計算にだけ渡す。"""
from __future__ import annotations

from contextlib import contextmanager
from copy import copy, deepcopy
import os
from typing import Iterator

from ._live_ex_frozen.src import dl1k_retr_origin, dl1k_retr_tsumo, prefire_chain_identity
from ._live_ex_frozen.src.dl1k_engine import ExEngine, retr_enabled
from ._live_ex_frozen.src.prefire_physics_v49c import PhysicsV49C

ENV = 'PUYO_RETR_FIRE_ORIGIN_SCOPED'
VALUE_FIELDS = ('started', 'generated_at_fire', 'carry_at_fire', 'retr_origin',
                'finished', 'physical_end_sec')


def enabled() -> bool:
    return os.environ.get(ENV) == '1' and os.environ.get(dl1k_retr_origin.ENV) == '1'


class _OriginValues:
    """凍結版と同じ計算入力を、実際の観測から独立して覚える。"""

    def __init__(self, engine: ExEngine) -> None:
        self.game = engine.state.game_idx
        self.chains: list[dict | None] = [None for _ in engine.chains]
        self.observed = list(self.chains)
        self.live_chains = engine.chains
        self.split = False

    def remember(self, engine: ExEngine) -> None:
        self.state, self.ledger_history, self.retr_fire = engine.state, engine.ledger_history, engine.retr_fire
        if not any(engine.chains):
            self.split = False
        if not self.split:
            self.chains = [self.updated(i, chain) for i, chain in enumerate(engine.chains)]
        self.observed, self.live_chains = list(engine.chains), engine.chains
        dl1k_retr_origin.observe(self)

    def updated(self, side: int, chain: dict | None) -> dict | None:
        if chain is None:
            return None
        values, prior = dict(chain), self.chains[side]
        if chain is self.observed[side] and prior is not None:
            # 予測が消えたコマでも、凍結版と同じ連鎖の間は計算用の値を引き継ぐ。
            for field in VALUE_FIELDS:
                if field in prior:
                    values[field] = prior[field]
                else:
                    values.pop(field, None)
        return values


class ScopedExEngine(ExEngine):
    track_fire_always = False

    def step(self, t: float, game: int, raw: list[dict]) -> None:
        if not self.track_fire_always and not enabled():
            super().step(t, game, raw)
            return
        self.observe(t, game, raw)
        if self.track_fire_always or retr_enabled():
            from ._live_ex_frozen.src.dl1k_retr import fire_tracker
            if not hasattr(self, 'retr_fire'):
                self.retr_fire = fire_tracker(self.native)
            self.retr_fire.observe(t, game, raw)
            if enabled():
                values = self._current_origin_values()
                if values is None:
                    self._origin_values = values = _OriginValues(self)
                values.remember(self)
            else:
                dl1k_retr_origin.observe(self)
            dl1k_retr_tsumo.observe(self, raw)

    def _current_origin_values(self) -> _OriginValues | None:
        values = getattr(self, '_origin_values', None)
        return values if values is not None and values.game == self.state.game_idx and enabled() else None

    def _finish_chain(self, side: int, stamp: float, source: dict) -> None:
        super()._finish_chain(side, stamp, source)
        values = self._current_origin_values()
        if values is not None and source['state']['state'] == 'STABLE':
            # 片側だけ完走が違っても fight は同じ場合がある。射影には従来の完走を渡す。
            PhysicsV49C._finish_chain(values, side, stamp, source)

    def _chains(self, stamp: float, raw: list[dict]) -> None:
        values = self._current_origin_values()
        if values is not None and self._has_notification(raw):
            # 再通知の同一性は finished を読む。判定が分かれ得る間だけ、計算側も通知を進める。
            if not values.split and prefire_chain_identity.enabled() and any(
                    held and live and held['finished'] != live['finished']
                    for held, live in zip(values.chains, self.chains)):
                values.chains = deepcopy(values.chains)
                values.split = True
            if values.split:
                view = copy(self)
                view.chains = values.chains
                ExEngine._chains(view, stamp, raw)
        super()._chains(stamp, raw)

    @staticmethod
    def _has_notification(raw: list[dict]) -> bool:
        return any(row.get('chain_event') and row['state']['state'] == 'CHAIN' for row in raw)


@contextmanager
def value_chain_scope(engine: ExEngine) -> Iterator[None]:
    """射影から探索まで計算用の写しを渡し、例外時も観測用の連鎖へ戻す。"""
    values = getattr(engine, '_origin_values', None)
    if values is None or values.live_chains is not engine.chains or not enabled():
        yield
        return
    original = engine.chains
    engine.chains = [None if chain is None else dict(chain) for chain in values.chains]
    try:
        yield
    finally:
        engine.chains = original

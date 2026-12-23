"""共通の連鎖予測の番号を鍵と事象の判定に使う配信側アダプタ。"""
from __future__ import annotations

from os import environ

from src.production_config import LIVE_EX_CLEAR_FINISHED_FIRE_DEFAULT

from ._live_ex_frozen.src.dl1k_engine import Probe
from ._live_ex_frozen.src.prefire_chain_identity import normalize
from .live_ex_origin import ScopedExEngine

ENV_CLEAR_FINISHED_FIRE = 'PUYO_LIVE_EX_CLEAR_FINISHED_FIRE'
NO_END = float('-inf')


class StableKeyExEngine(ScopedExEngine):
    """値の計算を変えず、予測がある側だけ識別子を置き換える。"""

    # retR 計算の有効無効にかかわらず、鍵用の予測を両プロセスで進める。
    track_fire_always = True

    def _chains(self, stamp: float, raw: list[dict]) -> None:
        if environ.get(ENV_CLEAR_FINISHED_FIRE, str(int(LIVE_EX_CLEAR_FINISHED_FIRE_DEFAULT))) != '1':
            super()._chains(stamp, raw)
            return
        fresh = self._without_finished_notifications(raw)
        ends = self._finished_exchange(stamp, fresh)
        if ends is not None:
            self._finished_fire_ends = tuple(max(p, n) for p, n in zip(self._fire_ends(), ends, strict=True))
            self._finished_fire_game = self.state.game_idx
            self.fight, self.chains, self.last_key = None, [None for _ in raw], None
            self.pending_since = None
            self._origin_values = None
            fresh = self._without_finished_notifications(fresh)
        super()._chains(stamp, fresh)

    def _fire_ends(self) -> tuple[float, ...]:
        if getattr(self, '_finished_fire_game', None) == self.state.game_idx:
            return self._finished_fire_ends
        return tuple(NO_END for _ in self.chains)

    def _without_finished_notifications(self, raw: list[dict]) -> list[dict]:
        fresh = []
        for source, end in zip(raw, self._fire_ends(), strict=True):
            event = source.get('chain_event')
            if event is not None and event['namespace']['trigger_sec'] < end:
                source = dict(source, chain_event=None)
            fresh.append(source)
        return fresh

    def _finished_exchange(self, stamp: float, raw: list[dict]) -> tuple[float, ...] | None:
        """終了を確認した連鎖のあとに別の発火を見た時、前の撃ち合いを閉じる。"""
        tracker = getattr(self, 'retr_fire', None)
        sides = getattr(tracker, 'sides', ())
        if not any(self.chains) or not sides:
            return None
        ends = []
        for chain, side in zip(self.chains, sides, strict=True):
            if chain is None:
                ends.append(NO_END)
                continue
            boundary = side.boundary
            if chain.get('external') or boundary is None or not chain['started'] < boundary.t <= stamp:
                return None
            ends.append(boundary.t)
        new = []
        for chain, source, end in zip(self.chains, raw, ends, strict=True):
            notice = source.get('chain_event')
            if notice is None or source['state']['state'] != 'CHAIN':
                continue
            trigger = normalize(chain, notice['namespace'], stamp, source)['trigger_sec']
            if trigger > end:
                new.append(trigger)
        if new and max(ends) < min(new) and max(new) <= stamp:
            return tuple(ends)
        return None

    def probe(self) -> Probe:
        original = super().probe()
        tracker = getattr(self, 'retr_fire', None)
        if tracker is None or not hasattr(tracker, 'current'):
            return original
        ids = list(original.key[2])
        for side in range(len(ids)):
            forecast = tracker.current(side, self.state.t)
            if forecast is not None and forecast.has_prediction:
                ids[side] = forecast.chain_id
        return Probe(original.fight, (*original.key[:2], tuple(ids)))

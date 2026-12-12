"""連鎖中は段が変わる行の勝率を保持し、終了行から通常の行 EMA に戻す。"""
from __future__ import annotations

import math
from collections.abc import Mapping

from src.exchange_display_smoothing import FAST_EMA_ALPHA

ACTIVE_COLUMNS = ('chain_active_p1', 'chain_active_p2')
STEP_COLUMNS = ('chain_n_steps_p1', 'chain_n_steps_p2', *ACTIVE_COLUMNS)
MISSING_STEP = -1.0
Step = tuple[float, ...]


def step_key(row: Mapping[str, float | None]) -> Step:
    values = (row.get(name) for name in STEP_COLUMNS)
    return tuple(MISSING_STEP if val is None or math.isnan(val) else float(val) for val in values)


class SHqS:
    """EMA は連鎖中も毎行進め、同じ行の推論が更新されたらその一行を置換する。"""

    def __init__(self) -> None:
        self.key: Step = ()
        self.ema: float | None = None
        self.raw: float | None = None
        self.shown = 0.5
        self.previous: tuple[Step, float | None, float] = (self.key, self.ema, self.shown)

    def push(self, probability: float, key: Step) -> float:
        self.previous = (self.key, self.ema, self.shown)
        self.key = key
        return self._step(probability)

    def revise(self, probability: float) -> float:
        if not self.key:
            return probability
        return self.shown if probability == self.raw else self._step(probability)

    def _step(self, probability: float) -> float:
        old_key, old_ema, old_shown = self.previous
        self.raw = probability
        self.ema = probability if old_ema is None else old_ema + FAST_EMA_ALPHA * (probability - old_ema)
        active = any(value > 0 for value in self.key[-len(ACTIVE_COLUMNS):])
        if not active or old_ema is None:
            self.shown = self.ema
        else:
            self.shown = probability if self.key != old_key else old_shown
        return self.shown

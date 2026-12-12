"""発火前の台帳を基準にした連鎖の残りと、見えている組での返し。"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

SIDES = ('p1', 'p2')
FC_STEMS = ('fc_rem', 'fc_net', 'fc_pending')
RETD_STEMS = ('retD_c', 'retD_r')
FC_COLUMNS = tuple(f'{stem}_{side}' for stem in FC_STEMS for side in SIDES)
RETD_COLUMNS = tuple(f'{stem}_{side}' for stem in RETD_STEMS for side in SIDES)
X2D_COLUMNS = FC_COLUMNS + RETD_COLUMNS
VISIBLE_HANDS = 3
RETD_CAPTURE_SEC = .076
RETD_DELAY_SEC = .2
RETD_COMPUTE_SCALE = 1.75
RETD_FRESH_SEC = 2.0
MS_PER_SEC = 1000.0
RETD_MISSING = dict.fromkeys(RETD_COLUMNS, math.nan)


def number(value: float | None) -> float:
    return math.nan if value is None else float(value)


def generated(row: Mapping[str, float | None], side: str) -> float:
    inflight = number(row.get(f'sl_inflight_{side}'))
    return number(row.get(f'sl_generated_{side}')) + (0.0 if math.isnan(inflight) else inflight)


class CounterForecast:
    """各側が連鎖を始める直前の生成量を、試合内の直前の行から取る。"""

    def __init__(self) -> None:
        self.previous: dict[str, float] = {}
        self.base: dict[str, float] = {}

    def observe(self, row: Mapping[str, float | None]) -> None:
        for side in SIDES:
            total = generated(row, side)
            if number(row.get(f'chain_active_{side}')) > 0:
                self.base.setdefault(side, self.previous.get(side, total))
            else:
                self.base.pop(side, None)
            self.previous[side] = total

    def values(self, row: Mapping[str, float | None]) -> dict[str, float]:
        rem = {}
        for side in SIDES:
            remaining = 0.0
            if number(row.get(f'chain_active_{side}')) > 0:
                total = generated(row, side)
                observed = total - self.base.get(side, total)
                predicted = number(row.get(f'chain_pred_ojama_{side}'))
                remaining = max(predicted - observed, 0.0) if (
                    math.isfinite(predicted) and math.isfinite(observed)) else math.nan
            rem[side] = remaining
        out = {}
        for side, other in (('p1', 'p2'), ('p2', 'p1')):
            net = (number(row.get(f'net_pending_{side}')) - number(row.get(f'net_pending_{other}'))
                   + rem[other] - rem[side])
            out[f'fc_rem_{side}'] = rem[side]
            out[f'fc_net_{side}'] = net
            out[f'fc_pending_{side}'] = max(net, 0.0) if math.isfinite(net) else math.nan
        return {name: out[name] for name in FC_COLUMNS}


def visible_return(reason: str, capacity: float, remainder: float, hands: int,
                   cummax: Sequence[int] | None, rate: int) -> tuple[float, float]:
    """retR が得た累積最大得点から、先頭 3 組までの返しを求める。"""
    if reason in ('board_chain', 'h0', 'carry'):
        return capacity, remainder
    if (reason == 'ama' and cummax is not None and hands > 0 and
            math.isfinite(capacity) and math.isfinite(remainder)):
        visible = float(int(cummax[min(hands, VISIBLE_HANDS) - 1]) // rate)
        return visible, (remainder + capacity) - visible
    return math.nan, math.nan


def retd_publish_time(input_t: float, duration_ms: float) -> float:
    captured = input_t + RETD_CAPTURE_SEC
    return max(captured + RETD_DELAY_SEC, captured + RETD_COMPUTE_SCALE * duration_ms / MS_PER_SEC)


@dataclass(frozen=True, slots=True)
class RetDResult:
    index: int
    input_t: float
    game: int
    eligible_t: float
    values: tuple[float, ...]
    completed_at: float = -math.inf
    available_at: float = -math.inf

    def columns(self, orientation: int = 0) -> dict[str, float]:
        values = self.values if orientation == 0 else (self.values[1], self.values[0], self.values[3], self.values[2])
        return dict(zip(RETD_COLUMNS, values))


class RetDHistory:
    """入力順に受け取り、試合内の公開済みの最新結果を選ぶ。"""

    def __init__(self) -> None:
        self.results: deque[RetDResult] = deque()

    def prune(self, oldest_row_t: float) -> None:
        while self.results and self.results[0].input_t < oldest_row_t - RETD_FRESH_SEC:
            self.results.popleft()

    def select(self, t: float, game: int, input_index: int | None = None,
               admitted_at: float = math.inf) -> RetDResult | None:
        for result in reversed(self.results):
            if result.input_t > t or (input_index is not None and result.index > input_index):
                continue
            if result.game != game or result.input_t < t - RETD_FRESH_SEC:
                break
            if result.eligible_t <= t and max(result.completed_at, result.available_at) <= admitted_at:
                return result
        return None

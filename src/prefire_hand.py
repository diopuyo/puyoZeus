"""観測済みの組だけを使い、手ごとに撃てる量を求める。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite, nan
from numbers import Integral
from typing import Sequence

import numpy as np

from src import puyo_core_bridge
from src.scoring import compute_effective_rate

_COLORS = (1, 2, 3, 4, 5)
_MAX_COLORS = 4
_PAIR_SIZE = 2
_LEAN_SIZE = 2 * _PAIR_SIZE
_HAND_LIMIT = 3
_NO_FIRE = _HAND_LIMIT + 1
_MIN_CHAIN = 2
_MAX_AGE_SEC = 15.0
# ms に丸めた lean の記録時刻とコマ時刻の差を吸収する。
LEAN_TOL = 1e-3
_BEAM_WIDTH = 16
_CACHE_SIZE = 4096

HAND_COLUMNS = (
    "h_oj1", "h_oj2", "h_oj3", "h_ch1", "h_ch2", "h_ch3",
    "h_net1", "h_net2", "h_net3", "h_known", "h_kfire", "h_ksuff", "h_age",
)
MISSING_HAND = (nan,) * len(HAND_COLUMNS)


@dataclass(frozen=True, slots=True)
class HandInput:
    board: np.ndarray | None
    board_game: int | None
    queue: tuple[int, ...]
    queue_game: int | None
    queue_t: float
    screen: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class HandFeatures:
    columns: tuple[float, ...] = MISSING_HAND
    rate: int | None = None
    scores: tuple[float, ...] | None = None
    chains: tuple[int, ...] | None = None


def screen_pairs(next_pair: Sequence[int] | None,
                 dnext_pair: Sequence[int] | None) -> tuple[int, ...]:
    """組の両方が読めたコマだけを採用する。"""
    if (next_pair is None or dnext_pair is None
            or len(next_pair) != _PAIR_SIZE or len(dnext_pair) != _PAIR_SIZE):
        return ()
    queue = (*next_pair, *dnext_pair)
    return tuple(map(int, queue)) if _valid_lean(queue) else ()


def _valid_lean(queue: tuple[int, ...]) -> bool:
    return len(queue) == _LEAN_SIZE and all(isinstance(c, Integral) and c in _COLORS for c in queue)


def _with_next2(queue: tuple[int, ...], screen: tuple[int, ...]) -> tuple[int, ...]:
    if not screen:
        return queue
    hand, next_ = sorted(queue[:_PAIR_SIZE]), sorted(queue[_PAIR_SIZE:])
    visible, next2 = sorted(screen[:_PAIR_SIZE]), screen[_PAIR_SIZE:]
    if visible == next_ and (hand != next_ or sorted(next2) != next_):
        return queue + next2
    return queue


@lru_cache(maxsize=_CACHE_SIZE)
def _search(board: tuple[int, ...], queue: tuple[int, ...],
            hands: int) -> tuple[tuple[float, ...], tuple[int, ...]] | None:
    seen = set(queue)
    seen.update(int(c) for c in board if c in _COLORS)
    if len(seen) > _MAX_COLORS:
        return None
    native = puyo_core_bridge._native
    scores, chains, *_ = native.b3_search_py(
        list(board), list(queue), list(_COLORS), hands, _BEAM_WIDTH, False, 0, [],
    )
    return tuple(scores), tuple(chains)


def compute_hand_features(board: np.ndarray, queue: tuple[int, ...], age: float,
                          elapsed: float | None, pending: float) -> HandFeatures:
    """入力を固定し、探索の得点と連鎖数から13列を得る。"""
    hands = len(queue) // _PAIR_SIZE
    elapsed = 0.0 if elapsed is None or not isfinite(elapsed) else max(elapsed, 0.0)
    rate = compute_effective_rate(elapsed, from_first_move=True)
    board_flat = tuple(np.asarray(board, dtype=np.int8).ravel().tolist())
    found = _search(board_flat, queue, hands)
    if found is None:
        missing = (nan,) * (3 * _HAND_LIMIT)
        return HandFeatures((*missing, float(hands), nan, nan, age), rate)
    scores, chains = found
    ojama = tuple(float(score // rate) for score in scores)
    net = tuple(value - pending for value in ojama)
    steps = tuple(i for i, chain in enumerate(chains, 1) if chain >= _MIN_CHAIN)
    fire = next(iter(steps), _NO_FIRE)
    enough = next((i for i in steps if ojama[i - 1] >= pending), _NO_FIRE)
    pad = (nan,) * (_HAND_LIMIT - hands)
    columns = (*ojama, *pad, *map(float, chains), *pad, *net, *pad,
               float(hands), float(fire), float(enough), age)
    return HandFeatures(columns, rate, scores, chains)


def hand_features_at(observation: HandInput, t: float, game: int,
                     elapsed: float | None, pending: float) -> HandFeatures:
    if not observation.queue_t <= t + LEAN_TOL or observation.queue_game != game:
        return HandFeatures()
    age = t - observation.queue_t
    if age > _MAX_AGE_SEC or not _valid_lean(observation.queue):
        return HandFeatures()
    if observation.board is None or observation.board_game != game:
        return HandFeatures()
    queue = _with_next2(observation.queue, observation.screen)
    return compute_hand_features(observation.board, queue, age, elapsed, pending)

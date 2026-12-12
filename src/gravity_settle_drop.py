"""コマ落ち後の連鎖終了で、同じ着地盤面が続く時間を確かめる。"""
from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
import os
from typing import Iterator

import numpy as np

from src.board import Board, COLOR_UNKNOWN
from src.board_state_machine import GRAVITY_SETTLE_MIN_FRAMES


ENV = 'PUYO_GRAVITY_SETTLE_ON_DROP'
ORIGINAL_FRAME_RATE = 60
STABLE_SPAN_SEC = GRAVITY_SETTLE_MIN_FRAMES / ORIGINAL_FRAME_RATE
MIN_OBSERVATIONS = 3
CAPTURE_DROPS: ContextVar[int | None] = ContextVar('gravity_settle_capture_drops', default=None)


@contextmanager
def _observe_capture(dropped_before: int) -> Iterator[None]:
    token = CAPTURE_DROPS.set(dropped_before)
    try:
        yield
    finally:
        CAPTURE_DROPS.reset(token)


def capture_scope(dropped_before: int) -> AbstractContextManager[None]:
    if os.environ.get(ENV) != '1':
        return nullcontext()
    return _observe_capture(dropped_before)


@dataclass
class DropSettleEvidence:
    """着地形と色が揃う連続観測だけを数える。"""

    cells: bytes | None = None
    first_at: float = 0.0
    last_at: float = 0.0
    count: int = 0
    saw_drop: bool = False

    def observe(self, board: Board, now: float, dropped_before: int) -> bool:
        grid = board._grid
        filled = grid != 0
        if np.any(grid == COLOR_UNKNOWN) or np.any(filled[:-1] & ~filled[1:]):
            self.cells = None
            return False
        cells = grid.tobytes()
        if cells != self.cells or not 0 < now - self.last_at <= STABLE_SPAN_SEC:
            self.cells, self.first_at, self.last_at = cells, now, now
            self.count, self.saw_drop = 1, False
            return False
        self.last_at = now
        self.count += 1
        self.saw_drop |= dropped_before > 0
        return self.saw_drop and self.count >= MIN_OBSERVATIONS and now - self.first_at >= STABLE_SPAN_SEC

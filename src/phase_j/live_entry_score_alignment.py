"""配信入口で固定枠が欠測した側だけ、繰り返し読める得点位置を探す。"""
from __future__ import annotations

import time
from collections import deque
from typing import Callable

import numpy as np

from src.match_score_alignment import CENTER, CENTER_TOLERANCE, GRID, MIN_MEAN, REQUIRED_SAMPLES, SIDES
from src.score_ocr import ScoreOcr, Side

SEARCH_INTERVAL_SEC = 0.5


class EntryScoreAlignment:
    def __init__(self, ocr: ScoreOcr, clock: Callable[[], float] | None = None) -> None:
        self.ocr = ocr
        self.clock = clock
        self.candidates = {side: [(x + dx, y + dy) for dx, dy in GRID]
                           for side, (x, y) in ocr._region_offsets.items()}
        self.samples: dict[Side, deque[np.ndarray]] = {
            side: deque(maxlen=REQUIRED_SAMPLES) for side in SIDES}
        self.offsets: dict[Side, tuple[int, int]] = {}
        self.misses = dict.fromkeys(SIDES, 0)
        self.next_search = 0.0

    def read(self, image: np.ndarray, side: Side) -> int | None:
        if side not in self.offsets:
            clock = self.clock or time.monotonic
            if clock() < self.next_search:
                return None
            self.next_search = clock() + SEARCH_INTERVAL_SEC
            self._observe(image, side)
        if side not in self.offsets:
            return None
        value, _, _, confs = self.ocr.read_side_detail_at_offset(image, side, *self.offsets[side])
        if value is not None and np.mean(confs) >= MIN_MEAN:
            self.misses[side] = 0
            return value
        self.misses[side] += 1
        if self.misses[side] >= REQUIRED_SAMPLES:
            del self.offsets[side]
            self.samples[side].clear()
            self.misses[side] = 0
        return None

    def _observe(self, image: np.ndarray, side: Side) -> None:
        scores = self.ocr.digit_alignment_scores(image, side, self.candidates[side])
        window = self.samples[side]
        window.append(scores)
        if len(window) < REQUIRED_SAMPLES:
            return
        # 全標本で平均確信度が高く、各コマの最良候補に近い同じ位置だけを採る。
        values = np.stack(window)
        supported = (values >= np.maximum(MIN_MEAN, values.max(axis=1, keepdims=True)
                                          - CENTER_TOLERANCE)).all(axis=0)
        if not supported.any() or supported[CENTER]:
            return
        best = int(np.where(supported, values.mean(axis=0), -np.inf).argmax())
        self.offsets[side] = self.candidates[side][best]

"""配信の表示得点を側ごとに確かめる。両者0と短い式はその場で公開する。"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from src.score_ocr import DIGIT_COUNT, _crop_digit_cell, _crop_score_roi

DROP_PER_FRAME = 2
VOTE_FRAMES = 3
GLYPH_SIZE = (10, 14)
GLYPH_MAX_MEAN_DIFF = 5.0


@dataclass
class Confirmation:
    previous: int | None = None
    consecutive: bool = False

    def update(self, score: int | None, both_zero: bool) -> int | None:
        # 欠測後の孤立した値と後退はもう1コマで確認する。落下中の連続加点は通す。
        prior = self.previous
        if score is None:
            self.consecutive = False
            return None
        near = prior is not None and 0 <= score - prior <= DROP_PER_FRAME
        confirmed = both_zero or near or (self.consecutive and prior is not None and score >= prior)
        self.previous = score
        self.consecutive = confirmed
        return score if confirmed else None


@dataclass
class DigitVote:
    samples: deque = field(default_factory=lambda: deque(maxlen=VOTE_FRAMES))
    image: np.ndarray | None = None

    def read(self, image: np.ndarray, digit: int, confidence: float) -> int:
        if self.image is None or cv2.norm(self.image, image, cv2.NORM_L1)/image.size > GLYPH_MAX_MEAN_DIFF:
            self.samples.clear()
        self.image = image
        self.samples.append((digit, confidence))
        weights = {digit: 0.0}
        for label, weight in self.samples:
            weights[label] = weights.get(label, 0.0) + weight
        return max(weights, key=weights.get)


class DisplayReadings:
    def __init__(self) -> None:
        self.confirm = [Confirmation(), Confirmation()]
        self.votes = [[DigitVote() for _ in range(DIGIT_COUNT)] for _ in self.confirm]
        self.frame: int | None = None
        self.epoch: int | None = None


def voted(state: DisplayReadings, ocr: Any, image: np.ndarray, side: int, score: int | None) -> int | None:
    name = ("1P", "2P")[side]
    if score is None or ocr is None:
        state.votes[side] = [DigitVote() for _ in range(DIGIT_COUNT)]
        return score
    align = getattr(ocr, "_auto_align", None)
    roi = (align.roi(ocr, image, name) if align is not None
           else _crop_score_roi(image, name, ocr._region_offsets[name]))
    if roi is None or not roi.size:
        return score
    actual, _, digits, weights = ocr.read_side_detail(image, name)
    if actual != score or any(d is None for d in digits):
        state.votes[side] = [DigitVote() for _ in range(DIGIT_COUNT)]
        return score
    total = 0
    for index, (digit, weight) in enumerate(zip(digits, weights)):
        cell = _crop_digit_cell(roi, index, name)
        small = cv2.resize(cell, GLYPH_SIZE, interpolation=cv2.INTER_AREA)
        total = 10*total + state.votes[side][index].read(small, digit, weight)
    return total


def update(pipe: Any, frame: Any, pair: tuple, confirm: bool, vote: bool) -> tuple:
    if not getattr(pipe, "publishing_ready", True):
        return pair
    epoch = getattr(pipe, "epoch", None)
    state = getattr(pipe, "_score_display_readings", None)
    if state is None or state.epoch != epoch or state.frame != frame.index-1:
        state = pipe._score_display_readings = DisplayReadings()
    state.frame, state.epoch = frame.index, epoch
    if vote:
        owner = getattr(pipe, "pipe", pipe)
        ocr = getattr(owner, "_score_ocr", None)
        pair = tuple(voted(state, ocr, frame.image, i, s) for i, s in enumerate(pair))
    if confirm:
        pair = tuple(c.update(s, pair == (0, 0)) for c, s in zip(state.confirm, pair))
    return pair

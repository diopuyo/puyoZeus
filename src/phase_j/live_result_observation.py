"""勝利文字の前景・周辺背景と、終了の初出・確定・消失を映像秒で記録する試作。"""
from __future__ import annotations

from dataclasses import replace
import os
from typing import Any

import cv2
import numpy as np
from src.match_end_pair import PAIR_WINDOW_SEC

REFERENCE_SIZE = (400, 225)
TEXT_X = ((55, 139), (257, 341))
ROI_TOP, ROI_BOTTOM = 60, 113
TEXT_ROWS = slice(16, 39)
WHITE_RGB = (184, 173, 156)
WARM_RED, WARM_RED_GREEN, WARM_GREEN_BLUE = 110, 27, 5
BORDER_RADIUS = 2
BACKGROUND_HEIGHT = 10
TEXT_MIN = 0.09
BACKGROUND_MARGIN = 0.045
MIN_COLORED_COLUMNS = 0.62
INK_ROWS = slice(17, 28)
SHADOW_ROWS = slice(32, 42)
STRONG_INK_COVERAGE = 0.30
STRONG_WORD_WIDTH = 0.90
WORD_PARTS = 4
MIN_INK_PER_PART = 0.16
MIN_INK_DIFFERENCE = 0.09
LOWER_OUTLINE_ROWS = slice(25, 44)
MIN_OUTLINE_RED = 125
MIN_OUTLINE_RED_GREEN = 75
MAX_OUTLINE_GREEN_BLUE = 55
MAX_OUTLINE_GREEN = 150
OUTLINE_RADIUS = 3
MIN_OUTLINE_WIDTH = 0.50
CONFIRM_SECONDS = 0.05
CLEAR_SECONDS = 0.20
FLAGS = ('TRACE', 'FOREGROUND', 'FIRST_CONFIRM', 'DISAPPEAR', 'CHAIN_GUARD')


def winner_text(image: np.ndarray) -> bool:
    """白い文字に接する暖色の縁が盤の横方向に広がるかを、周辺背景と比較する。"""
    h, w = image.shape[:2]
    rw, rh = REFERENCE_SIZE
    for left, right in TEXT_X:
        crop = image[round(ROI_TOP*h/rh):round(ROI_BOTTOM*h/rh), round(left*w/rw):round(right*w/rw)]
        if not crop.size:
            continue
        small = cv2.resize(crop, (right-left, ROI_BOTTOM-ROI_TOP), interpolation=cv2.INTER_AREA)
        blue, green, red = small.astype(np.int16).transpose(2, 0, 1)
        white = (red > WHITE_RGB[0]) & (green > WHITE_RGB[1]) & (blue > WHITE_RGB[2])
        warm = ((red > WARM_RED) & (red-green > WARM_RED_GREEN) &
                (green-blue > WARM_GREEN_BLUE)).astype(np.uint8)
        bordered = white & (cv2.dilate(warm, None, iterations=BORDER_RADIUS) != 0)
        text = bordered[TEXT_ROWS]
        background = max(bordered[:BACKGROUND_HEIGHT].mean(), bordered[-BACKGROUND_HEIGHT:].mean())
        coverage = text.mean()
        width = text.any(axis=0).mean()
        if coverage < TEXT_MIN or coverage-background < BACKGROUND_MARGIN or width < MIN_COLORED_COLUMNS:
            continue
        # 横長の全消し表示・カットインを除く。勝利文字は左右の端にも暖色の縁がある。
        ink = warm[INK_ROWS].reshape(-1,WORD_PARTS,(right-left)//WORD_PARTS).mean(axis=(0,2))
        strong = coverage >= STRONG_INK_COVERAGE and width >= STRONG_WORD_WIDTH
        if ink.min() < MIN_INK_PER_PART or (not strong and ink.mean()-warm[SHADOW_ROWS].mean() < MIN_INK_DIFFERENCE):
            continue
        # 「やった！」の白文字の下には朱色の縁が文字列を横断する。
        red_ink = ((red > MIN_OUTLINE_RED) & (red-green > MIN_OUTLINE_RED_GREEN) &
                   (green-blue < MAX_OUTLINE_GREEN_BLUE) & (green < MAX_OUTLINE_GREEN))
        near_white = cv2.dilate(white.astype(np.uint8), None, iterations=OUTLINE_RADIUS) != 0
        outline = (red_ink & near_white)[LOWER_OUTLINE_ROWS]
        if outline.any(axis=0).mean() >= MIN_OUTLINE_WIDTH:
            return True
    return False


class ResultObservation:
    def __init__(self, flags: frozenset[str]) -> None:
        self.flags = flags
        self.first: float | None = None
        self.confirmed: float | None = None
        self.disappeared: float | None = None
        self.off_since: float | None = None
        self.visual = False
        self.frame_time: float | None = None
        self.hidden: dict[str, float] = {}

    @classmethod
    def configured(cls) -> ResultObservation | None:
        flags = frozenset(k for k in FLAGS if os.environ.get('PUYO_LIVE_RESULT_'+k) == '1')
        return cls(flags) if flags else None

    def update(self, image: np.ndarray, t: float, detector: Any) -> None:
        pair = getattr(detector, 'last_detection', None)
        source = getattr(detector, 'last_detection_t', None)
        seen = bool(getattr(pair, 'detected', False) and source is not None and
                    0 <= t-source <= PAIR_WINDOW_SEC)
        self.visual = 'FOREGROUND' in self.flags and winner_text(image)
        if self.visual:
            seen, source = True, t
        self.observe(t, source if seen else None)

    def observe(self, t: float, source: float | None) -> None:
        if self.frame_time is not None and t < self.frame_time:
            self.__init__(self.flags)
        self.frame_time = t
        if source is not None and self.disappeared is not None and source <= self.disappeared:
            source = None
        if source is not None:
            if self.first is None:
                self.first, self.disappeared = source, None
            self.off_since = None
            if self.confirmed is None and ('FIRST_CONFIRM' not in self.flags or
                                            source-self.first >= CONFIRM_SECONDS):
                self.confirmed = t
            return
        if self.first is None:
            return
        if self.off_since is None:
            self.off_since = t
        if 'DISAPPEAR' not in self.flags or t-self.off_since >= CLEAR_SECONDS:
            self.disappeared = self.off_since
            self.first = self.confirmed = None

    def fields(self) -> dict[str, float | bool | None]:
        return dict(first=self.first, confirmed=self.confirmed, disappeared=self.disappeared,
                    foreground=self.visual)

    def published(self, result: Any) -> Any:
        if 'CHAIN_GUARD' not in self.flags:
            return result
        changed = {}
        for name in ('p1', 'p2'):
            side = getattr(result, name)
            event = side.chain_event
            if event is None:
                continue
            if self.confirmed is not None and self.first is not None and event.trigger_sec >= self.first:
                self.hidden[name] = event.trigger_sec
            if self.hidden.get(name) == event.trigger_sec:
                changed[name] = replace(side, chain_event=None)
        return replace(result, **changed) if changed else result

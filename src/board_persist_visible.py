"""連続した盤の読みを、原画の本体色と白い部分で確かめる。"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import cv2
import numpy as np

from src.board import BOARD_COLS, BOARD_ROWS, COLOR_RED, COLOR_PURPLE, HIDDEN_ROWS, VISIBLE_ROWS
from src.board_visible_guard import (
    GHOST_AREA_MIN, GHOST_AREA_MAX, GHOST_WHITE_MAX, HUES, HUE_MAX, HSV_MAX,
    SATURATION_MIN, VALUE_MIN, WHITE_SATURATION_MAX, WHITE_VALUE_MIN,
)

CELL_GRID = (BOARD_COLS, VISIBLE_ROWS)
_COLOR_AREAS: ContextVar[tuple[Any, dict[tuple[int, int, int, int], BoardColorAreas]] | None] = ContextVar(
    'board_color_areas', default=None,
)


def _by_cell(mask: np.ndarray) -> np.ndarray:
    area = np.zeros((BOARD_ROWS, BOARD_COLS), dtype=np.uint8)
    area[HIDDEN_ROWS:] = cv2.resize(mask, CELL_GRID, interpolation=cv2.INTER_AREA)
    return area


class BoardColorAreas:
    """同じ盤面領域の HSV と、要求された色の面積を一度だけ計算する。"""

    def __init__(self, tile: np.ndarray) -> None:
        self._hsv = cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)
        self._white: np.ndarray | None = None
        self._colors: dict[int, np.ndarray] = {}

    def white(self) -> np.ndarray:
        if self._white is None:
            mask = cv2.inRange(self._hsv, (0, 0, WHITE_VALUE_MIN), (HUE_MAX, WHITE_SATURATION_MAX, HSV_MAX))
            self._white = _by_cell(mask)
        return self._white

    def color(self, color: int) -> np.ndarray:
        if color not in self._colors:
            mask = np.zeros(self._hsv.shape[:2], dtype=np.uint8)
            for low, high in HUES[color]:
                mask |= cv2.inRange(self._hsv, (low, SATURATION_MIN, VALUE_MIN), (high, HSV_MAX, HSV_MAX))
            self._colors[color] = _by_cell(mask)
        return self._colors[color]


@contextmanager
def share_color_areas(frame: Any) -> Iterator[None]:
    """1 コマの認識中だけ盤面領域ごとに結果を共有する。"""
    token = _COLOR_AREAS.set((frame, {}))
    try:
        yield
    finally:
        _COLOR_AREAS.reset(token)


def visible_tile(frame: np.ndarray | None, region: Any) -> np.ndarray | None:
    if frame is None or region is None:
        return None
    x, y = region.x, region.y
    w, h = region.width, region.height
    if x < 0 or y < 0 or w < BOARD_COLS or h < VISIBLE_ROWS:
        return None
    if x + w > frame.shape[1] or y + h > frame.shape[0]:
        return None
    return frame[y:y+h, x:x+w]


def color_areas(frame: np.ndarray | None, region: Any) -> BoardColorAreas | None:
    context = _COLOR_AREAS.get()
    if context is None or context[0] is not frame or region is None:
        tile = visible_tile(frame, region)
        return BoardColorAreas(tile) if tile is not None else None
    memo = context[1]
    key = (region.x, region.y, region.width, region.height)
    if key not in memo:
        tile = visible_tile(frame, region)
        if tile is None:
            return None
        memo[key] = BoardColorAreas(tile)
    return memo[key]


def corroborated(tile: np.ndarray, raw: np.ndarray, colored: np.ndarray, blank: np.ndarray,
                 gray: np.ndarray) -> np.ndarray:
    """色ぷよには本体色と白い目を、空きとおじゃまには彩度の低さを求める。"""
    return corroborated_areas(BoardColorAreas(tile), raw, colored, blank, gray)


def corroborated_areas(areas: BoardColorAreas, raw: np.ndarray, colored: np.ndarray, blank: np.ndarray,
                       gray: np.ndarray) -> np.ndarray:
    color_index = np.clip(raw, COLOR_RED, COLOR_PURPLE)
    face = areas.white() >= HSV_MAX * GHOST_WHITE_MAX
    colored_face = colored & face
    pale = (blank & ~face) | (gray & face)
    result = np.zeros_like(colored_face)
    for color in HUES:
        wanted = colored_face & (color_index == color)
        if wanted.any() or pale.any():
            area = areas.color(color)
            result |= wanted & (area > HSV_MAX * GHOST_AREA_MAX)
            pale &= area < HSV_MAX * GHOST_AREA_MIN
    return result | pale

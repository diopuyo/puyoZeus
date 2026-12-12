"""赤を空・黄と誤認したとき、盤の中に埋まった赤だけを画像から読み直す。"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.board import HIDDEN_ROWS
from src.board_persist_visible import BoardColorAreas, color_areas, visible_tile as visible_tile
from src.board_visible_guard import GHOST_AREA_MAX, GHOST_WHITE_MAX, HSV_MAX

RED, YELLOW, EMPTY, UNKNOWN = 1, 4, 0, 10


def body_mask(tile: np.ndarray) -> np.ndarray:
    """盤の可視部を各マスに分け、赤い本体と白い目の両方が見えるかを返す。"""
    return _body_mask(BoardColorAreas(tile))


def _body_mask(areas: BoardColorAreas) -> np.ndarray:
    return (areas.color(RED) > HSV_MAX * GHOST_AREA_MAX) & (areas.white() >= HSV_MAX * GHOST_WHITE_MAX)


def observe(frame: np.ndarray | None, region: Any) -> np.ndarray | None:
    areas = color_areas(frame, region)
    return _body_mask(areas) if areas is not None else None


def buried(cnn: np.ndarray, raw: np.ndarray, red: np.ndarray) -> np.ndarray:
    """上に別の観測があり、下は床まで埋まっている位置に限る。"""
    occupied = (cnn > EMPTY) & (cnn < UNKNOWN)
    supported = np.logical_and.accumulate((occupied | red)[::-1], axis=0)[::-1]
    take = red & supported & ((cnn == EMPTY) | (cnn == YELLOW)) & ((raw == EMPTY) | (raw == YELLOW))
    take[1:] &= occupied[:-1]
    take[:HIDDEN_ROWS+1] = False
    return np.where(take, RED, cnn)

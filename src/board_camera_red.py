"""DirectShowの色補正で空・黄になった赤を、同じコマの補正前画素で確かめる。"""
from __future__ import annotations

from typing import Any
import numpy as np

from src.board import Board, COLOR_EMPTY, COLOR_RED, COLOR_UNKNOWN, COLOR_YELLOW, DEATH_COL, DEATH_ROW
from src.board_persist_red import observe
from src.patch_classifier import COLOR_TO_CLASS_INDEX


def recover(frame: Any, region: Any, classifier: Any, board: Board, positions: list[tuple[int, int]],
            patches: list[np.ndarray], colors: list[int]) -> list[int]:
    """UI・上端・浮いている組を除外し、既存CNNの採用確率を満たす赤だけを戻す。"""
    original = getattr(frame, 'raw', None)
    cnn = getattr(classifier, '_cnn', None)
    if original is None or cnn is None or not hasattr(classifier, '_ui_mask_flags'):
        return colors
    visible = observe(frame, region)
    if visible is None:
        return colors
    visible[DEATH_ROW, DEATH_COL] = False
    candidates = [i for i, cell in enumerate(positions)
                  if colors[i] in (COLOR_EMPTY, COLOR_YELLOW) and visible[cell]]
    if not candidates:
        return colors
    masked = classifier._ui_mask_flags([patches[i] for i in candidates], [positions[i] for i in candidates])
    indices = [i for i, is_ui in zip(candidates, masked) if not is_ui]
    if not indices:
        return colors
    inputs = []
    for i in indices:
        x1, y1, x2, y2 = region.cell_sample_rect(*positions[i])
        inputs.append(original[y1:y2, x1:x2])
    probabilities = cnn.predict_proba_batch(inputs)
    accepted = [i for i, probs in zip(indices, probabilities)
                if probs[COLOR_TO_CLASS_INDEX[COLOR_RED]] >= classifier._cnn_override_prob
                and probs.argmax() == COLOR_TO_CLASS_INDEX[COLOR_RED]]
    if not accepted:
        return colors
    grid = np.array(board._grid, copy=True)
    for cell, value in zip(positions, colors):
        grid[cell] = value
    for i in accepted:
        grid[positions[i]] = COLOR_RED
    solid = (grid > COLOR_EMPTY) & (grid < COLOR_UNKNOWN)
    grounded = np.logical_and.accumulate(solid[::-1], axis=0)[::-1]
    out = list(colors)
    for i in accepted:
        if grounded[positions[i]]:
            out[i] = COLOR_RED
    return out

"""画面検証と再検証中の連鎖に使う、得点欄の近傍の読取り。"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import numpy as np

from src.formula_plausibility import possible_stages
from src.match_score_alignment import MIN_MEAN, NEIGHBORS
from src.score_ocr import FORMULA_MULT_NCC_MIN, _crop_score_roi, parse_formula_cells

if TYPE_CHECKING:
    from src.score_ocr import ScoreOcr, Side


_MIN_SCORE_AGREEMENT = 2


def _offsets(center: tuple[int, int]) -> tuple[tuple[int, int], ...]:
    x, y = center
    return tuple((x + dx, y + dy) for dx, dy in NEIGHBORS)


def nearby_formula(ocr: ScoreOcr, image: np.ndarray, side: Side,
                   center: tuple[int, int]) -> tuple[int, int] | None:
    """×と両辺が読めて、成立する式が一つに定まった場合に採る。"""
    offsets = _offsets(center)
    batch = getattr(ocr, 'multiply_scores_at_offsets', None)
    if batch is not None:
        multiply = batch(image, side, offsets)
    elif ocr._mult_template_gray is not None:
        rois = (_crop_score_roi(image, side, offset) for offset in offsets)
        multiply = [ocr._match_mult_cell(roi, side) if roi is not None and roi.size else 0. for roi in rois]
    else:
        return None
    terms = set()
    for offset, confidence in zip(offsets, multiply, strict=True):
        if confidence < FORMULA_MULT_NCC_MIN:
            continue
        _, _, labels, confs = ocr.read_side_detail_at_offset(image, side, *offset)
        formula = parse_formula_cells(labels, confs, confidence)
        if formula.valid and possible_stages(formula.left, formula.right):
            terms.add((formula.left, formula.right))
    return next(iter(terms)) if len(terms) == 1 else None


def nearby_score(ocr: ScoreOcr, image: np.ndarray, side: Side, center: tuple[int, int]) -> int | None:
    """近傍の複数位置で、8桁が同じ値に読めるか確認する。"""
    counts = Counter()
    for offset in _offsets(center):
        score, _, _, confs = ocr.read_side_detail_at_offset(image, side, *offset)
        if score is not None and np.mean(confs) >= MIN_MEAN:
            counts[score] += 1
    if len(counts) != 1:
        return None
    score, count = next(iter(counts.items()))
    return score if count >= _MIN_SCORE_AGREEMENT else None

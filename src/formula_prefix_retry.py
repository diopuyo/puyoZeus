"""成立しない短い倍率だけ、同じコマにある上位桁を探す。"""
from collections import Counter
from dataclasses import replace
from typing import Any

import numpy as np

from src.formula_plausibility import possible_stages
from src.score_ocr import DIGIT_COUNT, FormulaReadResult, _crop_digit_cell

MIN_AGREE = 2


def retry_multiplier(ocr: Any, image: np.ndarray, side: str,
                     raw: FormulaReadResult) -> FormulaReadResult:
    if not raw.valid or possible_stages(raw.left, raw.right):
        return raw
    from src.formula_missing_retry import retry_inputs
    rejected = replace(raw, valid=False, left=None, right=None, product=None,
                       reject_reason='multiplier_prefix_unreadable')
    suffix = str(raw.right)
    votes = Counter()
    for roi in retry_inputs(ocr, image, side):
        cells = [_crop_digit_cell(roi, i, side) for i in range(DIGIT_COUNT)]
        labels, confidence = ocr._predict_digit_cells(cells)
        detail = ocr._assemble_digits(labels, confidence)
        result = ocr._parse_formula(cells, detail, ocr._match_mult_cell(roi, side))
        if (result.valid and result.left == raw.left and result.right > raw.right
                and str(result.right).endswith(suffix) and possible_stages(result.left, result.right)):
            votes[result.right] += 1
    if len(votes) == 1:
        multiplier, count = votes.most_common(1)[0]
        if count >= MIN_AGREE:
            return replace(raw, right=multiplier, product=raw.left * multiplier)
    return rejected

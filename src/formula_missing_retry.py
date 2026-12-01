"""部分的な式の読み落としを、既存の照合基準のまま近傍から再読する。"""
from __future__ import annotations

from typing import Any
from collections import OrderedDict
import numpy as np

MIN_RETRY_MULT = 0.4
CONFIRM_FRAMES = 2
REASONS = ('mult', 'left_implausible', 'no_right')
RETRY_CACHE_SIZE = 16


def retry_inputs(ocr: Any, frame: Any, side: str) -> list[np.ndarray]:
    """既存の再読と同じ位置補正で8領域を切り出す。"""
    from src.image_free_digit import FORMULA_RETRY_SHIFTS
    from src.ocr_auto_align import crop_aligned
    align = getattr(ocr,'_auto_align',None)
    dx,dy,scale = align.sides[side].transform if align is not None else (0,0,1.0)
    return [crop_aligned(frame,side,(dx+sx,dy+sy,scale),ocr._region_offsets[side])
            for sx,sy in FORMULA_RETRY_SHIFTS]


def retry_key(ocr: Any, frame: Any, side: str, inputs: list[np.ndarray] | None = None) -> tuple:
    """全画素の完全一致だけを再利用の条件にする。"""
    rois = retry_inputs(ocr,frame,side) if inputs is None else inputs
    return side,tuple((roi.shape,roi.dtype.str,roi.tobytes()) for roi in rois)


def evaluate_inputs(ocr: Any, inputs: list[np.ndarray], side: str, rejected: Any) -> Any:
    """独立した桁をまとめて推論し、既存の式の組み立てと採否をそのまま使う。"""
    from src.image_free_digit import DIGIT_COUNT, FORMULA_MULT_CELL_INDEX, UNKNOWN_LABEL, _crop_digit_cell, digit_features
    from src.score_ocr import FORMULA_MULT_NCC_MIN
    groups = [[_crop_digit_cell(roi,i,side) for i in range(DIGIT_COUNT)] for roi in inputs]
    multiplies = ocr._student['multiply'].predict(
        np.stack([digit_features(group[FORMULA_MULT_CELL_INDEX]) for group in groups]))
    recovered = [ocr._recover_multiply(group[FORMULA_MULT_CELL_INDEX],float(score))
                 for group,score in zip(groups,multiplies)]
    eligible = [(group,score) for group,score in zip(groups,recovered) if not score<FORMULA_MULT_NCC_MIN]
    if not eligible:
        return rejected
    digit_indices = [i for i in range(DIGIT_COUNT) if i!=FORMULA_MULT_CELL_INDEX]
    labels,confidences = ocr._predict_digit_cells([group[i] for group,_ in eligible for i in digit_indices])
    candidates = {}
    for index,(group,multiply) in enumerate(eligible):
        start = index*len(digit_indices)
        digits = np.full(DIGIT_COUNT,UNKNOWN_LABEL,dtype=labels.dtype)
        certainty = np.zeros(DIGIT_COUNT,dtype=confidences.dtype)
        digits[digit_indices] = labels[start:start+len(digit_indices)]
        certainty[digit_indices] = confidences[start:start+len(digit_indices)]
        detail = ocr._assemble_digits(digits,certainty)
        result = ocr._parse_formula(group,detail,multiply)
        if result.valid:
            candidates[(result.left,result.right)] = result
    return next(iter(candidates.values())) if len(candidates)==1 else rejected


def cached_retry(ocr: Any, frame: Any, side: str, rejected: Any) -> Any:
    """画像が完全一致した計算だけ再利用。段履歴と2画像の確認は呼出側で毎回行う。"""
    if not hasattr(ocr,'_region_offsets'):
        return ocr._retry_guarded_formula(frame,side,rejected)
    cache = getattr(ocr,'_missing_formula_retries',None)
    if cache is None:
        cache = ocr._missing_formula_retries = OrderedDict()
    inputs = retry_inputs(ocr,frame,side)
    key = retry_key(ocr,frame,side,inputs)
    if key not in cache:
        result = (evaluate_inputs(ocr,inputs,side,rejected) if hasattr(ocr,'_predict_digit_cells')
                  else ocr._retry_guarded_formula(frame,side,rejected))
        cache[key] = result if result.valid else None
        if len(cache)>RETRY_CACHE_SIZE:
            cache.popitem(last=False)
    else:
        cache.move_to_end(key)
    return cache[key] if cache[key] is not None else rejected


def bind(pipe: Any, frame: Any, stamp: float) -> None:
    """追加の再読にも、認識器と同じ当該画像の段履歴を渡す。"""
    owner = getattr(pipe,'pipe',pipe)
    ocr = getattr(owner,'_score_ocr',None)
    if ocr is not None:
        ocr._formula_missing_context = {side:(frame,getattr(owner,'_formula_accum_'+side.lower(),None),stamp)
                                        for side in ('1P','2P')}


def retry(ocr: Any, frame: Any, side: str, rejected: Any,
          labels: tuple, confidences: tuple) -> Any:
    """一意な式が異なる連続画像で裏付けられた場合だけ追加採用する。"""
    from src.score_ocr import FORMULA_DIGIT_NCC_MIN
    if not hasattr(ocr, '_missing_formula_support'):
        ocr._missing_formula_support = {}
    support = ocr._missing_formula_support
    if rejected.valid:
        support.pop(side, None)
        return guard_current(ocr,frame,side,rejected)
    leading_digit = labels[0] is not None and confidences[0] >= FORMULA_DIGIT_NCC_MIN
    if rejected.reject_reason not in REASONS or rejected.mult_ncc < MIN_RETRY_MULT or leading_digit:
        support.pop(side, None)
        return rejected
    result = cached_retry(ocr, frame, side, rejected)
    result = guard_current(ocr,frame,side,result)
    if not result.valid:
        support.pop(side, None)
        return result
    previous = support.get(side)
    pair = (result.left, result.right)
    count = 1
    if previous is not None and previous[1] == pair:
        count = previous[2] + int(previous[0] is not frame)
    support[side] = (frame, pair, count)
    return result if count >= CONFIRM_FRAMES else rejected


def guard_current(ocr: Any, frame: Any, side: str, result: Any) -> Any:
    """再読で得た初段の後も、通常読みと追加読みで同じ段履歴を使う。"""
    context = getattr(ocr,'_formula_missing_context',{}).get(side)
    if result.valid and context is not None and context[0] is frame:
        from src.formula_plausibility import guard_with_history
        return guard_with_history(result,context[1],context[2])
    return result

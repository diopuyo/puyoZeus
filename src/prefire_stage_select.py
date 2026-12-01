"""読めた式の段と照合する発火盤候補。色や隠し段を補完しない。"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from src.board import Board
from src.chain import ChainSimulator
from src.formula_plausibility import possible_stages
from src.scoring import calculate_step_score

ROWS, COLS = 13, 6
WINDOW_BEFORE_SEC, WINDOW_AFTER_SEC = 1.2, 0.2
MIN_REPEAT = 2
ALLOWED = (0, 1, 2, 3, 4, 5, 9)


@lru_cache(maxsize=512)
def trace(cells: tuple[int, ...]) -> tuple[tuple[int, int, int], ...]:
    """同じ盤の決定的計算を繰り返さない。隠し段の消去規則は既存と同じ。"""
    board = Board.from_list(np.asarray(cells).reshape(ROWS, COLS).tolist())
    result = ChainSimulator(exclude_hidden_row_from_pop=True).simulate(board)
    scores = [calculate_step_score(step) for step in result.steps]
    return tuple((s.erased_count, s.bonus_multiplier, s.score) for s in scores)


def valid_board(board: Any, reject_unstable: bool) -> tuple[int, ...] | None:
    """未知色を別の色へ変換しない。任意の除外は浮遊・落下候補用。"""
    if board is None:
        return None
    array = np.asarray(board)
    if array.shape != (ROWS, COLS) or not np.isin(array, ALLOWED).all():
        return None
    if reject_unstable:
        for column in array.T:
            occupied = np.flatnonzero(column)
            if len(occupied) and np.any(column[occupied[0]:] == 0):
                return None
    return tuple(int(v) for v in array.flat)


def expected(steps: list[dict]) -> list[tuple[int, tuple[int, int, int]]] | None:
    """各式が一つの段に決まるときだけ、その段の三つの値を比較する。"""
    result = []
    for step in steps:
        stages = possible_stages(step['left'], step['right'])
        if len(stages) != 1:
            return None
        result.append((next(iter(stages)), (step['erased'], step['multiplier'], step['product'])))
    return result


def agrees(cells: tuple[int, ...], values: list) -> bool:
    result = trace(cells)
    return all(stage <= len(result) and result[stage-1] == value for stage, value in values)


def select(before: Any, candidates: list[dict], steps: list[dict], trigger: float,
           reject_unstable: bool = False, reject_fall: bool = False) -> dict:
    """同じ発火の有界窓内で実際に読んだ盤だけ選ぶ。無ければ理由つき不明。"""
    values = expected(steps)
    if values is None:
        return dict(board=None, reason='ambiguous_formula_stage')
    if not values:
        return dict(board=None, reason='no_formula')
    original = valid_board(before, False)
    if original is not None and agrees(original, values):
        return dict(board=before, reason='original_stage_match')
    repeats, matching = {}, {}
    for candidate in candidates:
        t = candidate['t']
        if not trigger-WINDOW_BEFORE_SEC <= t <= trigger+WINDOW_AFTER_SEC:
            continue
        if reject_fall and candidate.get('state') == 'OJAMA_FALL':
            continue
        cells = valid_board(candidate['board'], reject_unstable)
        if cells is None:
            continue
        repeats.setdefault(cells, set()).add(t)
        if agrees(cells, values):
            matching[cells] = candidate
    accepted = [v for k,v in matching.items() if not reject_unstable or len(repeats[k]) >= MIN_REPEAT]
    if not accepted:
        return dict(board=None, reason='no_matching_observed_board')
    originals = [v for v in accepted if valid_board(v['board'], False) == original]
    chosen = max(originals or accepted, key=lambda v:v['t'])
    return dict(board=chosen['board'], reason='observed_stage_match', source_t=chosen['t'])

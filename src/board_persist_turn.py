"""持続升を取り込む場合の、予告列による手番と空中の操作組の観測。"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.board_state_machine import BoardState
from src.exchange_tsumo_tape import TsumoTape

if TYPE_CHECKING:
    from src.recognition_pipeline import SideResult

MAX_FRAME_GAP_SEC = 0.15
MAX_FALL_ROWS = 2
# 移動前後で、2個の組だけが変えられる升は最大4升。
MAX_MOVED_CELLS = 4
CellPair = tuple[int, int, int, int]


def airborne_pairs(grid: np.ndarray, colors: tuple[int, int]) -> set[CellPair]:
    """次に操作される2色で、両方の下に空きがある隣接組を探す。"""
    empty_below = np.zeros_like(grid, dtype=bool)
    empty_below[:-1] = np.logical_or.accumulate((grid[1:] == 0)[::-1], axis=0)[::-1]
    first = empty_below & (grid == colors[0])
    second = empty_below & (grid == colors[1])
    pairs = set()
    for dr, dc in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        stop_r, stop_c = grid.shape
        rows = slice(max(0, -dr), min(stop_r, stop_r-dr))
        cols = slice(max(0, -dc), min(stop_c, stop_c-dc))
        other = second[max(0, dr):min(stop_r, stop_r+dr), max(0, dc):min(stop_c, stop_c+dc)]
        for r, c in zip(*np.nonzero(first[rows, cols] & other)):
            r1, c1 = int(r) + rows.start, int(c) + cols.start
            r2, c2 = r1 + dr, c1 + dc
            bottom = ((max(r1, r2), c1),) if dc == 0 else ((r1, c1), (r2, c2))
            if all(y + 1 < stop_r and grid[y + 1, x] == 0 for y, x in bottom):
                pairs.add((r1, c1, dr, dc))
    return pairs


class PersistTurn:
    def __init__(self) -> None:
        self.tape = TsumoTape()
        self.counts = [0, 0]
        self.previous: list[tuple[float, tuple[int, int], set[CellPair], np.ndarray] | None] = [None, None]

    def observe(self, index: int, side: SideResult, time_sec: float) -> BoardState:
        self.tape.observe(index, time_sec, side.next_pair, side.dnext_pair, side.next_slide_motion)
        position = self.tape.counter(index)
        prev = self.previous[index]
        self.previous[index] = None
        if position is None:
            return side.state
        self.counts[index] = max(self.counts[index], position)
        colors = self.tape.sides[index].at(position - 1)
        if (colors is None or side.raw_cnn_board is None or side.chain_event is not None
                or side.state not in (BoardState.STABLE, BoardState.GRAVITY_SETTLE, BoardState.TSUMO_FALL)):
            return side.state
        grid = np.asarray(side.raw_cnn_board._grid)
        pairs = airborne_pairs(grid, colors)
        self.previous[index] = (time_sec, colors, pairs, grid.copy())
        if prev is None or prev[1] != colors or not 0 < time_sec-prev[0] <= MAX_FRAME_GAP_SEC:
            return side.state
        if np.count_nonzero(prev[3] != grid) > MAX_MOVED_CELLS:
            return side.state
        for r, c, dr, dc in pairs - prev[2]:
            if any((r-fall, c, dr, dc) in prev[2] for fall in range(1, MAX_FALL_ROWS+1)):
                return BoardState.TSUMO_FALL
        return side.state

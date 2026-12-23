"""着地直後に空の観測が続く升を取り消す (W78)。"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import os

from src.board import BOARD_COLS, BOARD_ROWS, COLOR_EMPTY, COLOR_OJAMA, COLOR_UNKNOWN, HIDDEN_ROWS, Board
from src.board_state_machine import FALLING_PUYO_COLORS, BoardState, StateContext
from src.production_config import DISTRIBUTION_LANDING_EMPTY_RETRACT

ENV = "PUYO_LANDING_EMPTY_RETRACT"
FIRST_EMPTY_LIMIT_SEC = 0.333
WATCH_LIMIT_SEC = 0.5
EMPTY_READS_REQUIRED = 4
MAX_COLOR_READS = 1
MAX_TRIGGER_ROW = BOARD_ROWS - 1
STOP_STATES = frozenset({BoardState.CHAIN, BoardState.GRAVITY_SETTLE, BoardState.MENU})
LOG = logging.getLogger(__name__)

Cell = tuple[int, int]


def enabled() -> bool:
    value = os.environ.get(ENV)
    return DISTRIBUTION_LANDING_EMPTY_RETRACT if value is None else value == "1"


@dataclass
class _PlacedCell:
    frame: int
    time_sec: float
    color: int
    raw: list[int] = field(default_factory=list)
    empty_reads: int = 0
    color_reads: int = 0
    support_reads: int = 0

    def observe(self, color: int, time_sec: float) -> bool:
        self.color_reads += color == self.color
        if color != COLOR_EMPTY:
            self.empty_reads = 0
        elif self.empty_reads or time_sec <= self.time_sec + FIRST_EMPTY_LIMIT_SEC:
            self.empty_reads += 1
        return self.empty_reads == EMPTY_READS_REQUIRED and self.color_reads <= MAX_COLOR_READS


def clear_cells(board: Board | None, cells: tuple[Cell, ...]) -> Board | None:
    if board is None or not any(board.get(*cell) != COLOR_EMPTY for cell in cells):
        return board
    result = board.copy()
    for row, col in cells:
        result.set(row, col, COLOR_EMPTY)
    return result


def _support_visible(board: Board, raw: Board, col: int) -> bool:
    for row in range(HIDDEN_ROWS + 1, BOARD_ROWS):
        color = board.get(row, col)
        if color not in (COLOR_EMPTY, COLOR_UNKNOWN):
            return raw.get(row, col) == color
    return False


class LandingEmptyRetract:
    def __init__(self) -> None:
        self._cells: dict[Cell, _PlacedCell] = {}
        self._publication_colors: dict[Cell, int] = {}

    def reset(self) -> None:
        self._cells.clear()
        self._publication_colors.clear()

    def _remember(self, before: Board, after: Board, frame: int, time_sec: float) -> None:
        for row in range(MAX_TRIGGER_ROW + 1):
            for col in range(BOARD_COLS):
                old, new = before.get(row, col), after.get(row, col)
                if old != new:
                    self._cells.pop((row, col), None)
                    self._publication_colors.pop((row, col), None)
                placed = new in FALLING_PUYO_COLORS and old in (COLOR_EMPTY, COLOR_UNKNOWN)
                hidden = row < HIDDEN_ROWS and old == COLOR_EMPTY and new == COLOR_UNKNOWN
                if placed or hidden:
                    self._cells[row, col] = _PlacedCell(frame, time_sec, new)

    def step(
        self, ctx: StateContext, prev_state: BoardState, before: Board | None,
        raw: Board, frame: int, time_sec: float, side: str, stable_colors: dict[Cell, int],
    ) -> tuple[Cell, ...]:
        board = ctx.confirmed_board
        if board is None or ctx.state in STOP_STATES:
            self.reset()
            return ()
        if prev_state == BoardState.TSUMO_FALL and ctx.state == BoardState.STABLE and before is not None:
            self._remember(before, board, frame, time_sec)
        triggers = self._observe(board, raw, frame, time_sec, stable=ctx.state == BoardState.STABLE)
        removed: list[Cell] = []
        for trigger in triggers:
            removed.extend(self._apply_retraction(trigger, board, frame, time_sec, side))
        if removed:
            cells = tuple(removed)
            ctx.confirmed_board = clear_cells(board, cells)
            ctx.pending_board = clear_cells(ctx.pending_board, cells)
            for cell in cells:
                stable_colors[cell] = COLOR_EMPTY
                ctx.stable_recovery_counters.pop(cell, None)
                ctx.recovery_cells.discard(cell)
        return tuple(removed)

    def publication_board(self, board: Board | None, raw: Board, published: Board | None) -> Board | None:
        if board is None or published is None:
            return published
        cells: list[Cell] = []
        for cell, color in tuple(self._publication_colors.items()):
            if board.get(*cell) != color:
                del self._publication_colors[cell]
            elif published.get(*cell) == color and raw.get(*cell) == COLOR_EMPTY:
                cells.append(cell)
        return clear_cells(published, tuple(cells))

    def _observe(
        self, board: Board, raw: Board, frame: int, time_sec: float, *, stable: bool = False,
    ) -> list[Cell]:
        triggers: list[Cell] = []
        for cell, placed in tuple(self._cells.items()):
            if time_sec > placed.time_sec + WATCH_LIMIT_SEC or board.get(*cell) == COLOR_OJAMA:
                del self._cells[cell]
                continue
            if frame == placed.frame:
                continue
            color = raw.get(*cell)
            placed.raw.append(color)
            if cell[0] == HIDDEN_ROWS:
                if stable and _support_visible(board, raw, cell[1]):
                    placed.support_reads += 1
                else:
                    placed.support_reads = 0
            if cell[0] >= HIDDEN_ROWS and placed.observe(color, time_sec):
                triggers.append(cell)
        return triggers

    def _apply_retraction(
        self, trigger: Cell, board: Board, frame: int, time_sec: float, side: str,
    ) -> tuple[Cell, ...]:
        row, col = trigger
        placed = self._cells[trigger]
        upper_cell = (row - 1, col)
        upper = self._cells.get(upper_cell)
        # 同じ着地の隠し段と可視最上段を一緒に取り消す場合は、着地の履歴も戻す。
        if row == HIDDEN_ROWS and upper is not None and upper.frame == placed.frame:
            # 下まで読めない時や、可視最上段で着地と違う色を読んだ時は履歴を残す。
            if placed.support_reads < EMPTY_READS_REQUIRED or any(
                color not in (COLOR_EMPTY, COLOR_UNKNOWN, placed.color) for color in placed.raw
            ):
                return ()
            cells = (trigger, upper_cell)
            self._retract(cells, row, frame, time_sec, side, "internal")
            return cells
        # 可視升の空読みだけでは、次のツモ落下や着地推論が使う盤を変えない。
        self._publication_colors[trigger] = board.get(*trigger)
        self._retract((trigger,), row, frame, time_sec, side, "publication")
        return ()

    def _retract(
        self, cells: tuple[Cell, ...], trigger_row: int, frame: int, time_sec: float, side: str, scope: str,
    ) -> None:
        for cell in cells:
            placed = self._cells.pop(cell)
            LOG.warning("landing_empty_retract %s", json.dumps(dict(
                frame=frame, time_sec=time_sec, side=side, row=cell[0], col=cell[1],
                color=placed.color, landing_frame=placed.frame, landing_sec=placed.time_sec,
                trigger_row=trigger_row, raw=placed.raw, scope=scope,
            ), separators=(",", ":")))

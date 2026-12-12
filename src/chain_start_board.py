"""最初の式の直前に観測した盤面を、同じ式の得点で確認する。"""
from __future__ import annotations

import os
from typing import Any

import numpy as np

from src.board import Board, COLOR_UNKNOWN
from src.board_state_machine import BoardState
from src.fire_board import RawHistory, clean
from src.scoring import calculate_step_score


PREFIRE_ON_DROP_ENV = 'PUYO_CHAIN_PREFIRE_BOARD_ON_DROP'


def prefire_on_drop_enabled() -> bool:
    return os.environ.get(PREFIRE_ON_DROP_ENV) == '1'


class ChainStartBoard:
    """盤面履歴は毎コマ、再現は一つの発火につき一度だけ調べる。"""

    def __init__(self) -> None:
        self.history = RawHistory()
        self.checked: float | None = None
        self.simulation: Any = None
        self.formula_session: float | None = None
        self.formula_trigger: float | None = None
        self._waiting_after_end = False
        self._confirmed_after_end: tuple[float, Board] | None = None

    def push(self, t: float, board: Board) -> None:
        # 毎コマは観測のコピーだけ保持し、正規化は候補を調べる時に行う。
        self.history.frames.append((float(t), board._grid.copy()))

    def reset(self) -> None:
        self.history.clear()
        self.checked = None
        self.simulation = None
        self.formula_session = None
        self.formula_trigger = None
        self._waiting_after_end = False
        self._confirmed_after_end = None

    def observe_after_drop_end(self, t: float, side: Any) -> None:
        """コマ落ち後に終了が確かめられた側の、次の確定盤を覚える。"""
        if side.verified_chain_end is not None:
            self._waiting_after_end = True
            self._confirmed_after_end = None
        if self._waiting_after_end and side.state == BoardState.STABLE and side.confirmed_board is not None:
            self._confirmed_after_end = (t, side.confirmed_board.copy())

    def _take_confirmed(self, trigger: float, now: float) -> np.ndarray | None:
        pending = self._confirmed_after_end
        self._waiting_after_end = False
        self._confirmed_after_end = None
        if pending is None:
            return None
        stamp, board = pending
        if np.any(board._grid == COLOR_UNKNOWN) or not any(
            stamp == t for t, _ in self.history.recent_before(min(trigger, now))
        ):
            return None
        return board._grid

    def trigger_for_steps(self, trigger: float, steps: tuple[Any, ...]) -> float:
        """同じ式の累積中は盤面の再予測で発火時刻を分割しない。"""
        if not steps:
            return trigger
        session = steps[0].t_sec
        if session != self.formula_session:
            if self.formula_trigger is not None and trigger <= self.formula_trigger:
                trigger = session
            self.formula_session, self.formula_trigger = session, trigger
        return self.formula_trigger if self.formula_trigger is not None else trigger

    def find(self, event: Any, reading: Any, now: float, simulator: Any) -> Board | None:
        if event is None or reading is None or not reading.valid:
            return None
        if self.checked == event.trigger_sec:
            return None
        self.checked = event.trigger_sec
        cache: dict[bytes, tuple[Any, list[int]]] = {}

        def scores(raw: np.ndarray) -> list[int]:
            normalized = clean(raw)
            if normalized is None:
                return []
            key = normalized.tobytes()
            if key not in cache:
                result = simulator.simulate(Board.from_list(normalized.tolist()))
                cache[key] = result, [calculate_step_score(step).score for step in result.steps]
            result, steps = cache[key]
            self.simulation = result
            return steps

        confirmed = self._take_confirmed(event.trigger_sec, now)
        if confirmed is not None:
            steps = scores(confirmed)
            if steps and steps[0] == int(reading.product):
                return Board.from_list(clean(confirmed).tolist())
        found = self.history.find(now, reading.product, scores)
        if found is None:
            self.simulation = None
        return Board.from_list(clean(found.board).tolist()) if found is not None else None

"""最初の式の直前に観測した盤面を、同じ式の得点で確認する。"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.board import Board
from src.fire_board import RawHistory, clean
from src.scoring import calculate_step_score


class ChainStartBoard:
    """盤面履歴は毎コマ、再現は一つの発火につき一度だけ調べる。"""

    def __init__(self) -> None:
        self.history = RawHistory()
        self.checked: float | None = None
        self.simulation: Any = None
        self.formula_session: float | None = None
        self.formula_trigger: float | None = None

    def push(self, t: float, board: Board) -> None:
        # 毎コマは観測のコピーだけ保持し、正規化は候補を調べる時に行う。
        self.history.frames.append((float(t), board._grid.copy()))

    def reset(self) -> None:
        self.history.clear()
        self.checked = None
        self.simulation = None
        self.formula_session = None
        self.formula_trigger = None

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

        found = self.history.find(now, reading.product, scores)
        if found is None:
            self.simulation = None
        return Board.from_list(clean(found.board).tolist()) if found is not None else None

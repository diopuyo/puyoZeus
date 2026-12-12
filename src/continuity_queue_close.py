"""コマ落ちで NEXT のスライドを見落とした側の連鎖を、組の繰り上がりで閉じる。"""
from __future__ import annotations

from dataclasses import dataclass
from os import environ
from typing import TypeGuard

from src.board import COLOR_PURPLE, COLOR_RED

ENV = 'PUYO_CHAIN_NEXT_CLOSE_ON_DROP'
RECORD_ENV = 'PUYO_CHAIN_RECORD_END_ON_DROP'
EX_END_ENV = 'PUYO_CHAIN_EX_END_ON_DROP'
SIDES = ('1P', '2P')
CONFIRM_FRAMES = 2
PAIR_SIZE = 2
Pair = tuple[int, int]
Queue = tuple[Pair, Pair]


def enabled() -> bool:
    return environ.get(ENV) == '1'


def record_end_enabled() -> bool:
    return environ.get(RECORD_ENV) == '1'


def ex_end_enabled() -> bool:
    return environ.get(EX_END_ENV) == '1'


@dataclass
class _QueueRun:
    value: Queue | None = None
    count: int = 0

    def observes(self, value: Queue | None) -> bool:
        self.count = self.count + 1 if value is not None and self.value == value else int(value is not None)
        self.value = value
        return self.count >= CONFIRM_FRAMES


@dataclass
class _Side:
    trigger: float | None = None
    index: int | None = None
    dropped: bool = False
    baseline: Queue | None = None


class ChainQueueClose:
    def __init__(self, check_queue: bool = True) -> None:
        self._stride: int | None = None
        self._check_queue = check_queue
        self.reset()

    def reset(self) -> None:
        self._sides = {side: _Side() for side in SIDES}
        self._runs = {side: _QueueRun() for side in SIDES}

    def set_input_stride(self, stride: int) -> None:
        if stride < 1:
            raise ValueError('入力番号の間隔は 1 以上')
        if self._stride != stride:
            self.reset()
            self._stride = stride

    def saw_drop(self, side: str) -> bool:
        return self._sides[side].dropped

    def observe(self, side: str, index: int, trigger: float | None, *,
                next_pair: Pair | None, dnext_pair: Pair | None, moving: bool,
                chain_state: bool, new_step: bool) -> bool:
        """同じ連鎖の中でコマが抜け、下の組が上に移ったことを 2 コマで確かめる。"""
        previous = self._sides[side]
        run = self._runs[side]
        if trigger != previous.trigger or previous.index is not None and index <= previous.index:
            self._sides[side] = previous = _Side(trigger=trigger)
            self._runs[side] = run = _QueueRun()
        gap = index - previous.index if previous.index is not None else 0
        if self._stride is not None and gap > self._stride and trigger is not None:
            previous.dropped = True
        previous.index = index
        if not self._check_queue or trigger is None or moving or not self._valid(next_pair) or not self._valid(dnext_pair):
            run.observes(None)
            return False
        queue = (next_pair, dnext_pair)
        stable = run.observes(queue)
        if previous.baseline is None and chain_state and stable:
            previous.baseline = queue
            return False
        if new_step or not stable or not previous.dropped or previous.baseline is None:
            return False
        start_next, start_dnext = previous.baseline
        return next_pair != start_next and next_pair == start_dnext

    @staticmethod
    def _valid(pair: Pair | None) -> TypeGuard[Pair]:
        return pair is not None and len(pair) == PAIR_SIZE and all(COLOR_RED <= c <= COLOR_PURPLE for c in pair)

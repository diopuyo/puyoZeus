"""おじゃまの通過で短時間だけ変わった予告を公開から外す。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from src.exchange_tsumo_tape import valid_pair

if TYPE_CHECKING:
    from src.recognition_pipeline import PipelineResult, SideResult


Pair = tuple[int, int]
# あらたな色は連続する3入力で確かめる。30 Hzでは最初の観測から2コマ分。
CONFIRM_INPUTS = 3
PAIR_FIELDS = 4


@dataclass
class _PairHistory:
    confirmed: Pair | None = None
    pending: Pair | None = None
    count: int = 0

    def observe(self, pair: Pair | None) -> Pair | None:
        if pair is None or not valid_pair(pair):
            self.pending, self.count = None, 0
            return None
        value = (pair[0], pair[1])
        if value == self.confirmed:
            self.pending, self.count = None, 0
            return value
        if value != self.pending:
            self.pending, self.count = value, 0
        self.count += 1
        if self.count >= CONFIRM_INPUTS:
            self.confirmed = value
            return value
        return None


class PreviewPublication:
    def __init__(self) -> None:
        self.epoch: int | None = None
        self.index: int | None = None
        self.histories = [_PairHistory() for _ in range(PAIR_FIELDS)]

    def observe(self, frame: int, epoch: int | None, pairs: tuple[Pair | None, ...]) -> tuple[Pair | None, ...]:
        if self.index is None or frame != self.index + 1 or epoch != self.epoch:
            self.histories = [_PairHistory() for _ in range(PAIR_FIELDS)]
        self.index, self.epoch = frame, epoch
        return tuple(state.observe(pair) for state, pair in zip(self.histories, pairs, strict=True))

    def result(self, frame: int, epoch: int | None, result: PipelineResult) -> PipelineResult:
        p1, p2 = result.p1, result.p2
        first, second, third, fourth = self.observe(frame, epoch,
            (p1.next_pair, p1.dnext_pair, p2.next_pair, p2.dnext_pair))
        return replace(result, p1=_preview(p1, first, second), p2=_preview(p2, third, fourth))


def _preview(side: SideResult, first: Pair | None, second: Pair | None) -> SideResult:
    if first == side.next_pair and second == side.dnext_pair:
        return side
    return replace(side, next_pair=first, dnext_pair=second)

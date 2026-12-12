"""初公開より前の映像上の両者0点を、公開行を増やさず記録する。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from src.score_ocr import ScoreOcr


@dataclass(frozen=True)
class StartupBoundary:
    first_public_id: int
    first_public_sec: float
    epoch: int
    game_idx: int | None
    zero_id: int | None
    zero_pts: int | None
    zero_sec: float | None
    time_base: str
    zero_observations: int


class HeldZeros:
    def __init__(self, emit: Callable[[StartupBoundary], None]) -> None:
        self.emit = emit
        self.reader = ScoreOcr.load_default()
        self.epoch: int | None = None
        self.zero: tuple[int, int, float] | None = None
        self.count = 0
        self.positive_since_zero = False
        self.done = False

    def record(self, row: Any, image: Any) -> None:
        if self.done:
            return
        if row.epoch != self.epoch:
            self.epoch, self.zero, self.count = row.epoch, None, 0
            self.positive_since_zero = False
        if row.published:
            index, pts, sec = self.zero or (None, None, None)
            self.emit(StartupBoundary(row.input_id, row.media_sec, row.epoch, row.game_idx,
                                      index, pts, sec, str(row.time_base), self.count))
            self.done = True
            return
        if image is None:
            return
        scores = tuple(self.reader.read_side(image, side)[0] for side in ('1P', '2P'))
        if scores == (0, 0):
            if self.zero is None or self.positive_since_zero:
                self.zero, self.count = (row.input_id, row.pts, row.media_sec), 0
            self.count += 1
            self.positive_since_zero = False
        elif any(v is not None and v > 0 for v in scores):
            self.positive_since_zero = True

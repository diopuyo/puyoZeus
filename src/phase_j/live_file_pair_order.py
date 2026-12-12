"""読み手で終了判定を採用する入力を指定する。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from src.async_match_end_pair import PAIR_SCAN_INTERVAL_SEC
from src.match_end_pair import PAIR_ROIS
from .live_file_workers import MediaPair
from .live_pair_order import AdoptionLog, read_order

LIVE_MEDIAN_SLOTS = 2


class OrderedPair(MediaPair):
    file_order = True

    def __init__(self, detector: Any, elapsed: Callable, log: AdoptionLog | None,
                 fixed: bool, replay: Path | None, media: dict | None = None) -> None:
        super().__init__(detector, elapsed)
        self.log = log
        self.fixed = fixed
        self.schedule = None if replay is None else read_order(replay, media)
        self.pending: dict[int, tuple[float, Any, dict]] = {}
        self.index = -1
        self.submitted = self.adopted = self.invalidated = 0

    def begin(self, index: int) -> None:
        self.index = index
        self._adopt('input')

    def _adopt(self, stage: str) -> None:
        for source, (stamp, result, row) in list(self.pending.items()):
            if row['stage'] != stage or row['adopted'] not in (None, self.index):
                continue
            if row['generation'] != self.detector._generation:
                raise ValueError('採用時の世代が記録と異なります')
            self.detector.adopt(result, stamp)
            self.adopted += 1
            if self.log:
                self.log.write(source, self.index, row['generation'], stage)
            del self.pending[source]

    def update(self, image: Any, stamp: float) -> bool:
        self._adopt('update')
        if self.schedule is None:
            if not self.elapsed(stamp, self.last_start, PAIR_SCAN_INTERVAL_SEC):
                return self.detector.is_locked(stamp)
            row = dict(adopted=self.index+LIVE_MEDIAN_SLOTS if self.fixed else None,
                       stage='input' if self.fixed else 'update', generation=self.detector._generation)
        else:
            row = self.schedule.pop(self.index, None)
            if row is None:
                return self.detector.is_locked(stamp)
        if row['generation'] != self.detector._generation:
            raise ValueError('終了判定の世代または採用順が記録と異なります')
        crops = {key: image[y:y+h,x:x+w] for key,(x,y,w,h) in PAIR_ROIS.items()}
        self.pending[self.index] = (stamp, self.detector._evaluate(crops, stamp), row)
        self.submitted += 1
        if row['adopted'] == self.index:
            self._adopt('update')
        self.last_start = stamp
        return self.detector.is_locked(stamp)

    def finish(self) -> None:
        if self.schedule is not None and (self.schedule or self.pending):
            raise ValueError('再生されなかった終了判定があります')
        if self.log is not None:
            self.log.finish(self.index, dict(submitted=self.submitted, adopted=self.adopted,
                                             invalidated=self.invalidated, tail=len(self.pending)))

    def _invalidate(self, reason: str) -> None:
        if self.schedule is not None and self.pending:
            raise ValueError('採用前に終了判定の世代が変わりました')
        if self.log:
            for source, (_, _, row) in self.pending.items():
                self.log.discard(source, row['adopted'], self.index, row['generation'], reason)
        self.invalidated += len(self.pending)
        self.pending.clear()

    def release(self) -> None:
        self._invalidate('generation_release')
        super().release()

    def reset(self) -> None:
        self._invalidate('generation_reset')
        super().reset()

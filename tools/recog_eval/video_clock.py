"""動画時計で終了照合を駆動する。評価時だけ完了を次コマまでに確定する。"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from src.async_match_end_pair import AsyncMatchEndPairDetector, PAIR_SCAN_INTERVAL_SEC

WAIT_TIMEOUT_SEC = 30.0


class VideoClock:
    """認識スレッドがコマ投入中だけ更新する単調な動画時刻。"""

    def __init__(self) -> None:
        self.now = float('-inf')

    def __call__(self) -> float:
        return self.now


class ReplayPairClock:
    """workerの採用コマと結果を次コマへ渡す時機も固定する。"""

    def __init__(self, detector: AsyncMatchEndPairDetector, clock: VideoClock) -> None:
        self.detector, self.clock = detector, clock
        self.next_due = float('-inf')
        self.scans: list[dict] = []

    @contextmanager
    def frame(self, stamp: float) -> Iterator[None]:
        if stamp <= self.clock.now:
            raise ValueError('再生時計は厳密な単調増加が必要')
        detector = self.detector
        with detector._condition:
            self.clock.now = stamp
            yield
            pending = detector._pending
            if pending is None or stamp < self.next_due:
                return
            generation, source_t, _ = pending
            detector._condition.notify_all()
            ready = detector._condition.wait_for(
                lambda: detector._error is not None or detector._closed or
                (detector._completed is not None and detector._completed[0] == source_t),
                timeout=WAIT_TIMEOUT_SEC)
            if detector._error is not None:
                raise RuntimeError('動画時計の終了照合に失敗') from detector._error
            if not ready or detector._closed or generation != detector._generation:
                raise RuntimeError('動画時計の終了照合が完了しない')
            self.next_due = stamp + PAIR_SCAN_INTERVAL_SEC
            self.scans.append(dict(clock=stamp, source=source_t, generation=generation))


def install(pipe: Any) -> ReplayPairClock | None:
    """最初の認識より前に交換する。配信のfactoryや既定時計は変更しない。"""
    owner = getattr(pipe, 'pipe', pipe)
    detector = getattr(owner, '_match_end_detector', None)
    if not isinstance(detector, AsyncMatchEndPairDetector):
        return None
    if detector._thread is not None:
        raise RuntimeError('既に照合を開始した認識器に時計を差し替えない')
    clock = VideoClock()
    replacement = AsyncMatchEndPairDetector(detector._templates, clock=clock)
    detector.close()
    owner._match_end_detector = replacement
    value = ReplayPairClock(replacement, clock)
    owner._recog_eval_pair_clock = value
    return value

"""ファイル再生だけで使う作業の時刻。配信の照合関数へ同じ画像を渡す。"""
from __future__ import annotations
from typing import Any, Callable

from src.async_match_end_pair import AsyncMatchEndPairDetector, PAIR_SCAN_INTERVAL_SEC
from src.match_end_pair import PAIR_ROIS


class MediaPair:
    file_order = True

    def __init__(self, detector: AsyncMatchEndPairDetector, elapsed: Callable[[float,float,float],bool]) -> None:
        self.detector = detector
        self.elapsed = elapsed
        self.last_start = float("-inf")
        self.completed: tuple[float, Any] | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.detector, name)

    def update(self, image: Any, stamp: float) -> bool:
        detector = self.detector
        if self.completed is not None:
            source, result = self.completed
            if source <= stamp:
                detector.last_detection, detector.last_detection_t = result, source
                if result.detected:
                    if detector.lock_started_t is None:
                        detector.lock_started_t = source
                    detector._last_detected_t = source
            self.completed = None
        if self.elapsed(stamp, self.last_start, PAIR_SCAN_INTERVAL_SEC):
            crops = {key: image[y:y+h,x:x+w] for key,(x,y,w,h) in PAIR_ROIS.items()}
            self.completed = (stamp, detector._evaluate(crops, stamp))
            self.last_start = stamp
        return detector.is_locked(stamp)

    def reset(self) -> None:
        self.completed = None
        self.detector.reset()

    def release(self) -> None:
        self.completed = None
        self.detector.release()

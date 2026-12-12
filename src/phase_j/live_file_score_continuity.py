"""同じ入力ファイルで、外枠または得点が一時的に隠れたときの得点の連続性を確かめる。"""
from __future__ import annotations
from typing import Any

from .live_device import VERIFY_PERIOD_SEC
from .live_verify_split import STAGE_BORDER, STAGE_SCORE
from src.score_ocr import ScoreOcr


class FileScoreContinuity:
    def __init__(self) -> None:
        self.reader = ScoreOcr.load_default()
        self.last: tuple[int | None, int | None] = (None, None)
        self.stamp = float('-inf')
        self.epoch: int | None = None
        self.supported = False

    def remember(self, result: Any, stamp: float, epoch: int) -> None:
        self.last = result.p1.score, result.p2.score
        self.stamp, self.epoch = stamp, epoch
        self.supported = False

    def keep(self, session: Any, phase: str) -> bool:
        device = session.source.active_source
        sample = device.result_animation_sample
        diag = session._input_diagnostics or {}
        failure = diag.get('failure') or {}
        if (phase != 'no_puyo_screen' or not diag.get('transport_ready')
                or not diag.get('normalized') or failure.get('stage') not in (STAGE_BORDER, STAGE_SCORE)
                or sample is None or session._calibration_invalid or self.epoch != session.epoch
                or any(v is None or v <= 0 for v in self.last)):
            self.supported = False
            return False
        image, stamp = sample
        if stamp < self.stamp or device.file_capture.period_elapsed(stamp, self.stamp, VERIFY_PERIOD_SEC):
            self.supported = False
            return False
        current = tuple(self.reader.read_side(image, s)[0] for s in ('1P', '2P'))
        for old, now in zip(self.last, current):
            if now is not None and old is not None and old != now:
                self.supported = False
                return False
        if any(now == old for old, now in zip(self.last, current)):
            self.supported = True
        if (not self.supported and current == (None, None) and getattr(session, "_in_match", False)
                and failure.get('stage') == STAGE_SCORE and failure.get('side') == '2P'):
            # 2Pの得点まで進めた時は1Pの盤位置を検証済み。再確認の期限まで公開せず待つ。
            return True
        return self.supported


def remember_scores(session: Any, result: Any, stamp: float) -> None:
    if session.file_score_continuity is None:
        session.file_score_continuity = FileScoreContinuity()
    session.file_score_continuity.remember(result, stamp, session.epoch)

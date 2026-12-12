"""保留中の終了照合だけを供給し、盤面認識の入力ゲートは維持する。"""
from __future__ import annotations

import os
from time import perf_counter
from typing import Any

import numpy as np

from src.production_config import LIVE_MATCH_END_FEED_ON_HOLD_DEFAULT


def enabled() -> bool:
    return os.environ.get('PUYO_LIVE_MATCH_END_FEED_ON_HOLD',
                          str(int(LIVE_MATCH_END_FEED_ON_HOLD_DEFAULT))) == '1'


def result_animation_enabled() -> bool:
    return os.environ.get('PUYO_LIVE_RESULT_ANIMATION_HOLD') == '1'


class ResultAnimationHold:
    """外枠を隠す終了表示が現れた短い区間は、公開を止めたまま履歴を保持する。"""

    def __init__(self) -> None:
        self.started: float | None = None
        self.feed_stamp: float | None = None

    def _starts(self, session: Any, image: np.ndarray, failed_edges: int | None) -> bool:
        from src.match_end_pair import PAIR_NCC_THRESHOLD, PAIR_WINDOW_SEC
        from .live_verify_split import MAX_TRANSIENT_FAILED_EDGES

        detector = session.pipe._match_end_detector
        if detector.lock_started_t is None:
            if not session._in_match:
                return False
            scores = detector.detect(image).ncc
            return sum(score >= PAIR_NCC_THRESHOLD for score in scores.values()) == 1
        # 公開済みコマで組が成立した直後にも外枠が隠れる。現在の画像にも組が必要。
        return (self.feed_stamp is not None and 0 <= self.feed_stamp - detector.lock_started_t <= PAIR_WINDOW_SEC
                and failed_edges is not None and failed_edges > MAX_TRANSIENT_FAILED_EDGES
                and detector.detect(image).detected)

    def keep(self, session: Any, phase: str) -> bool:
        from src.match_end_detector import DEFAULT_LOCKDOWN_SEC
        from src.match_end_pair import PAIR_WINDOW_SEC
        from .live_device import VERIFY_PERIOD_SEC
        from . import live_verify_split as split

        source = getattr(session.source, 'active_source', None)
        sample = getattr(source, 'result_animation_sample', None)
        failure = session._input_diagnostics.get(split.DETAIL_KEY) or {}
        stage = failure.get('stage')
        if (sample is None or phase != 'no_puyo_screen' or session._calibration_invalid
                or stage not in (split.STAGE_BORDER, split.STAGE_SCORE)):
            self.started = None
            return False
        image, captured = sample
        detector = session.pipe._match_end_detector
        if self.started is None:
            if (stage != split.STAGE_BORDER or session._held
                    or not session.warmup or not session.warmup.ready
                    or session._match_end_hold_eligible
                    or not self._starts(session, image, failure.get('failed_edges'))):
                return False
            self.started = captured
        # 次の画面再確認と組観測の窓まで待つ。組が成立しても既存の終了表示の期限を超えない。
        limit = DEFAULT_LOCKDOWN_SEC if detector.lock_started_t is not None else VERIFY_PERIOD_SEC + PAIR_WINDOW_SEC
        if 0 <= captured - self.started <= limit:
            return True
        self.started = None
        return False


def eligible(image: np.ndarray, verifier: Any, feedback_present: bool | None = None) -> bool:
    """同じ画像の両側を確認。得点か枠は各側に必要で、位置異常は拒否する。"""
    from .distribution_input import has_feedback
    from .live_device import (PuyoScreenVerifier, GRID_MARGIN, GRID_POSITION_TOLERANCE,
                              frame_border_matches)
    base = getattr(verifier, 'base', verifier)
    if not isinstance(base, PuyoScreenVerifier):
        return False
    if feedback_present if feedback_present is not None else has_feedback(image):
        return False
    for side, region in zip(('1P', '2P'), base.regions):
        crop = image[region.y-GRID_MARGIN:region.y+region.height+GRID_MARGIN,
                     region.x-GRID_MARGIN:region.x+region.width+GRID_MARGIN]
        grid = base.grid.detect(crop)
        if grid is not None:
            expected = np.array([GRID_MARGIN, GRID_MARGIN,
                                 region.width+GRID_MARGIN, region.height+GRID_MARGIN])
            if np.max(np.abs(expected-np.array([*grid.top_left, *grid.bottom_right]))) > GRID_POSITION_TOLERANCE:
                return False
        border = grid is not None or frame_border_matches(
            crop, region.width, region.height, exempt_top=base.relaxed)
        if not border and not base.score_ok(image, side):
            return False
    # 両側の固定位置で枠または8桁得点（緩和時は式）を要求する。
    return True


def feed(session: Any, image: np.ndarray | None, stamp: float,
         captured_at: float | None = None) -> None:
    """入力所有者からだけ呼ぶ。既存の組保持と0/0解除をそのまま使う。"""
    session._match_end_hold_eligible = image is not None
    animation = getattr(session, '_result_animation', None)
    if animation is not None:
        animation.feed_stamp = stamp
    if image is None:
        return
    pipe = session.pipe
    detector = pipe._match_end_detector
    if getattr(session, '_pair_log_path', None) or getattr(session, 'training_saver', None) is not None:
        from .live_pair_order import attach_live
        attach_live(session)
    locked = detector.update(image, stamp)
    observation = getattr(session, 'result_observation', None)
    if observation is not None:
        observation.update(image, stamp, detector)
    if locked:
        pipe._update_post_match_lockdown_latch(image, stamp, True, False, None, None, False)
        pipe._last_match_end_locked = True
    # 認識通知のない保留中も、採用した終了証拠を既存の原票へ保存する。
    sink = getattr(pipe, '_live_terminal_observations', None)
    if sink is not None:
        from .live_observation_diagnostics import recognition_diagnostics
        from .live_source import RECOGNITION_HZ
        sink.append(dict(frame=round(stamp*RECOGNITION_HZ), t_sec=stamp,
                         captured_at=captured_at, recognized_at=perf_counter(),
                         ready=False, held=True, **recognition_diagnostics(session)))

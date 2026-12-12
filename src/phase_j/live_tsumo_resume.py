"""画面確認の保留で失った配ぷよの種を、同じ試合を確認してから再利用する。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from math import floor
from typing import TYPE_CHECKING, Any

from src.exchange_tsumo_tape import NEXT_CONFIRM_SEC
from src.tsumo_count_next import MIN_PLACEMENT_SEC, TIME_EPSILON
from src.tsumo_seed_position import ABS_BASE, FIRST_NEXT_INDEX, Queue, seed_rows

from . import live_verify_split as split

if TYPE_CHECKING:
    from src.recognition_pipeline import PipelineResult
    from src.exchange_tsumo_tape import _Side
    from src.tsumo_count_next import PreviewCount, PreviewSide

ENV_RESUME_FROM_PREVIEW = 'PUYO_TSUMO_RESUME_FROM_PREVIEW'


@dataclass(frozen=True)
class SeedEvidence:
    seed: int
    stamp: float
    scores: tuple[int, int]
    floors: tuple[tuple[int, float | None], ...]
    verified_at: tuple[float | None, ...] = ()


def _same_window(side: PreviewSide, tape: _Side, stamp: float) -> Queue | None:
    if (side.last_read != stamp or tape.queue is None or tape.queue != tape.candidate
            or stamp - tape.since < NEXT_CONFIRM_SEC):
        return None
    return tape.queue


def _verified_at(tracker: PreviewCount, stamp: float) -> tuple[float | None, ...]:
    if tracker.seed is None:
        return ()
    sequence = seed_rows()[tracker.seed]
    times = []
    for side, tape in zip(tracker.sides, tracker.tape.sides, strict=True):
        window = _same_window(side, tape, stamp)
        start = side.floor + FIRST_NEXT_INDEX
        codes = tuple(a * ABS_BASE + b for a, b in window) if window is not None else None
        confirmed = side.value == side.floor and codes == tuple(sequence[start:start + 2])
        times.append(stamp if confirmed else None)
    return tuple(times)


def _matching_positions(tracker: PreviewCount, evidence: SeedEvidence, stamp: float
                        ) -> tuple[int, ...] | None:
    """配ぷよ表と、保留前の手から物理的に進める範囲の両方で照合する。"""
    sequence = seed_rows()[evidence.seed]
    positions = []
    verified = evidence.verified_at or (None,) * len(evidence.floors)
    for side, tape, (minimum, last_move), read_at in zip(
            tracker.sides, tracker.tape.sides, evidence.floors, verified, strict=True):
        window = _same_window(side, tape, stamp)
        if last_move is None or window is None:
            return None
        a, b = (upper * ABS_BASE + lower for upper, lower in window)
        if read_at is not None:
            # 予告が最後に読めた直前から、次の組の操作が進んでいる余地を残す。
            last_move = max(last_move, read_at - MIN_PLACEMENT_SEC)
        steps = floor((stamp - last_move + TIME_EPSILON) / MIN_PLACEMENT_SEC)
        first = minimum + FIRST_NEXT_INDEX
        stop = min(first + steps + 1, len(sequence) - 1)
        matches = ((sequence[first:stop] == a) & (sequence[first + 1:stop + 1] == b)).nonzero()[0]
        if len(matches) != 1:
            return None
        positions.append(minimum + int(matches[0]))
    return tuple(positions)


class LiveTsumoResume:
    def __init__(self) -> None:
        self.last: SeedEvidence | None = None
        self.pending: SeedEvidence | None = None
        self.score_only_hold = False

    def hold(self, phase: str, diagnostics: dict[str, Any], resetting: bool = False) -> None:
        failure = diagnostics.get(split.DETAIL_KEY) or {}
        checked_board = failure.get('stage') == split.STAGE_SCORE and failure.get('side') == '2P'
        transient = diagnostics.get(split.KIND_KEY) == split.KIND_TRANSIENT
        if (phase != 'no_puyo_screen' or not diagnostics.get('transport_ready')
                or not diagnostics.get('normalized') or not (checked_board or transient)):
            self.last = self.pending = None
            self.score_only_hold = False
        elif resetting:
            self.pending = self.last
            self.last = None
            self.score_only_hold = checked_board
        elif self.pending is not None:
            self.score_only_hold &= checked_board

    def observe(self, tracker: PreviewCount, result: PipelineResult, stamp: float) -> None:
        new_match = tracker.seed is None and any(s.value == 0 for s in tracker.sides)
        if not result.is_match_active or result.match_end_locked or new_match:
            self.last = self.pending = None
            return
        scores = result.p1.score, result.p2.score
        if self.pending is not None:
            self.restore(tracker, scores, stamp)
        left, right = scores
        if tracker.seed is not None and left is not None and right is not None and left > 0 and right > 0:
            floors = tuple((s.floor, s.floor_time) for s in tracker.sides)
            verified = _verified_at(tracker, stamp) if os.environ.get(ENV_RESUME_FROM_PREVIEW) == '1' else ()
            self.last = SeedEvidence(tracker.seed, stamp, (left, right), floors, verified)

    def restore(self, tracker: PreviewCount, scores: tuple[int | None, int | None], stamp: float) -> None:
        evidence = self.pending
        if evidence is None:
            return
        if (not 0 <= stamp - evidence.stamp <= split.SOFT_HOLD_MAX_SEC or tracker.seed is not None
                or any(s.value is not None for s in tracker.sides) or 0 in scores):
            self.pending = None
            return
        left, right = scores
        prev_left, prev_right = evidence.scores
        if (left is not None and right is not None and left >= prev_left and right >= prev_right
                and (left == prev_left or right == prev_right)):
            tracker.resume_seed(evidence.seed, evidence.floors)
            self.pending = None
        elif os.environ.get(ENV_RESUME_FROM_PREVIEW) == '1' and self.score_only_hold:
            self._restore_from_preview(tracker, evidence, scores, stamp)

    def _restore_from_preview(self, tracker: PreviewCount, evidence: SeedEvidence,
                              scores: tuple[int | None, int | None], stamp: float) -> None:
        read_scores = [(now, before) for now, before in zip(scores, evidence.scores, strict=True) if now is not None]
        if not read_scores or any(now < before for now, before in read_scores):
            return
        positions = _matching_positions(tracker, evidence, stamp)
        if positions is None:
            return
        tracker.resume_seed(evidence.seed, evidence.floors)
        for side, position in zip(tracker.sides, positions, strict=True):
            side.value, side.reason = position, 'seed_after_hold'
            side.remember(stamp)
        self.pending = None

"""得点と式の両方を使う位置合わせ。呼出し側の旗で有効化する。"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import cv2
import numpy as np

from src.score_ocr import (DIGIT_COUNT, FORMULA_MULT_CELL_INDEX,
                          SCORE_1P_REGION, SCORE_2P_REGION, _crop_digit_cell,
                          parse_formula_cells)

Transform = tuple[int, int, float]
IDENTITY: Transform = (0, 0, 1.0)
SEARCH_RADIUS = 4
SCALES = (1.0, 0.96, 0.98, 1.02, 1.04)
CANDIDATES = tuple((dx, dy, scale) for scale in SCALES
                   for dy in range(-SEARCH_RADIUS, SEARCH_RADIUS + 1)
                   for dx in range(-SEARCH_RADIUS, SEARCH_RADIUS + 1))
CANDIDATES_PER_FRAME = 9
TRANSLATION_CANDIDATES = (2 * SEARCH_RADIUS + 1) ** 2
CHECK_INTERVAL = 30
RETRY_INTERVAL = 90
REQUIRED_SUPPORT = 3
HEALTHY_CONFIDENCE = 0.82
MIN_IMPROVEMENT = 0.08
TIE_MARGIN = 0.01
RESET_SUPPORT = 3


def crop_aligned(frame: np.ndarray, side: str, transform: Transform,
                 offset: tuple[int, int] = (0, 0)) -> np.ndarray:
    """欄の中心を基準に等倍または等方拡縮して、元の欄と同じ大きさに戻す。"""
    y1, y2, x1, x2 = SCORE_1P_REGION if side == '1P' else SCORE_2P_REGION
    dx, dy, scale = transform
    dx, dy = dx + offset[0], dy + offset[1]
    width, height = x2 - x1, y2 - y1
    if scale == 1.0:
        return frame[y1 + dy:y2 + dy, x1 + dx:x2 + dx].copy()
    matrix = np.float32([[scale, 0, x1 + dx + width * (1 - scale) / 2],
                         [0, scale, y1 + dy + height * (1 - scale) / 2]])
    return cv2.warpAffine(frame, matrix, (width, height),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


@dataclass
class Evidence:
    transform: Transform
    quality: float
    score: int | None
    formula: Any


def evaluate(ocr: Any, frame: np.ndarray, side: str,
             candidates: tuple[Transform, ...],
             frame_origin: tuple[int, int] = (0, 0)) -> list[Evidence]:
    """校正用の生の分類をまとめて計算する。式の既存閾値はそのまま使う。"""
    from src.image_free_digit import digit_features
    offset = tuple(value - origin for value, origin in
                   zip(ocr._region_offsets[side], frame_origin))
    regions = [crop_aligned(frame, side, transform, offset)
               for transform in candidates]
    cells = [_crop_digit_cell(region, i, side)
             for region in regions for i in range(DIGIT_COUNT)]
    features = np.stack([digit_features(cell) for cell in cells])
    labels, confidences = ocr._labels_and_confidences(features)
    multiply = ocr._student['multiply'].predict(features[FORMULA_MULT_CELL_INDEX::DIGIT_COUNT])
    result = []
    for index, transform in enumerate(candidates):
        span = slice(index * DIGIT_COUNT, (index + 1) * DIGIT_COUNT)
        detail = ocr._assemble_digits(labels[span], confidences[span])
        formula = parse_formula_cells(detail[2], detail[3], float(multiply[index]))
        quality = detail[1] if detail[0] is not None else 0.0
        if formula.valid:
            used = [conf for label, conf in zip(detail[2], detail[3]) if label is not None]
            quality = min(float(multiply[index]), min(used))
        result.append(Evidence(transform, quality, detail[0], formula))
    return result


def choose(evidence: list[Evidence], baseline: Evidence) -> Transform:
    """十分読める現位置を保ち、零化・桁増加を起こす候補は校正に使わない。"""
    if baseline.quality >= HEALTHY_CONFIDENCE:
        return baseline.transform
    usable = [item for item in evidence if item.quality >= HEALTHY_CONFIDENCE]
    if baseline.score is not None and baseline.score > 0:
        usable = [item for item in usable if item.score is not None and item.score > 0
                  and len(str(item.score)) == len(str(baseline.score))]
    if not usable:
        return baseline.transform
    best = max(item.quality for item in usable)
    if best < baseline.quality + MIN_IMPROVEMENT:
        return baseline.transform
    tied = [item.transform for item in usable if item.quality >= best - TIE_MARGIN]
    return min(tied, key=lambda value: (abs(value[2] - 1),
               abs(value[0]) + abs(value[1]), abs(value[0]), value))


@dataclass
class SideState:
    transform: Transform = IDENTITY
    proposal: Transform = IDENTITY
    support: int = 0
    count: int = 0
    next_check: int = 1
    last_frame: Any = None
    sample: Any = None
    baseline: Evidence | None = None
    evidence: list[Evidence] = field(default_factory=list)
    previous_score: int | None = None
    zero_count: int = 0
    searches: int = 0
    rejected: int = 0
    guard_frame: Any = None
    guard_result: Any = None


class AutoAlign:
    """探索を少量ずつ進め、異なる原画で同じ候補が続いた時だけ採用する。"""

    def __init__(self, pending_guard: bool = False) -> None:
        self.sides = {side: SideState() for side in ('1P', '2P')}
        self.pending_guard = pending_guard
        self.seconds = 0.0
        self.max_call_seconds = 0.0

    def pending_detail(self, side: str, detail: tuple) -> tuple:
        """位置の支持が集まる前は、低信頼度の数値だけを欠測にする。"""
        state = self.sides[side]
        if (self.pending_guard and state.support < REQUIRED_SUPPORT
                and detail[0] is not None and detail[1] < HEALTHY_CONFIDENCE):
            return None, detail[1], detail[2], detail[3]
        return detail

    def roi(self, ocr: Any, frame: np.ndarray, side: str) -> np.ndarray:
        state = self.sides[side]
        if state.last_frame is not frame:
            state.last_frame = frame
            state.count += 1
            started = time.perf_counter()
            self._observe(ocr, frame, side, state)
            elapsed = time.perf_counter() - started
            self.seconds += elapsed
            self.max_call_seconds = max(self.max_call_seconds, elapsed)
        return crop_aligned(frame, side, state.transform, ocr._region_offsets[side])

    def _observe(self, ocr: Any, frame: np.ndarray, side: str, state: SideState) -> None:
        if state.sample is None:
            if state.count < state.next_check:
                return
            baseline = evaluate(ocr, frame, side, (state.transform,))[0]
            state.next_check = state.count + CHECK_INTERVAL
            if baseline.quality >= HEALTHY_CONFIDENCE:
                return
            state.sample = frame
            state.baseline = baseline
            state.evidence = []
            state.searches += 1
        first = len(state.evidence)
        batch = CANDIDATES[first:first + CANDIDATES_PER_FRAME]
        state.evidence.extend(evaluate(ocr, state.sample, side, batch))
        if (len(state.evidence) == TRANSLATION_CANDIDATES
                and choose(state.evidence, state.baseline) != state.transform):
            self._finish(state)
            return
        if len(state.evidence) == len(CANDIDATES):
            self._finish(state)

    def _finish(self, state: SideState) -> None:
        assert state.baseline is not None
        proposal = choose(state.evidence, state.baseline)
        state.support = state.support + 1 if proposal == state.proposal else 1
        state.proposal = proposal
        if state.support >= REQUIRED_SUPPORT:
            state.transform = proposal
        state.sample = None
        state.evidence = []
        interval = CHECK_INTERVAL if state.support < REQUIRED_SUPPORT else RETRY_INTERVAL
        state.next_check = state.count + interval

    def guard(self, side: str, detail: tuple, baseline: tuple, frame: np.ndarray) -> tuple:
        """移動後だけ、零化・桁増加・試合中の得点低下を欠測として監視する。"""
        state = self.sides[side]
        if state.guard_frame is frame:
            return state.guard_result
        result = self._guard_once(state, detail, baseline)
        state.guard_frame, state.guard_result = frame, result
        return result

    def _guard_once(self, state: SideState, detail: tuple, baseline: tuple) -> tuple:
        """同一コマの複数の利用者でゼロ確認回数を増やさない。"""
        if state.transform == IDENTITY:
            return detail
        score = detail[0]
        if score is None:
            return detail
        zero = score == 0 and baseline[0] == 0
        state.zero_count = state.zero_count + 1 if zero else 0
        reset = state.zero_count >= RESET_SUPPORT
        previous = state.previous_score
        invalid = (score == 0 and baseline[0] not in (None, 0))
        invalid |= (baseline[0] is not None and len(str(score)) > len(str(baseline[0])))
        invalid |= (previous is not None and score < previous and not reset)
        if invalid:
            state.rejected += 1
            return (None, detail[1], detail[2], detail[3])
        state.previous_score = score
        return detail

    def status(self) -> dict:
        return dict(seconds=self.seconds, max_call_seconds=self.max_call_seconds,
                    sides={side: dict(transform=state.transform, support=state.support,
                                      proposal=state.proposal,
                                      searches=state.searches, rejected=state.rejected)
                           for side, state in self.sides.items()})

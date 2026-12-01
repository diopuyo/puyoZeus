"""得点からの位置合わせを時間予算内の小さな処理に分ける。"""
from __future__ import annotations

import time
from collections import deque
import math
from typing import Any

import numpy as np

from src.ocr_auto_align import (AutoAlign, CANDIDATES, CHECK_INTERVAL,
                                HEALTHY_CONFIDENCE, REQUIRED_SUPPORT,
                                RETRY_INTERVAL, TRANSLATION_CANDIDATES,
                                SEARCH_RADIUS, SCALES, RESET_SUPPORT, SideState, choose, evaluate)
from src.score_ocr import SCORE_1P_REGION, SCORE_2P_REGION

SEARCH_BUDGET_SEC = 0.0015
FRAME_BUDGET_SEC = 2 * SEARCH_BUDGET_SEC
COST_HISTORY = 32
COST_MARGIN = 1.25
FINISH_RESERVE_SEC = 0.0001
INTERPOLATION_BORDER = 2
MAX_CANDIDATES_PER_CALL = 6
MONITOR_INTERVAL = 15
BAD_CHECKS_REQUIRED = 2
SCENE_QUALITY_DROP = 0.12


def search_sample(ocr: Any, frame: np.ndarray, side: str) -> tuple[np.ndarray, tuple[int, int]]:
    """探索で参照する欄と補間の縁だけを保存し、取得側の再利用から切り離す。"""
    y1, y2, x1, x2 = SCORE_1P_REGION if side == '1P' else SCORE_2P_REGION
    ox, oy = ocr._region_offsets[side]
    width, height = x2 - x1, y2 - y1
    scale_margin = max(abs(scale - 1) for scale in SCALES) / 2
    mx = SEARCH_RADIUS + math.ceil(width * scale_margin) + INTERPOLATION_BORDER
    my = SEARCH_RADIUS + math.ceil(height * scale_margin) + INTERPOLATION_BORDER
    left, top = max(0, x1 + ox - mx), max(0, y1 + oy - my)
    right = min(frame.shape[1], x2 + ox + mx)
    bottom = min(frame.shape[0], y2 + oy + my)
    return frame[top:bottom, left:right].copy(), (left, top)


class RealtimeAutoAlign(AutoAlign):
    """主OCRとB3で共用する。1候補の推論中は中断しない。"""

    def __init__(self, pending_guard: bool = True) -> None:
        super().__init__(pending_guard=pending_guard)
        self.detail_frames: dict[str, Any] = {}
        self.details: dict[str, tuple] = {}
        self.formula_frames: dict[str, Any] = {}
        self.formula_keys: dict[str, tuple] = {}
        self.formulas: dict[str, Any] = {}
        self.budget_yields = 0
        self.qualities: dict[str, float] = {}
        self.bad_checks: dict[str, int] = {}
        self.scene_changes = 0
        self.budget_frame: Any = None
        self.frame_seconds = 0.0
        self.frame_calls = 0
        self.costs: deque[float] = deque(maxlen=COST_HISTORY)
        self.atomic_overruns = 0
        self.sample_origins: dict[str, tuple[int, int]] = {}
        # 配信入口の初期校正を優先し、その確定位置から継続監視する。
        self.bootstrap: Any = None
        self.bootstrapped: set[str] = set()
        self.zero_pair_frame: Any = None
        self.zero_pair_count = 0

    def forget_input_side(self, side: str) -> None:
        self.sides[side] = SideState()
        self.bootstrapped.discard(side)
        for cache in (self.detail_frames, self.formula_frames, self.qualities,
                      self.bad_checks, self.sample_origins):
            cache.pop(side, None)
        self.zero_pair_count = 0
        self.zero_pair_frame = None

    def adopt_bootstrap(self, ocr: Any) -> None:
        """初期補正を監視側へ一度だけ移し、既存の得点低下監視も引き継ぐ。"""
        if self.bootstrap is None or len(self.bootstrapped) == len(self.sides):
            return
        for side, info in self.bootstrap.status().items():
            if side in self.bootstrapped or not info['ready']:
                continue
            state = self.sides[side]
            dx, dy = info['offset']
            state.transform = state.proposal = (dx, dy, 1.0)
            state.support = REQUIRED_SUPPORT
            ocr._region_offsets[side] = (0, 0)
            state.last_frame = state.guard_frame = None
            self.detail_frames.pop(side, None)
            self.formula_frames.pop(side, None)
            self.bootstrapped.add(side)

    def synchronize_zero(self, ocr: Any, frame: np.ndarray, side: str,
                         detail: tuple, baseline: tuple) -> None:
        """両者0の確認回数を共有し、片側の旧得点だけを先に0へ戻さない。"""
        if self.zero_pair_frame is not frame:
            self.zero_pair_frame = frame
            if detail[0] != 0 or baseline[0] != 0:
                self.zero_pair_count = 0
            elif not any(state.previous_score for state in self.sides.values()):
                self.zero_pair_count = RESET_SUPPORT
            else:
                other = '2P' if side == '1P' else '1P'
                other_detail = ocr._aligned_detail_without_guard(frame, other)
                other_base = ocr._read_one_side_detail(frame, other, ocr._region_offsets[other])
                both = other_detail[0] == 0 and other_base[0] == 0
                if self.sides[other].previous_score is None and other_detail[0] is None:
                    both = True
                self.zero_pair_count = self.zero_pair_count + 1 if both else 0
        if detail[0] == 0:
            self.sides[side].zero_count = self.zero_pair_count - 1

    def pending_detail(self, side: str, detail: tuple) -> tuple:
        """シーン変更直後も低信頼度を後段へ渡さず、既存の値保持に任せる。"""
        if side in self.bootstrapped and self.bootstrap is not None:
            dx, dy = self.bootstrap.status()[side]['offset']
            if self.sides[side].transform == (dx, dy, 1.0):
                return detail
        if detail[0] is not None and detail[1] < HEALTHY_CONFIDENCE:
            return None, detail[1], detail[2], detail[3]
        return detail

    def _observe(self, ocr: Any, frame: np.ndarray, side: str, state: SideState) -> None:
        if self.bootstrap is not None and not self.bootstrap.status()[side]['ready']:
            return
        if self.budget_frame is not frame:
            self.budget_frame = frame
            self.frame_seconds, self.frame_calls = 0.0, 0
        started = time.perf_counter()
        remaining = max(0.0, FRAME_BUDGET_SEC - self.frame_seconds)
        deadline = started + min(SEARCH_BUDGET_SEC, remaining)
        try:
            self._observe_budgeted(ocr, frame, side, state, deadline)
        finally:
            self.frame_seconds += time.perf_counter() - started

    def _can_start(self, deadline: float) -> bool:
        """直近の最も遅い処理に余裕を足す。重い推論は両側合計で1回に限る。"""
        estimate = max(self.costs, default=0.0) * COST_MARGIN
        remaining = deadline - time.perf_counter() - FINISH_RESERVE_SEC
        fits = remaining >= estimate
        atomic = self.frame_calls == 0 and remaining > 0
        if fits or atomic:
            return True
        self.budget_yields += 1
        return False

    def _evaluate(self, ocr: Any, frame: np.ndarray, side: str,
                  transform: tuple[int, int, float],
                  origin: tuple[int, int] = (0, 0)) -> list:
        started = time.perf_counter()
        result = evaluate(ocr, frame, side, (transform,), origin)
        elapsed = time.perf_counter() - started
        self.costs.append(elapsed)
        self.frame_calls += 1
        self.atomic_overruns += int(elapsed > FRAME_BUDGET_SEC)
        return result

    def _observe_budgeted(self, ocr: Any, frame: np.ndarray, side: str,
                          state: SideState, deadline: float) -> None:
        if state.sample is None:
            if state.count < state.next_check:
                return
            if not self._can_start(deadline):
                return
            baseline = self._evaluate(ocr, frame, side, state.transform)[0]
            previous = self.qualities.get(side)
            self.qualities[side] = baseline.quality
            if baseline.quality >= HEALTHY_CONFIDENCE:
                self.bad_checks[side] = 0
                state.proposal = state.transform
                state.support = min(REQUIRED_SUPPORT, state.support + 1)
                state.next_check = state.count + MONITOR_INTERVAL
                return
            self.bad_checks[side] = self.bad_checks.get(side, 0) + 1
            scene = previous is not None and previous - baseline.quality >= SCENE_QUALITY_DROP
            self.scene_changes += int(scene)
            if previous is not None and not scene and self.bad_checks[side] < BAD_CHECKS_REQUIRED:
                state.next_check = state.count + MONITOR_INTERVAL
                return
            if state.support >= REQUIRED_SUPPORT:
                state.support = 0
            copied = time.perf_counter()
            state.sample, self.sample_origins[side] = search_sample(ocr, frame, side)
            self.costs[-1] += time.perf_counter() - copied
            state.baseline = baseline
            state.evidence = []
            state.searches += 1
        self._advance(ocr, side, state, deadline)

    def _advance(self, ocr: Any, side: str, state: SideState, deadline: float) -> None:
        for _ in range(MAX_CANDIDATES_PER_CALL):
            if not self._can_start(deadline):
                return
            first = len(state.evidence)
            state.evidence.extend(self._evaluate(ocr, state.sample, side, CANDIDATES[first],
                                                self.sample_origins[side]))
            count = len(state.evidence)
            if (count == TRANSLATION_CANDIDATES
                    and choose(state.evidence, state.baseline) != state.transform):
                self._finish(state)
                return
            if count == len(CANDIDATES):
                self._finish(state)
                return

    def _finish(self, state: SideState) -> None:
        """候補の支持は別画像の探索間で数える。低い照合値だけで確定しない。"""
        assert state.baseline is not None
        proposal = choose(state.evidence, state.baseline)
        supported = any(item.transform == proposal and item.quality >= HEALTHY_CONFIDENCE
                        for item in state.evidence)
        state.support = state.support + 1 if proposal == state.proposal else 1
        if not supported:
            state.support = 0
        state.proposal = proposal
        if state.support >= REQUIRED_SUPPORT:
            state.transform = proposal
        state.sample, state.evidence = None, []
        interval = CHECK_INTERVAL if supported else RETRY_INTERVAL
        state.next_check = state.count + interval

    def status(self) -> dict:
        result = super().status()
        result.update(budget_seconds_per_side=SEARCH_BUDGET_SEC, budget_yields=self.budget_yields,
                      scene_changes=self.scene_changes, frame_budget_seconds=FRAME_BUDGET_SEC,
                      atomic_overruns=self.atomic_overruns, frame_calls=self.frame_calls,
                      frame_seconds=self.frame_seconds)
        return result

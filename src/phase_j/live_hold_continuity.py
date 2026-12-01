"""同じ入力の盤枠・得点欄が残る間だけ、直前に確認できた対戦画面を追う。"""
from __future__ import annotations

import os
from typing import Any
from uuid import uuid4

import numpy as np

from src.b3_score_ledger import DROP_ONLY_MAX_DELTA
from src.score_ocr import SCORE_1P_REGION, SCORE_2P_REGION
from .live_border_grace import ANCHOR_MAX_MAE, ANCHOR_STRIDE, GRACE_SEC, BorderGraceVerifier

FLAG = 'PUYO_LIVE_HOLD_CONTINUITY'
PLATE_MAX_MAE = 32
EDGE_WIDTH = 4
EDGE_OUTSIDE = 1
BOARD_MARGIN = 10
PLATE_BOTTOM_MARGIN = 4


def enabled() -> bool:
    return os.environ.get(FLAG, '0') == '1'


def landmarks(image: np.ndarray, regions: tuple) -> tuple[np.ndarray, ...]:
    patches = []
    for region, (top, bottom, left, right) in zip(regions, (SCORE_1P_REGION, SCORE_2P_REGION)):
        patches.append(image[[top, bottom-PLATE_BOTTOM_MARGIN], left:right:ANCHOR_STRIDE])
        ys = slice(region.y+BOARD_MARGIN, region.y+region.height-BOARD_MARGIN, ANCHOR_STRIDE)
        for x in (region.x-EDGE_WIDTH-EDGE_OUTSIDE, region.x+region.width+EDGE_OUTSIDE):
            patches.append(image[ys, x:x+EDGE_WIDTH])
    return tuple(p.astype(np.int16) for p in patches)


class HoldScreenVerifier(BorderGraceVerifier):
    def __init__(self, base: Any, border_grace: bool) -> None:
        super().__init__(base)
        self.border_grace = border_grace
        self.reference: tuple[np.ndarray, ...] = ()
        self.score_pair: tuple[int, int] | None = None
        self.source_key = uuid4().hex
        self.hud_context = None
        self.unrelated_since: float | None = None

    def _scores(self, image: np.ndarray) -> tuple[int, int] | None:
        reader = getattr(self.base, 'score', None)
        if reader is None:
            return None
        p1 = reader.read_side(image, '1P')[0]
        p2 = reader.read_side(image, '2P')[0]
        return None if p1 is None or p2 is None else (p1, p2)

    def _same_scores(self, image: np.ndarray) -> bool:
        previous = self.score_pair
        if previous is None or max(previous) == 0:
            return False
        current = self._scores(image)
        if current is None:
            return False
        changes = tuple(v-p for v, p in zip(current, previous))
        return min(changes) == 0 and max(changes) <= DROP_ONLY_MAX_DELTA

    def verify(self, image: np.ndarray, captured: float, size: Any, generation: int) -> bool:
        context = (size, generation)
        if self.hud_context is not None and self.hud_context[0] != size:
            self.source_key, self.reference, self.score_pair = uuid4().hex, (), None
            self.unrelated_since = None
        transport_changed = self.hud_context != context
        self.hud_context = context
        passed = super().verify(image, captured, size, generation) if self.border_grace else bool(self.base(image))
        strict = self.diagnostics.get('strict', False) if self.border_grace else passed
        self.feedback = getattr(self.base, 'feedback', False)
        self.failure = getattr(self.base, 'failure', None)
        if self.feedback or image is None:
            self.reference, self.score_pair = (), None
            self.source_key = uuid4().hex
            return False
        current = landmarks(image, self.base.regions)
        continuing = False
        if self.reference:
            diff = [float(np.abs(a-b).mean()) for a,b in zip(current, self.reference)]
            continuing = all(diff[i] <= PLATE_MAX_MAE and min(diff[i+1:i+3]) <= ANCHOR_MAX_MAE for i in (0,3))
            plates = all(diff[i] <= PLATE_MAX_MAE for i in (0, 3))
            if not (strict or continuing) and plates and not transport_changed:
                continuing = self._same_scores(image)
            unrelated = all(diff[i] > PLATE_MAX_MAE and min(diff[i+1:i+3]) > ANCHOR_MAX_MAE for i in (0,3))
            if unrelated:
                if self.unrelated_since is None:
                    self.unrelated_since = captured
                if strict or captured-self.unrelated_since >= GRACE_SEC:
                    self.source_key, self.reference, self.score_pair = uuid4().hex, (), None
            else:
                self.unrelated_since = None
        if transport_changed and not strict:
            continuing = False
        if strict:
            self.reference = current
            self.score_pair = self._scores(image)
        self.diagnostics = dict(strict=strict, grace=not strict and (passed or continuing))
        return passed or continuing

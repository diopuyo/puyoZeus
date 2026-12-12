"""同じ入力の盤枠・得点欄が残る間だけ、直前に確認できた対戦画面を追う。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import numpy as np

from src.b3_score_ledger import DROP_ONLY_MAX_DELTA
from src.production_config import (
    LIVE_CONFIRM_CONTINUITY_CHANGE_ENV, LIVE_CONFIRM_CONTINUITY_ONE_SIDE_ENV, RELEASE_LIVE_ENV_DEFAULTS,
)
from src.score_ocr import SCORE_1P_REGION, SCORE_2P_REGION
from .live_border_grace import ANCHOR_MAX_MAE, ANCHOR_STRIDE, GRACE_SEC, BorderGraceVerifier

FLAG = 'PUYO_LIVE_HOLD_CONTINUITY'
PLATE_MAX_MAE = 32
EDGE_WIDTH = 4
EDGE_OUTSIDE = 1
BOARD_MARGIN = 10
PLATE_BOTTOM_MARGIN = 4
SCENE_CONTEXT_STRIDE = 2 * ANCHOR_STRIDE
ONE_SIDE_MAX_MAE = 8
ONE_SIDE_CENTER_MAX_MAE = 12
CornerPair = tuple[np.ndarray, ...]
SceneCorners = tuple[CornerPair, CornerPair]
EMPTY_SCENE_CORNERS: SceneCorners = ((), ())


@dataclass(frozen=True, slots=True)
class ScreenCheckImage:
    image: Any
    lower_corners: CornerPair

    def copy(self) -> ScreenCheckImage:
        return ScreenCheckImage(self.image.copy(), self.lower_corners)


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


def scene_corners(image: np.ndarray, regions: tuple, *, lower: bool = False,
                  include_center: bool = False) -> tuple[np.ndarray, ...]:
    """盤・得点欄から離れた画面の両端と、必要なら中央下部を取る。"""
    if len(regions) != 2:
        return ()
    boundary = max(r.y + r.height for r in regions) if lower else min(r.y for r in regions)
    left = min(region.x for region in regions)
    right = max(region.x + region.width for region in regions)
    if not 0 < boundary < image.shape[0] or not 0 < left < right < image.shape[1]:
        return ()
    stride = SCENE_CONTEXT_STRIDE
    ys = slice(boundary, None, stride) if lower else slice(None, boundary, stride)
    corners = (image[ys, :left:stride].astype(np.int16), image[ys, right::stride].astype(np.int16))
    if not (lower and include_center):
        return corners
    center_left = min(r.x + r.width for r in regions)
    center_right = max(r.x for r in regions)
    if center_left >= center_right:
        return corners
    return (*corners, image[ys, center_left:center_right:stride].astype(np.int16))


def _textured_pair(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(a.shape == b.shape and a.std(axis=(0, 1)).mean() >= PLATE_MAX_MAE
                and b.std(axis=(0, 1)).mean() >= PLATE_MAX_MAE)


def _same_scene_one_side(old: CornerPair, new: CornerPair) -> bool:
    if len(old) != 3 or len(new) != 3:
        return False
    a, b = old[-1], new[-1]
    if not _textured_pair(a, b) or np.abs(a - b).mean() > ONE_SIDE_CENTER_MAX_MAE:
        return False
    return any(_textured_pair(a, b) and np.abs(a - b).mean() <= ONE_SIDE_MAX_MAE
               for a, b in zip(old[:2], new[:2], strict=True))


def same_scene_corners(previous: SceneCorners, current: SceneCorners, *, one_side: bool = False) -> bool:
    """下端、上端の順に照合し、片側を使う場合は中央下部でも確かめる。"""
    for old_edge, new_edge in zip(previous, current, strict=True):
        if len(old_edge) < 2 or len(new_edge) < 2:
            continue
        pairs = tuple(zip(old_edge[:2], new_edge[:2], strict=True))
        if all(_textured_pair(a, b) for a, b in pairs):
            if all(np.abs(a - b).mean() <= PLATE_MAX_MAE for a, b in pairs):
                return True
            break
    return one_side and _same_scene_one_side(previous[0], current[0])


class HoldScreenVerifier(BorderGraceVerifier):
    @staticmethod
    def new_source_key() -> str:
        return uuid4().hex

    def __init__(self, base: Any, border_grace: bool) -> None:
        super().__init__(base)
        self.border_grace = border_grace
        self.reference: tuple[np.ndarray, ...] = ()
        self.score_pair: tuple[int, int] | None = None
        self.source_key = self.new_source_key()
        self.hud_context = None
        self.unrelated_since: float | None = None
        self._scene_guard = os.environ.get(
            LIVE_CONFIRM_CONTINUITY_CHANGE_ENV, RELEASE_LIVE_ENV_DEFAULTS[LIVE_CONFIRM_CONTINUITY_CHANGE_ENV]
        ) == '1'
        self._one_side_guard = self._scene_guard and os.environ.get(
            LIVE_CONFIRM_CONTINUITY_ONE_SIDE_ENV, RELEASE_LIVE_ENV_DEFAULTS[LIVE_CONFIRM_CONTINUITY_ONE_SIDE_ENV]
        ) == '1'
        self._scene_corners: SceneCorners = EMPTY_SCENE_CORNERS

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

    def with_scene_corners(self, image: Any, original: Any) -> Any:
        """盤位置を補正する前の下端を、そのコマの検証に添える。"""
        if not self._scene_guard or image is None or original is None or image is original:
            return image
        lower = scene_corners(original, self.base.regions, lower=True, include_center=self._one_side_guard)
        return ScreenCheckImage(image, lower)

    def _current_corners(self, screen_input: Any, image: Any, strict: bool) -> SceneCorners:
        if not self._scene_guard or not (strict or self.reference):
            return EMPTY_SCENE_CORNERS
        lower = (screen_input.lower_corners if isinstance(screen_input, ScreenCheckImage)
                 else scene_corners(image, self.base.regions, lower=True, include_center=self._one_side_guard))
        upper = scene_corners(image, self.base.regions) if strict else ()
        return lower, upper

    def verify(self, image: np.ndarray | ScreenCheckImage | None, captured: float, size: Any,
               generation: int) -> bool:
        screen_input = image
        if isinstance(screen_input, ScreenCheckImage):
            image = screen_input.image
        context = (size, generation)
        if self.hud_context is not None and self.hud_context[0] != size:
            self.source_key, self.reference, self.score_pair = self.new_source_key(), (), None
            self._scene_corners = EMPTY_SCENE_CORNERS
            self.unrelated_since = None
        transport_changed = self.hud_context != context
        self.hud_context = context
        passed = super().verify(image, captured, size, generation) if self.border_grace else bool(self.base(image))
        strict = self.diagnostics.get('strict', False) if self.border_grace else passed
        self.feedback = getattr(self.base, 'feedback', False)
        self.failure = getattr(self.base, 'failure', None)
        if self.feedback or image is None:
            self.reference, self.score_pair = (), None
            self._scene_corners = EMPTY_SCENE_CORNERS
            self.source_key = self.new_source_key()
            return False
        current = landmarks(image, self.base.regions)
        corners = self._current_corners(screen_input, image, strict)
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
                    same_scene = not transport_changed and same_scene_corners(
                        self._scene_corners, corners, one_side=self._one_side_guard and strict)
                    if not same_scene:
                        self.source_key = self.new_source_key()
                    self.reference, self.score_pair, self._scene_corners = (), None, EMPTY_SCENE_CORNERS
            else:
                self.unrelated_since = None
        if transport_changed and not strict:
            continuing = False
        if strict:
            self.reference = current
            self.score_pair = self._scores(image)
            self._scene_corners = corners
        self.diagnostics = dict(strict=strict, grace=not strict and (passed or continuing))
        return passed or continuing

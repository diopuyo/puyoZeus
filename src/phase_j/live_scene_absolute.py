"""検証に通る左右の NEXT 欄から、入力の元の座標を決める。"""
from __future__ import annotations

from typing import Any, Callable

import cv2
import numpy as np

from . import live_scene_alignment as scene


# 05cc2ddd と同じ入力の B 26 区間で、白縁の作図と観測の差を補正した。
_REFERENCE = np.array((1.00182, -1.73, -.974))
_CENTER = np.array(scene.SIZE) / 2
_CORNERS = np.array(((282, 160), (1642, 160), (282, 880), (1642, 880)))
_CENTERS = np.array([points.mean(axis=0) for points, _, _ in scene.LANDMARKS])
_ABSOLUTE_SCALES = tuple(np.linspace(scene.MIN_SCALE, scene.MAX_SCALE, 17))
_BANK = tuple(tuple(scene._kernel(side, scale) for scale in _ABSOLUTE_SCALES) for side in scene.SIDES)
_MAX_SEEDS_PER_SIDE = 4
_MAX_CENTER_HEIGHT_GAP = 10.
_SCALE_THRESHOLD = .0014
_TRANSLATION_THRESHOLD_PX = 1.72
_CONFIRM_FRAMES = 2
_AGREEMENT_PX = .45
_INTEGER_TRANSLATION_PX = .35
_REFINEMENT_LAST_FRAME = 31
_REFINEMENT_PERIOD = 3
_REFINEMENT_MIN_SAMPLES = 8


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(_CORNERS * (a[0] - b[0]) + a[1:] - b[1:], axis=1).max())


def _coarse_centers(image: np.ndarray, side: int) -> list[tuple[float, np.ndarray]]:
    crop, low = scene._coarse_crop(image, side)
    seeds = []
    for weights, origin in _BANK[side]:
        _, score, _, position = cv2.minMaxLoc(cv2.matchTemplate(crop, weights, cv2.TM_CCORR))
        if score > scene.CONTRAST:
            center = np.array(position) * scene.COARSE + low - origin + _CENTERS[side]
            seeds.append((score, center))
    return sorted(seeds, key=lambda item: -item[0])[:_MAX_SEEDS_PER_SIDE]


def _joint_fit(image: np.ndarray) -> np.ndarray | None:
    left, right = [_coarse_centers(image, side) for side in scene.SIDES]
    options = []
    for score_l, center_l in left:
        for score_r, center_r in right:
            if abs(center_l[1] - center_r[1]) <= _MAX_CENTER_HEIGHT_GAP:
                scale = (center_r[0] - center_l[0]) / (_CENTERS[1, 0] - _CENTERS[0, 0])
                xy = (center_l + center_r) / 2 - scale * _CENTERS.mean(axis=0)
                options.append((score_l + score_r, np.r_[scale, xy]))
    for _, seed in sorted(options, key=lambda item: -item[0]):
        if scene.MIN_SCALE <= seed[0] <= scene.MAX_SCALE:
            fit = scene._fit(image, [seed, seed])
            if fit is not None:
                return fit
    return None


def measure(image: np.ndarray) -> np.ndarray | None:
    """基準から入力への拡大率と、左上を原点にした平行移動を返す。"""
    width, height = scene.SIZE
    if image.shape != (height, width, 3):
        return None
    fit = scene._fit(image, [scene.IDENTITY, scene.IDENTITY])
    if fit is None:
        fit = _joint_fit(image)
    if fit is None:
        return None
    # 共通の位置から縁を取り直し、左右それぞれの粗い探索の影響を減らす。
    refined = scene._fit(image, [fit, fit])
    if refined is not None:
        fit = refined
    scale = fit[0] / _REFERENCE[0]
    return np.r_[scale, fit[1:] - scale * _REFERENCE[1:]]


def needs_correction(pose: np.ndarray) -> bool:
    center_shift = (pose[0] - 1) * _CENTER + pose[1:]
    return bool(abs(pose[0] - 1) > _SCALE_THRESHOLD or np.max(abs(center_shift)) > _TRANSLATION_THRESHOLD_PX)


def rewind(image: Any, pose: np.ndarray, interpolation: int = cv2.INTER_LINEAR) -> Any:
    """元位置では画素配列をそのまま返す。"""
    if np.array_equal(pose, scene.IDENTITY):
        return image
    s, x, y = pose
    inverse = np.array(((s, 0., x), (0., s, y)))
    return cv2.warpAffine(np.asarray(image), inverse, scene.SIZE, flags=interpolation | cv2.WARP_INVERSE_MAP)


def _precise_pose(image: np.ndarray, pose: np.ndarray) -> np.ndarray | None:
    from .live_scene_profile import refine

    return refine(image, pose, _REFERENCE)


class SceneAbsolute:
    def __init__(self) -> None:
        self.transform = scene.IDENTITY
        self.confirmed_at: float | None = None
        self.settled = False
        self.next_probe = float('-inf')
        self.preview: Any = None
        self.profile_verified = False
        self._votes: list[tuple[np.ndarray, bool]] = []
        self._refinement: list[np.ndarray] | None = None
        self._frames_seen = 0

    def observe(self, image: Any, captured: float, ready: bool, native_verified: bool,
                verify: Callable[[Any], bool], *, before_reference: bool = True) -> tuple[Any, bool]:
        """変換の候補は位置と画面判定の両方が続けて一致した時に採る。"""
        self.preview = None
        if not ready:
            self._votes.clear()
            self._refinement = None
            return image, False
        if self.settled:
            if self._refinement is not None:
                if before_reference:
                    return self._observe_refinement(image, captured, verify)
                self._refinement = None
            return rewind(image, self.transform), False
        if captured < self.next_probe:
            return image, False
        raw = getattr(image, 'raw', image)
        pose = measure(raw)
        if pose is None or not needs_correction(pose):
            self._votes.clear()
            self.settled = pose is not None and native_verified
            if pose is None:
                self.next_probe = captured + scene.RETRY_SEC
            return image, False
        snapped = np.r_[1., np.rint(pose[1:])]
        precise = False
        if _distance(pose, snapped) <= _INTEGER_TRANSLATION_PX:
            pose = snapped
        else:
            refined = _precise_pose(raw, pose)
            if refined is not None:
                pose, precise = refined, True
        return self._accept_vote(image, captured, verify, pose, precise)

    def _accept_vote(self, image: Any, captured: float, verify: Callable[[Any], bool],
                     pose: np.ndarray, precise: bool) -> tuple[Any, bool]:
        if self._votes and _distance(pose, self._votes[-1][0]) > _AGREEMENT_PX:
            self._votes.clear()
        votes = [previous for previous, _ in self._votes] + [pose]
        corrected_pose = np.median(votes, axis=0) if self._votes else pose
        corrected = rewind(image, corrected_pose)
        if not verify(corrected):
            self._votes.clear()
            return image, False
        self._votes.append((pose, precise))
        if len(self._votes) < _CONFIRM_FRAMES:
            self.preview = corrected
            return image, False
        self.transform, self.confirmed_at, self.settled = corrected_pose, captured, True
        self.profile_verified = all(checked for _, checked in self._votes)
        if self.profile_verified and self.transform[0] != 1.:
            self._refinement = votes
            self._frames_seen = len(votes)
        self._votes.clear()
        return corrected, True

    def _observe_refinement(self, image: Any, captured: float, verify: Callable[[Any], bool]) -> tuple[Any, bool]:
        votes = self._refinement
        assert votes is not None
        frame = self._frames_seen
        self._frames_seen += 1
        if frame % _REFINEMENT_PERIOD == 0 or frame == _REFINEMENT_LAST_FRAME:
            pose = _precise_pose(getattr(image, 'raw', image), self.transform)
            if pose is not None and _distance(pose, self.transform) <= _AGREEMENT_PX:
                votes.append(pose)
        if frame == _REFINEMENT_LAST_FRAME:
            self._refinement = None
            if len(votes) >= _REFINEMENT_MIN_SAMPLES:
                pose = np.median(votes, axis=0)
                corrected = rewind(image, pose)
                if verify(corrected):
                    self.transform, self.confirmed_at = pose, captured
                    return corrected, True
        return rewind(image, self.transform), False

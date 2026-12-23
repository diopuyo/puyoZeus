"""白縁の濃淡を基準に拡大率と移動量を再測定する。"""
from __future__ import annotations

from functools import lru_cache
from math import ceil, log10
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from . import live_scene_alignment as scene


# 標本は W81 評価の切り抜きと独立した B の 1080p・720p 各 3 区間から採った。
_FORMATS = ('1080p', '720p')
_ASSET = Path(__file__).with_name('live_scene_next_profiles.npz')
_RADIUS = 9
_POINTS = np.vstack([points for points, _, _ in scene.LANDMARKS])
_AXES = np.vstack([axes for _, axes, _ in scene.LANDMARKS])
_PATCH_CROSS = 3
_PATCH_ALONG = 2
_OFFSETS = np.array([(x, y) for x in range(-_PATCH_CROSS, _PATCH_CROSS + 1)
                     for y in range(-_PATCH_ALONG, _PATCH_ALONG + 1)])
_PATCH = np.where(_AXES[:, 0, None, None] != 0, _OFFSETS[None], _OFFSETS[None, :, ::-1])
_CENTER = np.array(scene.SIZE) / 2
_SCALE_UNITS = 1000.
_MARGIN = .65
_MIN_STD = 30.
_SUPPORT = .8
_INITIAL_ERROR = .055
_ACCEPTABLE_ERROR = .008
_MAX_EVALUATIONS = 16
_SOLVER_TOLERANCE = 1e-5
_CENTER_SHIFT_LIMIT = 1. / cv2.INTER_TAB_SIZE
_SCALE_DECIMALS = ceil(log10(max(scene.SIZE) * cv2.INTER_TAB_SIZE))
_CENTER_ERROR_MARGIN = .0001
_CENTER_X_TOLERANCE = 1e-9


@lru_cache(maxsize=1)
def _templates() -> dict[str, np.ndarray]:
    side = 2 * _RADIUS + 1
    expected = (len(_POINTS), side, side)
    if not _ASSET.is_file():
        return {}
    with np.load(_ASSET, allow_pickle=False) as file:
        return {name: file[name] for name in _FORMATS if name in file and file[name].shape == expected}


def _unit_contrast(patches: np.ndarray) -> np.ndarray:
    contrast = patches - patches.mean(axis=1, keepdims=True)
    return contrast / np.maximum(1., np.linalg.norm(contrast, axis=1, keepdims=True))


def _bilinear(patches: np.ndarray, points: np.ndarray) -> np.ndarray | None:
    whole = np.floor(points).astype(np.int32)
    if whole.min() < 0 or whole.max() >= 2 * _RADIUS:
        return None
    x, y = whole[:, :, 0], whole[:, :, 1]
    fraction = points - whole
    fx, fy = fraction[:, :, 0], fraction[:, :, 1]
    index = np.arange(len(patches))[:, None]
    top = (1. - fx) * patches[index, y, x] + fx * patches[index, y, x + 1]
    bottom = (1. - fx) * patches[index, y + 1, x] + fx * patches[index, y + 1, x + 1]
    return (1. - fy) * top + fy * bottom


def _support(residual: np.ndarray) -> tuple[float, np.ndarray]:
    squared_error = (residual ** 2).sum(axis=1)
    usable = np.argsort(squared_error)[:round(_SUPPORT * len(squared_error))]
    return float(squared_error[usable].mean()), usable


def _centered_pose(params: np.ndarray, error: float, cost: Callable[[np.ndarray], float]) -> np.ndarray | None:
    """中心の移動量を整数画素とした拡縮を白縁で照合する。"""
    shift = np.rint(params[1:])
    if np.max(np.abs(params[1:] - shift)) > _CENTER_SHIFT_LIMIT:
        return None
    seed = 1. + params[0] / _SCALE_UNITS

    def center_cost(scale: float) -> float:
        return cost(np.r_[(scale - 1.) * _SCALE_UNITS, shift])

    margin = _MARGIN / _SCALE_UNITS
    fit = minimize_scalar(center_cost, bounds=(seed - margin, seed + margin), method='bounded',
                          options={'xatol': _CENTER_X_TOLERANCE})
    # 画面端で補間の 1 刻み以内に収まる倍率のうち、白縁に合う最も短い小数を使う。
    tolerance = _CENTER_SHIFT_LIMIT / max(_CENTER)
    limit = min(_ACCEPTABLE_ERROR, error + _CENTER_ERROR_MARGIN)
    for digits in range(_SCALE_DECIMALS + 1):
        scale = round(float(fit.x), digits)
        if abs(scale - fit.x) <= tolerance and center_cost(scale) <= limit:
            return np.r_[scale, (1. - scale) * _CENTER + shift]
    return None


def refine(image: np.ndarray, pose: np.ndarray, reference: np.ndarray) -> np.ndarray | None:
    """白縁周辺のコントラストが標本と合うときにだけ、近傍で位置を求め直す。"""
    templates = _templates()
    if not templates:
        return None
    anchors = _POINTS * reference[0] + reference[1:]
    locations = np.rint(anchors * pose[0] + pose[1:]).astype(np.int32)[:, None] + _PATCH
    x, y = locations[:, :, 0], locations[:, :, 1]
    if x.min() < 0 or y.min() < 0 or x.max() >= image.shape[1] or y.max() >= image.shape[0]:
        return None
    pixels = cv2.cvtColor(image[y, x].reshape(1, -1, 3), cv2.COLOR_BGR2GRAY).reshape(x.shape).astype(float)
    usable = pixels.std(axis=1) > _MIN_STD
    if int(usable.sum()) < len(usable) // 2:
        return None
    samples = _unit_contrast(pixels[usable])
    locations = locations[usable]
    origins = np.rint(anchors[usable]).astype(np.int32) - _RADIUS
    start = np.r_[(pose[0] - 1.) * _SCALE_UNITS, (pose[0] - 1.) * _CENTER + pose[1:]]

    def residual(params: np.ndarray, patches: np.ndarray) -> np.ndarray:
        scale = 1. + params[0] / _SCALE_UNITS
        points = _CENTER + (locations - _CENTER - params[1:]) / scale - origins[:, None, :]
        predicted = _bilinear(patches, points)
        if predicted is None:
            return np.full_like(samples, 2.)
        return _unit_contrast(predicted) - samples

    candidates = [(data[usable], _support(residual(start, data[usable]))) for data in templates.values()]
    best, (error, support) = min(candidates, key=lambda candidate: candidate[1][0])
    if error > _INITIAL_ERROR:
        return None
    params = start
    for _ in range(2):
        fit = least_squares(lambda value: residual(value, best)[support].ravel(), params,
                            bounds=(start - _MARGIN, start + _MARGIN), max_nfev=_MAX_EVALUATIONS,
                            ftol=_SOLVER_TOLERANCE, xtol=_SOLVER_TOLERANCE)
        params = fit.x
        error, support = _support(residual(params, best))
    if error > _ACCEPTABLE_ERROR:
        return None
    centered = _centered_pose(params, error, lambda value: _support(residual(value, best))[0])
    if centered is not None:
        return centered
    scale = 1. + params[0] / _SCALE_UNITS
    return np.r_[scale, (1. - scale) * _CENTER + params[1:]]

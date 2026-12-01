"""映像の形と移動から連鎖終了の候補を検証する。"""
from __future__ import annotations
import cv2
import numpy as np

FRAME_SHAPE = (1080, 1920)
MATCH_MIN = 0.80
MOVE_MIN = 3
MOVE_TOLERANCE = 4
PATCH_HALF = 18
MIN_PATCH_STD = 10.0
SEARCH_UP = 30
SEARCH_DOWN = 10
SEARCH_X = 18
DNEXT_CENTERS = {'1P': ((790, 318), (790, 365)), '2P': ((1130, 318), (1130, 365))}
NEXT_CENTERS = {'1P': ((747, 199), (747, 259)), '2P': ((1172, 199), (1172, 259))}
NEXT_SEARCH_UP = 80
NEXT_SEARCH_X = 32
DNEXT_SEARCH_UP = 45
STATIC_MATCH_MIN = 0.70
MATCH_VARIANCE_EPS_MULTIPLIER = 10
MATCH_VARIANCE_ROUNDING_MAX = 0.5
MATCH_ROUNDING_RATIO = 1.125
FIELD_LEFT = {'1P': 272, '2P': 1252}
FIELD_TOP = 160
CELL_WIDTH = 64
COLUMNS = 6
EYE_RADIUS = 12
EYE_INNER_RADIUS = 8
EYE_TEMPLATE_SHAPE = (28, 52)
EYE_MATCH_MIN = 0.65
EYE_MAX_SATURATION = 50
ENTRY_MAX_Y = 12
EYE_SEARCH_HEIGHT = 58
EYE_BACKGROUND = 140
EYE_RING = 240
EYE_PUPIL = 80
EYE_CENTERS = ((13, 13), (38, 13))


def valid_frames(prev: np.ndarray | None, curr: np.ndarray | None) -> bool:
    """固定座標の対象外は信号を出さない。"""
    return all(im is not None and im.shape[:2] == FRAME_SHAPE for im in (prev, curr))


def verified_next_motion(prev: np.ndarray | None, curr: np.ndarray | None, side: str,
                         include_upper: bool = False) -> bool:
    """下側NEXTの2個が同じ向きに上昇した場合だけ移動を採用する。"""
    if not valid_frames(prev, curr):
        return False
    if not include_upper:
        return _pair_motion(prev, curr, DNEXT_CENTERS[side], SEARCH_UP, SEARCH_X)
    # 30Hzで2表示コマ分進んだ場合も、組の間隔より短い範囲で追う。
    return (_pair_motion_ranges(prev, curr, DNEXT_CENTERS[side],
                                (SEARCH_UP, DNEXT_SEARCH_UP), SEARCH_X)
            or _pair_motion(prev, curr, NEXT_CENTERS[side], NEXT_SEARCH_UP, NEXT_SEARCH_X, fast_scores=True))


def _pair_motion_ranges(prev: np.ndarray, curr: np.ndarray, centers: tuple,
                        search_ups: tuple[int, ...], search_x: int) -> bool:
    """重なる探索窓の相関計算を共有し、各窓の2個の移動を別々に確認する。"""
    largest = max(search_ups)
    moves: list[list[tuple[int, int]]] = [[] for _ in search_ups]
    for processed, (x, y) in enumerate(centers, 1):
        patch = prev[y-PATCH_HALF:y+PATCH_HALF, x-PATCH_HALF:x+PATCH_HALF]
        if cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).std() < MIN_PATCH_STD:
            return False
        area = curr[y-PATCH_HALF-largest:y+PATCH_HALF+SEARCH_DOWN,
                    x-PATCH_HALF-search_x:x+PATCH_HALF+search_x]
        scores = _color_match_scores(area, patch)
        for index, search_up in enumerate(search_ups):
            _, score, _, (mx, my) = cv2.minMaxLoc(scores[largest-search_up:])
            if np.isfinite(score) and score >= MATCH_MIN and my-search_up <= -MOVE_MIN:
                moves[index].append((mx-search_x, my-search_up))
        if not any(len(items) == processed for items in moves):
            return False
    return any(len(items) == len(centers)
               and max(abs(a-b) for a, b in zip(*items)) <= MOVE_TOLERANCE for items in moves)


def _color_match_scores(area: np.ndarray, patch: np.ndarray) -> np.ndarray:
    """色別の平均・分散を保ち、相関の積和だけを一度の計算へまとめる。"""
    height, width, channels = patch.shape
    count = height * width
    dots = cv2.matchTemplate(area.reshape(area.shape[0], -1),
                             patch.reshape(height, -1), cv2.TM_CCORR)[:, ::channels]
    sums, squares = cv2.integral2(area, sdepth=cv2.CV_64F, sqdepth=cv2.CV_64F)
    totals = sums[height:, width:] - sums[:-height, width:] - sums[height:, :-width] + sums[:-height, :-width]
    powers = squares[height:, width:] - squares[:-height, width:] - squares[height:, :-width] + squares[:-height, :-width]
    mean, deviation = cv2.meanStdDev(patch)
    template_variance = float((deviation * deviation).sum())
    if template_variance < np.finfo(np.float64).eps:
        return np.ones_like(dots)
    numerator = dots - (totals * mean.ravel()).sum(axis=2)
    window_power = powers.sum(axis=2)
    variance = np.maximum(window_power - (totals * totals).sum(axis=2) / count, 0)
    # 正規化相関の低分散・丸め境界はOpenCVと同じ扱いにする。
    floor = np.minimum(MATCH_VARIANCE_ROUNDING_MAX,
                       MATCH_VARIANCE_EPS_MULTIPLIER * np.finfo(np.float32).eps * window_power)
    denominator = np.sqrt(variance * template_variance * count)
    denominator[variance <= floor] = 0
    absolute = np.abs(numerator)
    result = np.zeros_like(numerator, dtype=np.float32)
    np.divide(numerator, denominator, out=result, where=absolute < denominator)
    rounded = (absolute >= denominator) & (absolute < denominator * MATCH_ROUNDING_RATIO)
    result[rounded] = np.sign(numerator[rounded])
    return result


def _pair_motion(prev: np.ndarray, curr: np.ndarray, centers: tuple,
                 search_up: int, search_x: int, fast_scores: bool = False) -> bool:
    """同じ組の2個が一緒に上がることを確認する。"""
    moves = []
    for x, y in centers:
        patch = prev[y-PATCH_HALF:y+PATCH_HALF, x-PATCH_HALF:x+PATCH_HALF]
        if cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).std() < MIN_PATCH_STD:
            return False
        area = curr[y-PATCH_HALF-search_up:y+PATCH_HALF+SEARCH_DOWN,
                    x-PATCH_HALF-search_x:x+PATCH_HALF+search_x]
        scores = (_color_match_scores(area, patch) if fast_scores
                  else cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED))
        _, score, _, (mx, my) = cv2.minMaxLoc(scores)
        dx, dy = mx-search_x, my-search_up
        if not np.isfinite(score) or score < MATCH_MIN or dy > -MOVE_MIN:
            return False
        moves.append((dx, dy))
    return max(abs(a-b) for a, b in zip(*moves)) <= MOVE_TOLERANCE


def eye_template() -> np.ndarray:
    """おじゃまの横並びの白い環を作る（攻撃演出は縦並び）。"""
    template = np.full(EYE_TEMPLATE_SHAPE, EYE_BACKGROUND, dtype=np.uint8)
    for center in EYE_CENTERS:
        cv2.circle(template, center, EYE_RADIUS, EYE_RING, -1, cv2.LINE_AA)
        cv2.circle(template, center, EYE_INNER_RADIUS, EYE_PUPIL, -1, cv2.LINE_AA)
    return template


EYE_TEMPLATE = eye_template()


def top_eyes(frame: np.ndarray, side: str, entry_only: bool = False) -> list[int | None]:
    """列ごとに低彩度で横並びの目がある高さを返す。"""
    found = []
    height, width = EYE_TEMPLATE_SHAPE
    left = FIELD_LEFT[side]
    roi = frame[FIELD_TOP:FIELD_TOP+EYE_SEARCH_HEIGHT, left:left+CELL_WIDTH*COLUMNS]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # 6列を一度に計算する。列をまたぐ候補は各列の探索窓から除く。
    search = gray[:height+ENTRY_MAX_Y] if entry_only else gray
    scores = cv2.matchTemplate(search, EYE_TEMPLATE, cv2.TM_CCOEFF_NORMED)
    for col in range(COLUMNS):
        x0 = col * CELL_WIDTH
        _, score, _, (x, y) = cv2.minMaxLoc(scores[:, x0:x0+CELL_WIDTH-width+1])
        if not score >= EYE_MATCH_MIN:
            found.append(None)
            continue
        if entry_only:
            # 上端に候補がある列だけ、従来の全範囲で最大位置を再確認する。
            full_scores = cv2.matchTemplate(gray[:, x0:x0+CELL_WIDTH], EYE_TEMPLATE, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(full_scores)
            if not score >= EYE_MATCH_MIN or y > ENTRY_MAX_Y:
                found.append(None)
                continue
        patch = roi[y:y+height, x0+x:x0+x+width]
        saturation = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 1]
        found.append(y if saturation.mean() < EYE_MAX_SATURATION else None)
    return found


def incoming_ojama(prev: np.ndarray | None, curr: np.ndarray | None, side: str,
                   reject_static: bool = False) -> bool:
    """上端に新しく入ったおじゃまだけを拾い、既存の上段を除く。"""
    if not valid_frames(prev, curr):
        return False
    if not reject_static:
        before, after = top_eyes(prev, side), top_eyes(curr, side)
        return any(old is None and new is not None and new <= ENTRY_MAX_Y
                   for old, new in zip(before, after))
    left = FIELD_LEFT[side]
    region = np.s_[FIELD_TOP:FIELD_TOP+EYE_SEARCH_HEIGHT, left:left+CELL_WIDTH*COLUMNS]
    if np.array_equal(prev[region], curr[region]):
        return False
    after = top_eyes(curr, side, entry_only=True)
    if not any(y is not None and y <= ENTRY_MAX_Y for y in after):
        return False
    before = top_eyes(prev, side)
    return any(old is None and new is not None and new <= ENTRY_MAX_Y
               and not _static_top(prev, curr, side, col, new)
               for col, (old, new) in enumerate(zip(before, after)))


def _static_top(prev: np.ndarray, curr: np.ndarray, side: str, col: int, y: int) -> bool:
    """同じ位置の形が残るなら、光による見え方の変化として扱う。"""
    left, top = FIELD_LEFT[side] + CELL_WIDTH * col, FIELD_TOP + y
    height = EYE_TEMPLATE_SHAPE[0]
    first = cv2.cvtColor(prev[top:top+height, left:left+CELL_WIDTH], cv2.COLOR_BGR2GRAY)
    second = cv2.cvtColor(curr[top:top+height, left:left+CELL_WIDTH], cv2.COLOR_BGR2GRAY)
    score = cv2.matchTemplate(first, second, cv2.TM_CCOEFF_NORMED)[0, 0]
    return bool(np.isfinite(score) and score >= STATIC_MATCH_MIN)

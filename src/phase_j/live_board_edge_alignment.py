"""左右の盤の縦縁と底辺の連続性を照合し、上辺を使わず移動・拡縮を戻す。"""
from __future__ import annotations

import cv2
import numpy as np

SIZE = (1920, 1080)
# 縦縁は外縁と内縁の間、底辺は盤内と得点欄の境界を中心に採る。
VERTICAL = np.array((264.5, 676.5, 1240.5, 1652.5))
BOTTOM = 880.5
BOARDS = ((283, 658), (1259, 1634))
IDENTITY = np.array((1., 0., 0.))
SAMPLES = 32
RADIUS = 16
OFFSETS = np.arange(-RADIUS, RADIUS + 1)
SEARCH = 150
SCALES = np.arange(.80, 1.201, .025)
RETRY = .2
MIN_SIMILARITY = .74
MIN_EDGE = 19.
MIN_SCALE, MAX_SCALE = .80, 1.20
PAIR_TOLERANCE = 2.
NATIVE_TOLERANCE = .5
Y_LINE = np.linspace(306, 798, SAMPLES)
FLOOR_CORNERS = ((283, 344), (1582, 1637))
FLOOR_CHROMA = 32.
FLOOR_JUMP = 18.
FLOOR_RADIUS = 6
BOTTOM_TOP = 876
BOTTOM_HEIGHT = 32
SEED_FRAMES = 4


def _profile(image: np.ndarray, along: np.ndarray, across: np.ndarray, vertical: bool) -> np.ndarray:
    t = np.rint(along).astype(int)
    points = np.rint(across).astype(int)
    if vertical:
        strip = image[t[:, None], points[None, :]]
    else:
        strip = image[points[None, :], t[:, None]]
    diff = np.diff(strip.astype(np.int16), axis=1)
    strength = np.abs(diff).max(axis=2)
    # 縁の複数区間に勾配が連続していることを要求する。
    groups = strength.reshape(4, SAMPLES // 4, -1).mean(axis=1)
    return np.sort(groups, axis=0)[1].astype(np.float32)


def _stripe(image: np.ndarray, center: float, along: np.ndarray, vertical: bool,
            radius: int) -> tuple[np.ndarray, np.ndarray]:
    start = round(center) - radius
    stop = round(center) + radius + 2
    limit = image.shape[1 if vertical else 0]
    pixels = np.arange(max(0, start), min(limit, stop))
    return pixels[:-1] + .5, _profile(image, along, pixels, vertical)


def _similarity(reference: np.ndarray, value: np.ndarray) -> float:
    if value.max() < MIN_EDGE:
        return 0.
    a = reference - reference.mean()
    b = value - value.mean()
    divisor = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / divisor if divisor else 0.


def _subpixel(scores: np.ndarray, index: int) -> float:
    if index == 0 or index + 1 == len(scores):
        return float(index)
    left, mid, right = scores[index-1:index+2]
    denominator = 2 * (2 * mid - left - right)
    return index + float((right - left) / denominator) if denominator > 0 else float(index)


def _locate(profile: tuple[np.ndarray, np.ndarray], template: np.ndarray,
            scale: float) -> tuple[float, float]:
    xs, values = profile
    half = round(RADIUS * scale)
    kernel = np.interp(np.arange(-half, half+1) / scale, OFFSETS, template).astype(np.float32)
    scores = cv2.matchTemplate(values[None, :], kernel[None, :], cv2.TM_CCOEFF_NORMED)[0]
    index = int(np.argmax(scores))
    center = xs[0] + half + _subpixel(scores, index)
    quality = float(scores[index]) if values[index:index+2*half+1].max() >= MIN_EDGE else 0.
    return center, quality


def _floor(image: np.ndarray, side: int, scale: float, dx: float,
           center: float, radius: int) -> float | None:
    """盤内と得点板の接線を探す。縦縁がその直前まで届く候補だけを使う。"""
    a, b = FLOOR_CORNERS[side]
    cols = np.rint(np.linspace(a, b, SAMPLES) * scale + dx).astype(int)
    ys = np.arange(max(10, round(center)-radius), min(SIZE[1]-20, round(center)+radius+1))
    # 行全幅を複製せず、四隅の細い観測帯だけを採る。
    colors = image[(ys[:, None, None]+np.arange(-4, 12)[None, :, None]), cols[None, None, :]]
    chroma = colors[..., 0].astype(np.int16) - colors[..., 2].astype(np.int16)
    if side:
        chroma = -chroma
    hues = np.median(chroma, axis=2)
    step = hues[:, 6:9].mean(axis=1) - hues[:, 1:4].mean(axis=1)
    valid = (hues[:, 8:15].mean(axis=1) > FLOOR_CHROMA) & (step > FLOOR_JUMP)
    x = VERTICAL[2*side:2*side+2] + (6, -6)
    x = np.rint(x*scale+dx).astype(int)
    # 名前欄の上辺は盤の内側の縦縁につながらない。
    for col in x:
        ends = ys[:, None] - np.rint(np.linspace(9, 62, 12)*scale).astype(int)
        edges = image[ends[:, :, None], col+np.arange(-4, 5)]
        contrast = np.ptp(edges.astype(np.int16),axis=2).max(axis=2)
        valid &= (contrast > MIN_EDGE).mean(axis=1) >= .75
    if not valid.any():
        return None
    score = np.where(valid, step, 0.)
    return float(ys[0]) + _subpixel(score, int(np.argmax(score)))


def _bottom_match(image: np.ndarray, side: int, s: float, dx: float, top: float,
                  radius: int, template: np.ndarray) -> tuple[float, float]:
    """左右縁から求めた水平座標で、底辺とそのすぐ下の模様を原位置の標本に照合する。"""
    a, b = FLOOR_CORNERS[side]
    xs = np.arange(a,b+1,dtype=np.float32)*s+dx
    ys = np.arange(-radius, BOTTOM_HEIGHT+radius, dtype=np.float32)*s+top
    mx, my = np.meshgrid(xs.astype(np.float32), ys.astype(np.float32))
    strip = cv2.remap(np.asarray(image),mx,my,cv2.INTER_LINEAR)
    scores = cv2.matchTemplate(strip,template,cv2.TM_CCOEFF_NORMED)[:,0]
    index = int(np.argmax(scores))
    return top + (_subpixel(scores,index)-radius)*s, float(scores[index])


class BoardEdgeAlignment:
    def __init__(self) -> None:
        self.templates: list[np.ndarray] = []
        self.transform = IDENTITY.copy()
        self.visible = (False, False)
        self.next_search = float('-inf')
        self.bottom_templates: list[np.ndarray] = []
        self.seed_count = 0
        self.seed: BoardEdgeAlignment | None = None

    def _acquire(self, image: np.ndarray) -> bool:
        """片方の盤が揺れているコマを、以後の変換の原位置として固定しない。"""
        if self.seed is not None and self.seed._matches(image):
            self.seed_count += 1
        else:
            candidate = BoardEdgeAlignment()
            self.seed = candidate if candidate._initial(image) else None
            self.seed_count = int(self.seed is not None)
        if self.seed_count < SEED_FRAMES:
            self.visible = (False, False)
            return False
        self.templates = self.seed.templates
        self.bottom_templates = self.seed.bottom_templates
        self.visible = self.seed.visible
        self.seed = None
        return True

    def _stripes(self, image: np.ndarray, fit: np.ndarray, radius: int) -> list:
        scale, dx, dy = fit
        vertical = [_stripe(image, scale*x+dx, Y_LINE*scale+dy, True, radius) for x in VERTICAL]
        return vertical

    def _initial(self, image: np.ndarray) -> bool:
        stripes = self._stripes(image, IDENTITY, RADIUS+2)
        templates = [np.interp(x+OFFSETS, xs, v).astype(np.float32)
                     for x,(xs,v) in zip(VERTICAL, stripes)]
        # 縦縁は約12画素離れた二本の縁が、底辺は中央に境界がある。
        supported = [min(v[7:15].max(),v[18:26].max()) >= MIN_EDGE for v in templates[:4]]
        floors = [_floor(image,i,1.,0.,BOTTOM,FLOOR_RADIUS) for i in (0,1)]
        supported += [v is not None for v in floors]
        self.visible = tuple(all(supported[k] for k in (2*i,2*i+1,4+i)) for i in (0,1))
        if all(self.visible):
            self.templates = templates
            self.bottom_templates = [image[BOTTOM_TOP:BOTTOM_TOP+BOTTOM_HEIGHT,a:b+1].copy()
                                     for a,b in FLOOR_CORNERS]
        return bool(self.templates)

    def _matches(self, image: np.ndarray) -> bool:
        s, x, y = self.transform
        locations = s*VERTICAL+x
        stripes = self._stripes(image, self.transform, round(RADIUS*MAX_SCALE)+2)
        scores = [_similarity(ref, np.interp(center+s*OFFSETS, xs, values))
                  for ref,center,(xs,values) in zip(self.templates,locations,stripes)]
        target = s*BOTTOM_TOP+y
        floors = [_bottom_match(image,i,s,x,target,FLOOR_RADIUS,t) for i,t in enumerate(self.bottom_templates)]
        self.visible = tuple(min(*scores[2*i:2*i+2],floors[i][1]) >= MIN_SIMILARITY
                             and abs(floors[i][0]-target) <= PAIR_TOLERANCE for i in (0,1))
        return all(self.visible)

    def _recover(self, image: np.ndarray) -> np.ndarray | None:
        # 両側の縦縁4本を独立に探し、共通の倍率と水平移動で説明できる候補だけを採る。
        wide = self._stripes(image, IDENTITY, SEARCH)[:4]
        best = None
        best_score = MIN_SIMILARITY
        for guess in SCALES:
            matches = [_locate(p,t,guess) for p,t in zip(wide,self.templates[:4])]
            locations, scores = np.array(matches).T
            s, dx = np.polyfit(VERTICAL, locations, 1)
            if not MIN_SCALE <= s <= MAX_SCALE or abs(s-guess) > .05:
                continue
            if np.max(abs(s*VERTICAL+dx-locations)) > PAIR_TOLERANCE or min(scores) < MIN_SIMILARITY:
                continue
            quality = float(np.mean(scores))
            if quality > best_score:
                best, best_score = (s, dx), quality
        if best is None:
            return None
        s, dx = best
        floors = [_bottom_match(image,i,s,dx,BOTTOM_TOP,SEARCH,t) for i,t in enumerate(self.bottom_templates)]
        ys, scores = np.array(floors).T
        if min(scores) < MIN_SIMILARITY:
            return None
        shifts = ys-s*BOTTOM_TOP
        if np.ptp(shifts) > PAIR_TOLERANCE:
            return None
        return np.array((s, dx, shifts.mean()))

    def normalize(self, image: np.ndarray, now: float) -> np.ndarray | None:
        if not self.templates:
            return image if self._acquire(image) else None
        if not self._matches(image):
            if now < self.next_search:
                return None
            self.next_search = now + RETRY
            fit = self._recover(image)
            if fit is None:
                return None
            s, x, y = fit
            corners = np.array(((0., 0.), SIZE))
            previous = self.transform
            self.transform = IDENTITY.copy() if np.max(abs((s-1)*corners+(x,y))) < NATIVE_TOLERANCE else fit
            if not self._matches(image):
                self.transform = previous
                return None
        self.next_search = float('-inf')
        if np.array_equal(self.transform, IDENTITY):
            return image
        s, x, y = self.transform
        return cv2.warpAffine(np.asarray(image),np.array(((s,0.,x),(0.,s,y))),SIZE,
                              flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)

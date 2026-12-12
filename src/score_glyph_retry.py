"""数字の白い部分を連結成分で取り出し、穴の位置と左端のくびれを調べる。"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import cv2
import numpy as np

THRESHOLDS = (160, 190, 215)
MIN_HOLE_AREA = 12
MIN_HEIGHT, MAX_HEIGHT = 31, 58
MIN_WIDTH, MAX_WIDTH = 12, 43
HORIZONTAL_MARGIN = 12
VERTICAL_MARGIN = 28
CELL_WIDTH, CELL_HEIGHT = 40, 50
from src.score_ocr import DIGIT_COUNT, DIGIT_TOP, SCORE_1P_REGION, SCORE_2P_REGION

ALTERNATIVES = {5: {3, 6}, 8: {3}, 0: {8, 9}, 6: {8}}
DROP_POINTS_PER_FRAME = 2
ALL_CLEAR_BONUS = 2100
CONTOUR_CACHE_SIZE = 1024


def contour_label(gray: np.ndarray, threshold: int) -> tuple[int | None, tuple]:
    mask = cv2.compare(gray, threshold, cv2.CMP_GT)
    return _classify_contour(mask.shape, mask.tobytes())


@lru_cache(maxsize=CONTOUR_CACHE_SIZE)
def _classify_contour(shape: tuple[int, ...], pixels: bytes) -> tuple[int | None, tuple]:
    """輪郭と穴の判定は二値画像だけで決まるので、画素が同じなら再利用する。"""
    mask = np.frombuffer(pixels, dtype=np.uint8).reshape(shape)
    contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return None, ()
    candidates = []
    for i, contour in enumerate(contours):
        x,y,w,h = cv2.boundingRect(contour)
        if tree[0,i,3] >= 0 or not (MIN_WIDTH <= w <= MAX_WIDTH and MIN_HEIGHT <= h <= MAX_HEIGHT):
            continue
        if x == 0 or y == 0 or x+w >= shape[1] or y+h >= shape[0]:
            continue
        distance = abs(x+w/2-shape[1]/2) + abs(y+h/2-shape[0]/2)
        candidates.append((distance,i,x,y,w,h))
    if not candidates:
        return None, ()
    _,i,x,y,w,h = min(candidates)
    holes = []
    for j, hole in enumerate(contours):
        if tree[0,j,3] == i and cv2.contourArea(hole) >= MIN_HOLE_AREA:
            _,hy,_,hh=cv2.boundingRect(hole)
            holes.append(((hy-y+hh/2)/h,hh/h))
    selected=np.zeros_like(mask)
    cv2.drawContours(selected,contours,i,255,thickness=cv2.FILLED)
    filled = cv2.bitwise_and(mask, selected)[y:y+h, x:x+w] != 0
    left = np.where(filled.any(axis=1), filled.argmax(axis=1) / w, 1.0)
    a,b=(round(float(np.median(left[int(h*lo):int(h*hi)])),3) for lo,hi in ((.25,.38),(.60,.73)))
    features=(len(holes),tuple((round(c,2),round(s,2)) for c,s in sorted(holes)),a,b)
    if len(holes)==2 and holes[0][1]+holes[1][1]>.25:
        return 8,features
    if len(holes)==1:
        center,span=holes[0]
        if center>.59:
            return 6,features
        if center<.43:
            return 9,features
        if .43<=center<=.57 and span>.37:
            return 0,features
    if not holes and a>.24 and b>.22:
        return 3,features
    return None,features


def glyph(cell: np.ndarray) -> int | None:
    if cell.ndim==3:
        cell=cv2.cvtColor(cell,cv2.COLOR_BGR2GRAY)
    labels=[contour_label(cell,t)[0] for t in THRESHOLDS]
    decided={v for v in labels if v is not None}
    if len(decided)==1:
        value=next(iter(decided))
        if labels.count(value)>=2:
            return value
    # 変わり目の細線は高い閾値で切れる。上下に閉じた穴が二値化2回で残る時だけ8。
    if 8 in decided:
        for t in (135,145):
            label, features=contour_label(cell,t)
            if label!=8 or not all(span>=.18 for _,span in features[1]):
                break
        else:
            return 8
    return None


def reread(band: np.ndarray, score: int) -> int:
    if band.shape[:2] != (CELL_HEIGHT + 2 * VERTICAL_MARGIN,
                           DIGIT_COUNT * CELL_WIDTH + 2 * HORIZONTAL_MARGIN):
        return score
    digits = [int(c) for c in f"{score:0{DIGIT_COUNT}d}"]
    if len(digits) != DIGIT_COUNT:
        return score
    first = next((i for i,d in enumerate(digits) if d), DIGIT_COUNT-1)
    for i in range(first, DIGIT_COUNT):
        alternatives = ALTERNATIVES.get(digits[i])
        if alternatives:
            cell = band[:, i*CELL_WIDTH:i*CELL_WIDTH + CELL_WIDTH + 2*HORIZONTAL_MARGIN]
            reading = glyph(cell)
            if reading in alternatives:
                digits[i] = reading
    return int("".join(map(str, digits)))


def score_band(image: Any, side: int, offset: tuple[int, int] = (0, 0)) -> np.ndarray:
    y,_,x,right = (SCORE_1P_REGION,SCORE_2P_REGION)[side]
    dx, dy = offset
    x, right = x + dx, right + dx
    top=y+DIGIT_TOP + dy
    return image[top-VERTICAL_MARGIN:top+CELL_HEIGHT+VERTICAL_MARGIN,
                 x-HORIZONTAL_MARGIN:right+HORIZONTAL_MARGIN]


@dataclass
class ScoreBalance:
    score: int | None = None
    frame: int | None = None
    formula: tuple | None = None
    products: int = 0

    def observe(self, reading: Any) -> None:
        if reading is not None and reading.valid:
            key = (reading.left, reading.right)
            if self.formula != key:
                self.products += reading.product
            self.formula = key

    def inconsistent(self, frame: int, value: int) -> bool:
        if self.score is None or self.frame is None:
            return False
        extra = value-self.score-self.products
        allowance = DROP_POINTS_PER_FRAME * (frame-self.frame)
        return not (0 <= extra <= allowance or
                    (self.products > 0 and 0 <= extra-ALL_CLEAR_BONUS <= allowance))

    def accept(self, frame: int, value: int) -> None:
        self.score,self.frame = value,frame
        self.formula,self.products = None,0


def update(pipe: Any, frame: Any, pair: tuple, shape: bool, balance: bool) -> tuple:
    if not getattr(pipe,"publishing_ready",True):
        return pair
    owner = getattr(pipe,"pipe",pipe)
    epoch = getattr(pipe,"epoch",None)
    old = getattr(pipe,"_score_balance_context",None)
    if not old or old[:2] != (epoch,frame.index-1) or pair == (0,0):
        states = (ScoreBalance(),ScoreBalance())
    else:
        states = old[2]
    pipe._score_balance_context = (epoch,frame.index,states)
    output = []
    for i,(value,state) in enumerate(zip(pair,states)):
        state.observe(getattr(owner,"_formula_last_read_"+("1p","2p")[i],None))
        if value is not None:
            if shape or (balance and state.inconsistent(frame.index,value)):
                value = reread(score_band(frame.image,i),int(value))
            state.accept(frame.index,value)
        output.append(value)
    return tuple(output)

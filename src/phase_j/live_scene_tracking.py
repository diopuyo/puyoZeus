"""組Eの画面確定を起点に移動を監視し、元の座標では入力画素を保存する。"""
from __future__ import annotations

from collections import deque
import os
import cv2
import numpy as np

from .live_board_edge_alignment import BoardEdgeAlignment
from .live_scene_alignment import IDENTITY, SIZE, SceneAlignment

# 左右のNEXT枠、盤の側縁、底の角。点ではなく周辺の模様を照合する。
LEFT = ((704, 181), (795, 195), (837, 310), (754, 379),
        (271, 317), (671, 514), (278, 869), (659, 876))
RIGHT = tuple((1915-x, y) for x, y in LEFT[:4]) + (
    (1247, 317), (1647, 514), (1254, 869), (1635, 876))
ANCHORS = LEFT + RIGHT
HALF = 10
MIN_TEXTURE = 12.
NATIVE_ERROR = 8.
MIN_AGREE = 2
REFINE_RADIUS = 3
MIN_MATCH = .84
MAX_RESIDUAL = .6
POSE_AGREEMENT = .45
POSE_WINDOW = 5
MIN_POSE_VOTES = 3
NEAR_NATIVE_RANGE = 2.5
NEAR_POSE_RANGE = 8.
NEAR_POSE_CONFIRM_FRAMES = 6
INTEGER_TRANSLATION_ERROR = .35
CORNERS = np.array(((270,150),(1650,955)))
SIDE_SAMPLE_ROW_STEP = 32


def _patches(image: np.ndarray) -> list[np.ndarray]:
    return [cv2.cvtColor(image[y-HALF:y+HALF+1, x-HALF:x+HALF+1], cv2.COLOR_BGR2GRAY)
            for x, y in ANCHORS]


def _side_has_image(raw: np.ndarray, side: int) -> bool:
    """片側が単色で覆われている場合を、模様が変わった場合と区別する。"""
    width = raw.shape[1] // 2
    start = side * width
    samples = raw[::SIDE_SAMPLE_ROW_STEP, start + HALF:start + width - HALF]
    return bool(np.any(samples != samples[0, 0]))


def _pose_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs((a[0]-b[0])*CORNERS+a[1:]-b[1:])))


def _offset(base: np.ndarray, patch: np.ndarray) -> tuple[float, float] | None:
    scores = cv2.matchTemplate(patch, base, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    if score < MIN_MATCH or not (0 < x < scores.shape[1]-1 and 0 < y < scores.shape[0]-1):
        return None
    def peak(a: float, b: float, c: float) -> float:
        denom = 2*(a+c-2*b)
        return float(np.clip((a-c)/denom, -.5, .5)) if denom < -1e-5 else 0.
    return (x-REFINE_RADIUS+peak(*map(float,scores[y,x-1:x+2])),
            y-REFINE_RADIUS+peak(*map(float,scores[y-1:y+2,x])))


class SceneTracking:
    def __init__(self, use_next: bool, use_edge: bool, use_absolute: bool = False) -> None:
        self.absolute = None
        if use_absolute:
            from .live_scene_absolute import SceneAbsolute
            self.absolute = SceneAbsolute()
        self.next = SceneAlignment() if use_next else None
        self.edge = BoardEdgeAlignment() if use_edge else None
        self.partial = os.getenv('PUYO_LIVE_SCENE_SIDE_PUBLICATION', '0') == '1'
        self.fits = deque(maxlen=POSE_WINDOW)
        self.near_fits: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=NEAR_POSE_CONFIRM_FRAMES)
        self.changed = False
        self.ocr_offsets: dict[str, tuple[int, int]] = {}
        self.reference: list[np.ndarray] = []
        self.textured: list[bool] = []
        self.transform = IDENTITY.copy()
        self.visible = (True, True)
        self.native_screen_fallback = False

    def for_new_format(self) -> SceneTracking:
        return SceneTracking(self.next is not None, self.edge is not None, self.absolute is not None)

    def establish(self, image: np.ndarray) -> None:
        if self.reference:
            return
        raw = getattr(image, 'raw', image)
        self.reference = _patches(raw)
        self.textured = [patch.std() >= MIN_TEXTURE for patch in self.reference]
        if self.next is not None:
            self.next.normalize(raw, 0.)
        if self.edge is not None:
            self.edge.normalize(raw, 0.)

    def _native_sides(self, raw: np.ndarray) -> tuple[bool, bool]:
        current = _patches(raw)
        agrees = [textured and cv2.absdiff(a,b).mean() <= NATIVE_ERROR
                  for textured,a,b in zip(self.textured,self.reference,current)]
        return tuple(sum(side) >= MIN_AGREE for side in (agrees[:len(LEFT)], agrees[len(LEFT):]))

    def _stationary_side(self, raw: np.ndarray, side: int) -> bool:
        """明るさが変わっても、複数の模様のピークが元の座標にあれば元位置。"""
        start = side * len(LEFT)
        radius = HALF + REFINE_RADIUS
        votes = 0
        for index in range(start, start + len(LEFT)):
            if not self.textured[index]:
                continue
            x,y = ANCHORS[index]
            patch = raw[y-radius:y+radius+1, x-radius:x+radius+1]
            shift = _offset(self.reference[index], cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY))
            if shift is not None and max(map(abs, shift)) <= INTEGER_TRANSLATION_ERROR:
                votes += 1
                if votes >= MIN_AGREE:
                    return True
        return False

    def _refine(self, raw: np.ndarray, fit: np.ndarray) -> np.ndarray:
        s, x, y = fit
        rows, values = [], []
        r = HALF + REFINE_RADIUS
        for (ax,ay), base, textured in zip(ANCHORS,self.reference,self.textured):
            if not textured:
                continue
            matrix = np.array(((s,0.,(ax-r)*s+x),(0.,s,(ay-r)*s+y)))
            patch = cv2.warpAffine(raw,matrix,(2*r+1,2*r+1),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            shift = _offset(base,cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY))
            if shift is not None:
                rows.extend(((ax,1.,0.),(ay,0.,1.)))
                values.extend(shift)
        if len(values) < 8:
            return fit
        a, b = np.array(rows), np.array(values)
        for _ in range(3):
            adjustment, _, rank, _ = np.linalg.lstsq(a,b,rcond=None)
            if rank < 3:
                return fit
            good = abs(a@adjustment-b) < MAX_RESIDUAL
            if all(good) or good.sum() < 8:
                break
            a, b = a[good], b[good]
        return fit + s*adjustment

    def reset_near_confirmation(self) -> None:
        self.near_fits.clear()

    def _confirm_near(self, estimate: np.ndarray) -> np.ndarray:
        """小さい変換は丸める前後で照合し、連続して確かまるまで元座標で読む。"""
        self.fits.clear()
        displacement = (estimate[0]-1.)*CORNERS+estimate[1:]
        adjusted = estimate
        if np.max(np.abs(displacement)) <= NEAR_NATIVE_RANGE:
            translation = np.rint(displacement.mean(axis=0))
            if np.max(np.abs(displacement-translation)) > INTEGER_TRANSLATION_ERROR:
                self.reset_near_confirmation()
                return IDENTITY.copy()
            adjusted = np.r_[1., translation]
        if any(_pose_distance(estimate, raw) > POSE_AGREEMENT or
               _pose_distance(adjusted, fit) > POSE_AGREEMENT for raw, fit in self.near_fits):
            self.reset_near_confirmation()
        self.near_fits.append((estimate.copy(), adjusted.copy()))
        if len(self.near_fits) < NEAR_POSE_CONFIRM_FRAMES:
            return IDENTITY.copy()
        return np.median([fit for _, fit in self.near_fits], axis=0)

    def _confirmed_fit(self, estimate: np.ndarray) -> np.ndarray | None:
        if _pose_distance(estimate, IDENTITY) <= NEAR_POSE_RANGE:
            return self._confirm_near(estimate)
        self.reset_near_confirmation()
        # 同じ変換が続く間は単発の縁の揺れで確定枠を書き換えない。
        self.fits.append(estimate.copy())
        if _pose_distance(estimate,self.transform) <= POSE_AGREEMENT:
            return self.transform
        group = [f for f in self.fits if _pose_distance(f,estimate) <= POSE_AGREEMENT]
        if len(group) < MIN_POSE_VOTES:
            return None
        return np.median(group,axis=0)

    def normalize(self, image: np.ndarray, now: float) -> np.ndarray | None:
        self.native_screen_fallback = False
        if not self.reference:
            return image
        raw = getattr(image,'raw',image)
        native_sides = self._native_sides(raw)
        if not all(native_sides) and np.array_equal(self.transform, IDENTITY):
            native_sides = tuple(ok or self._stationary_side(raw, side)
                                 for side, ok in enumerate(native_sides))
        if all(native_sides):
            self.fits.clear()
            self.reset_near_confirmation()
            self.transform = IDENTITY.copy()
            self.visible = (True,True)
            if self.edge is not None and not self.edge.templates:
                self.edge.normalize(raw,now)
            return image
        for detector in (self.next,self.edge):
            if detector is None or detector.normalize(raw,now) is None:
                continue
            self.visible = detector.visible
            estimate = self._refine(raw,detector.transform)
            fit = self._confirmed_fit(estimate)
            if fit is None:
                self.visible = (False,False)
                return None
            self.transform = fit
            s,x,y = self.transform
            if np.max(np.abs((s-1)*np.array(((0,0),SIZE))+(x,y))) < .5:
                self.transform = IDENTITY.copy()
                return image
            self.changed = True
            return cv2.warpAffine(np.asarray(image),np.array(((s,0.,x),(0.,s,y))),SIZE,
                                  flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        return self._without_fit(image, raw, native_sides)

    def _without_fit(self, image: np.ndarray, raw: np.ndarray,
                     native_sides: tuple[bool, bool]) -> np.ndarray | None:
        self.reset_near_confirmation()
        if _pose_distance(self.transform, IDENTITY) <= NEAR_POSE_RANGE:
            self.transform = IDENTITY.copy()
        if self.partial and self.ocr_offsets:
            if any(native_sides):
                self.changed = True
                self.visible = native_sides
                self.transform = IDENTITY.copy()
                self.native_screen_fallback = _side_has_image(raw, native_sides.index(False))
                self.fits.clear()
                return image
            s,x,y = self.transform
            if not np.array_equal(self.transform,IDENTITY):
                matrix = np.array(((s,0.,x),(0.,s,y)))
                probe = cv2.warpAffine(raw,matrix,SIZE,flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
                visible = self._native_sides(probe)
                if sum(visible)==1:
                    self.visible = visible
                    return cv2.warpAffine(np.asarray(image),matrix,SIZE,flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        # 元位置の照合失敗だけでは、移動の根拠にならない。
        self.native_screen_fallback = (np.array_equal(self.transform, IDENTITY)
                                       and all(np.array_equal(fit, IDENTITY) for fit in self.fits))
        self.fits.clear()
        self.visible = (False,False)
        return None

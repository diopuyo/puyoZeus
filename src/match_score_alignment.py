"""試合開始時だけ、8桁を読める位置を各側で選ぶ。座標は1080p換算。"""
from __future__ import annotations

from collections import deque
import os

import numpy as np

from src.score_ocr import (FORMULA_MULT_NCC_MIN, ScoreOcr, Side, _crop_score_roi,
                           _ensure_1080p, parse_formula_cells)

RADIUS = 8
STEP = 2
GRID = tuple((x, y) for y in range(-RADIUS, RADIUS + 1, STEP)
             for x in range(-RADIUS, RADIUS + 1, STEP))
CENTER = GRID.index((0, 0))
SIDES: tuple[Side, ...] = ('1P', '2P')
WINDOW_SEC = 6.0
SAMPLE_INTERVAL_SEC = 0.25  # 片側ずつ交互に処理する。
REQUIRED_SAMPLES = 3
MIN_MEAN = 0.80
CENTER_TOLERANCE = 0.03  # 通常枠が読め、平均の差が小さい時は位置を維持する。
FORMULA_ALIGNMENT_ENV = 'PUYO_MATCH_FORMULA_ALIGNMENT'
# 同点なら元の枠に近い候補を取る。数字が読める偶数画素の間にも×の中心がある。
FINE_GRID = tuple(sorted(((x, y) for x in range(-RADIUS, RADIUS + 1)
                          for y in range(-RADIUS, RADIUS + 1)),
                         key=lambda p: (abs(p[0])+abs(p[1]), abs(p[0]), p)))
NEIGHBORS = tuple(p for p in FINE_GRID if max(map(abs, p)) <= 1)


class MatchScoreAlignment:
    def __init__(self, ocr: ScoreOcr) -> None:
        self.ocr = ocr
        self.original = dict(ocr._region_offsets)
        self.use_formula = os.environ.get(FORMULA_ALIGNMENT_ENV, '0') == '1'
        self.entry_offsets: dict[Side, tuple[int, int]] = {}
        self.scene_offsets: dict[Side, tuple[int, int]] = {}
        self.reset()

    def reset(self) -> None:
        self.start: float | None = None
        self.last_sample = float('-inf')
        self.next_side = 0
        self.offsets = {**self.original, **self.scene_offsets}
        self.ocr._region_offsets.update(self.offsets)
        self.counts = dict.fromkeys(SIDES, 0)
        self.samples: dict[Side, deque[np.ndarray]] = {s: deque(maxlen=REQUIRED_SAMPLES) for s in SIDES}
        self.formula_votes: dict[Side, deque[tuple[int, int]]] = {
            s: deque(maxlen=REQUIRED_SAMPLES) for s in SIDES}
        self.last_formula_sample = float('-inf')

    def set_scene_offsets(self, offsets: dict[Side, tuple[int, int]]) -> None:
        """同じ映像座標に戻した入力でだけ、再学習まで前回の確定位置を使う。"""
        if offsets == self.scene_offsets:
            return
        self.scene_offsets = offsets.copy()
        for side in SIDES:
            if not self._sample_ready(side):
                value = offsets.get(side, self.original[side])
                self.offsets[side] = self.ocr._region_offsets[side] = value

    def side_ready(self, side: Side) -> bool:
        return side in self.scene_offsets or self._sample_ready(side)

    def _sample_ready(self, side: Side) -> bool:
        return self.counts[side] == REQUIRED_SAMPLES or self.side_formula_ready(side)

    def side_formula_ready(self, side: Side) -> bool:
        votes = self.formula_votes[side]
        return len(votes) == REQUIRED_SAMPLES and len(set(votes)) == 1

    def observe_match(self, frame: np.ndarray, now: float, start: float) -> None:
        if start < 0:
            return
        if self.start != start:
            self.reset()
            self.start = start
        if self.use_formula and now-self.last_formula_sample >= SAMPLE_INTERVAL_SEC:
            self.last_formula_sample = now
            for side in SIDES:
                if not self.side_formula_ready(side):
                    self._sample_formula(frame, side)
        if now-start > WINDOW_SEC or now-self.last_sample < SAMPLE_INTERVAL_SEC:
            return
        for _ in SIDES:
            side = SIDES[self.next_side]
            self.next_side = 1-self.next_side
            if not self._sample_ready(side):
                self.last_sample = now
                self._sample(frame, side)
                break

    def _sample(self, frame: np.ndarray, side: Side) -> None:
        image = _ensure_1080p(frame)
        if image is None:
            return
        x, y = self.original[side]
        grid = FINE_GRID if self.use_formula else GRID
        offsets = [(x+dx, y+dy) for dx, dy in grid]
        scores = (self.ocr.digit_alignment_scores(image, side, offsets) if self.use_formula
                  else self._scores(image, side, offsets))
        if scores.max() < MIN_MEAN:
            return
        self.samples[side].append(scores)
        self.counts[side] = len(self.samples[side])
        if self._sample_ready(side):
            mean = np.mean(self.samples[side], axis=0)
            best = int(mean.argmax())
            if mean[best] < MIN_MEAN:
                self.samples[side].popleft()
                self.counts[side] = len(self.samples[side])
                return
            if not self.use_formula and mean[CENTER] >= max(MIN_MEAN, mean[best]-CENTER_TOLERANCE):
                best = CENTER
            self.offsets[side] = offsets[best]
            self.ocr._region_offsets[side] = offsets[best]

    def _sample_formula(self, frame: np.ndarray, side: Side) -> None:
        """数字で選んだ位置の近傍で×と両辺を読み、同じ位置を複数回確認する。"""
        image = _ensure_1080p(frame)
        if image is None:
            return
        x, y = self.offsets[side]
        ox, oy = self.original[side]
        offsets = tuple((x+dx, y+dy) for dx, dy in NEIGHBORS
                        if max(abs(x+dx-ox), abs(y+dy-oy)) <= RADIUS)
        batch = getattr(self.ocr, 'multiply_scores_at_offsets', None)
        if batch is not None:
            scores = batch(image, side, offsets)
        elif self.ocr._mult_template_gray is not None:
            rois = (_crop_score_roi(image, side, offset) for offset in offsets)
            scores = [self.ocr._match_mult_cell(roi, side) if roi is not None else 0. for roi in rois]
        else:
            return
        for i in sorted(range(len(scores)), key=lambda i: -scores[i]):
            if scores[i] < FORMULA_MULT_NCC_MIN:
                break
            offset = offsets[i]
            _, _, labels, confs = self.ocr.read_side_detail_at_offset(image, side, *offset)
            if parse_formula_cells(labels, confs, scores[i]).valid:
                self.formula_votes[side].append(offset)
                if self.side_formula_ready(side):
                    self.offsets[side] = self.ocr._region_offsets[side] = offset
                break

    def _scores(self, image: np.ndarray, side: Side, offsets: list[tuple[int, int]]) -> np.ndarray:
        hint = self.entry_offsets.get(side)
        if hint in offsets and hint != offsets[CENTER]:
            # 入口を通過した後も試合側の画像で再確認し、通常枠で読める場合は従来の全候補を比べる。
            center, shifted = self.ocr.digit_alignment_scores(image, side, [offsets[CENTER], hint])
            if center == 0 and shifted >= MIN_MEAN:
                scores = np.zeros(len(offsets))
                scores[offsets.index(hint)] = shifted
                return scores
        return self.ocr.digit_alignment_scores(image, side, offsets)

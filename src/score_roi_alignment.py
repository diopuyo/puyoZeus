"""起動時だけ式の有効コマを集め、得点・式の共通枠を固定する。"""
from __future__ import annotations

import os

import cv2
import numpy as np

from src.score_ocr import (
    ScoreOcr, Side, SCORE_1P_REGION, SCORE_2P_REGION, DIGIT_TOP,
    DIGIT_HEIGHT, DIGIT_WIDTH, DIGIT_LEFTS_1P, DIGIT_LEFTS_2P,
    FORMULA_MULT_CELL_INDEX, FORMULA_MULT_NCC_MIN, _ensure_1080p,
    _to_gray, parse_formula_cells,
)

SEARCH_RADIUS = 6
SAMPLE_HZ = 5
FORMULA_SAMPLES = 12
# ×の固定窓での相関: 読取可能域0.88～0.92と欠損域約0.70の間。
# 式の有効判定0.70とは別の移動許可境界。回帰結果で調整しない。
FIXED_ROI_NCC_MIN = 0.80
TIE_ATOL = 1e-6
SIDES: tuple[Side, ...] = ('1P', '2P')
CANDIDATES = tuple((dx, dy) for dy in range(-SEARCH_RADIUS, SEARCH_RADIUS+1)
                   for dx in range(-SEARCH_RADIUS, SEARCH_RADIUS+1))
ZERO_OFFSET_INDEX = CANDIDATES.index((0, 0))
# W73 (11/23): 式を撃たない側でも、試合中ずっと出ている得点の 8 桁で枠を合わせる (旗、既定 OFF)。
# 39_02・c121_04 の実測: 正しい位置の 8 桁の確からしさの平均 0.91〜0.96・最小 0.84 以上、1 ピクセルずれた (0,0) は平均 0.61〜0.90。
DIGIT_WARMUP_ENV = 'PUYO_SCORE_ROI_DIGIT_WARMUP'
DIGIT_BACKOFF_ENV = 'PUYO_DIGIT_WARMUP_BACKOFF'
DIGIT_BACKOFF_FAILURES = 5  # 連続で採れない間だけ、片側ごとに走査を間引く。
DIGIT_BACKOFF_HZ = 1
RECHECK_INTERVAL = 0.5
RECHECK_SAMPLES = 3
DIGIT_RADIUS = 2
DIGIT_SAMPLES = 12
DIGIT_SAMPLE_MEAN_MIN = 0.90   # 一番よい位置の 8 桁の平均がこれ未満のコマは使わない (式・演出・試合外)
DIGIT_SAMPLE_CELL_MIN = 0.80   # 一番よい位置の 8 桁の最小がこれ未満のコマは使わない
DIGIT_CANDIDATES = tuple((dx, dy) for dy in range(-DIGIT_RADIUS, DIGIT_RADIUS+1)
                         for dx in range(-DIGIT_RADIUS, DIGIT_RADIUS+1))


def select_offset(scores: np.ndarray) -> tuple[int, int]:
    """平均NCC最大、同点は移動量・横移動量が最小の候補を選ぶ。"""
    best = float(np.max(scores))
    tied = [p for p, score in zip(CANDIDATES, scores) if best-score <= TIE_ATOL]
    return min(tied, key=lambda p: (abs(p[0])+abs(p[1]), abs(p[0]), abs(p[1]), p))


def select_final_offset(mean_scores: np.ndarray) -> tuple[int, int]:
    """固定枠で十分読める場合は、より高い相関の候補があっても動かさない。"""
    if mean_scores[ZERO_OFFSET_INDEX] >= FIXED_ROI_NCC_MIN:
        return (0, 0)
    return select_offset(mean_scores)


def candidate_scores(frame: np.ndarray, side: Side, ocr: ScoreOcr) -> np.ndarray:
    """各候補と同じ照合窓を、広げた×セルのNCCマップ一枚から得る。
    画像なし方式の OCR は切り抜きの × を持たないので、× らしさの判定器で各位置の点数を出す (11/14)。"""
    by_model = getattr(ocr, 'multiply_scores_at_offsets', None)
    if by_model is not None:
        return np.asarray(by_model(frame, side, CANDIDATES), dtype=float)
    template = ocr._mult_template_gray
    if template is None:
        return np.zeros(len(CANDIDATES))
    region = SCORE_1P_REGION if side == '1P' else SCORE_2P_REGION
    lefts = DIGIT_LEFTS_1P if side == '1P' else DIGIT_LEFTS_2P
    y, x = region[0]+DIGIT_TOP, region[2]+lefts[FORMULA_MULT_CELL_INDEX]
    radius = SEARCH_RADIUS
    cell = _to_gray(frame[y-radius:y+DIGIT_HEIGHT+radius,
                          x-radius:x+DIGIT_WIDTH+radius])
    height, width = DIGIT_HEIGHT-template.shape[0]+1, DIGIT_WIDTH-template.shape[1]+1
    if height <= 0 or width <= 0:
        return np.zeros(len(CANDIDATES))
    scores = cv2.matchTemplate(cell, template, cv2.TM_CCOEFF_NORMED)
    return np.array([scores[dy+radius:dy+radius+height,
                            dx+radius:dx+radius+width].max() for dx, dy in CANDIDATES])


def select_digit_offset(mean_scores: np.ndarray) -> tuple[int, int]:
    """8 桁の平均が最大の位置 (同じ値なら動かす量の少ない位置)。
    数字は横 1 ピクセルの差に鈍く、差 0.005 以内を同点に扱うと式の × が正しく読める位置を外した
    (11/23、39_01 の 1P・c142_03 の 2P: 差 0.003 で (0,-1) を選び、式の × らしさは (-1,-1) 0.86 / (0,-1) 0.67)。
    26 本 52 か所で、素直な最大は式で決めた位置と 51/51 一致 (残り 1 か所は式が 12 枚たまらなかった側)。"""
    best = float(np.max(mean_scores))
    tied = [p for p, score in zip(DIGIT_CANDIDATES, mean_scores) if best-score <= TIE_ATOL]
    return min(tied, key=lambda p: (abs(p[0])+abs(p[1]), abs(p[0]), abs(p[1]), p))


class ScoreRoiAlignment:
    """試合を跨いで保持する入力単位の較正。証拠不足では永久に固定枠。"""

    def __init__(self, ocr: ScoreOcr) -> None:
        self.ocr = ocr
        self.counts = {side: 0 for side in SIDES}
        self.sums = {side: np.zeros(len(CANDIDATES)) for side in SIDES}
        self.offsets = {side: (0, 0) for side in SIDES}
        self.last_sample = float('-inf')
        self.digit_warmup = os.environ.get(DIGIT_WARMUP_ENV, '0') == '1'
        self.digit_counts = {side: 0 for side in SIDES}
        self.digit_sums = {side: np.zeros(len(DIGIT_CANDIDATES)) for side in SIDES}
        self.digit_backoff = os.environ.get(DIGIT_BACKOFF_ENV, '0') == '1'
        self.digit_failures = {side: 0 for side in SIDES}
        self.last_digit_sample = {side: float('-inf') for side in SIDES}
        self._last_recheck = float('-inf')
        self._proposals: dict[Side, list[tuple[int, int]]] = {side: [] for side in SIDES}

    def recheck_input(self, frame: np.ndarray, stamp: float,
                      entry_offsets: dict[Side, tuple[int, int]]) -> None:
        """入口を通った画像で旧位置が読めず、別の位置で続けて読めれば再較正する。"""
        if self._last_recheck <= stamp < self._last_recheck + RECHECK_INTERVAL:
            return
        self._last_recheck = stamp
        for side, previous in self.offsets.items():
            candidates = [(0, 0)]
            hint = entry_offsets.get(side, (0, 0))
            if hint != (0, 0):
                candidates.append(hint)
            proposals = self._proposals[side]
            if candidates == [previous] or self._readable(frame, side, previous):
                proposals.clear()
                continue
            candidate = next((p for p in candidates if p != previous and self._readable(frame, side, p)), None)
            if not proposals or candidate != proposals[-1]:
                proposals.clear()
            if candidate is not None:
                proposals.append(candidate)
            if len(proposals) == RECHECK_SAMPLES:
                self._restart_side(side, proposals[-1])
                proposals.clear()

    def _readable(self, frame: np.ndarray, side: Side, offset: tuple[int, int]) -> bool:
        value, _, _, confs = self.ocr.read_side_detail_at_offset(frame, side, *offset)
        return value is not None and float(np.mean(confs)) >= DIGIT_SAMPLE_CELL_MIN

    def _restart_side(self, side: Side, offset: tuple[int, int]) -> None:
        self.counts[side] = self.digit_counts[side] = self.digit_failures[side] = 0
        self.sums[side].fill(0)
        self.digit_sums[side].fill(0)
        self.last_digit_sample[side] = float('-inf')
        self.offsets[side] = self.ocr._region_offsets[side] = offset
        auto = getattr(self.ocr, '_auto_align', None)
        if auto is not None:
            auto.forget_input_side(side)

    @property
    def ready(self) -> bool:
        return all(self._done(side) for side in SIDES)

    def side_ready(self, side: Side) -> bool:
        """その側の枠が決まったか (式の見本か、W73 の旗の数字の見本で)。式の門 (src/chain_formula_gate.py) が使う。"""
        return self._done(side)

    def side_formula_ready(self, side: Side) -> bool:
        """有効な式の見本で、この側の枠が決まったか。"""
        return self._formula_done(side)

    def _done(self, side: Side) -> bool:
        return self.counts[side] == FORMULA_SAMPLES or self.digit_counts[side] == DIGIT_SAMPLES

    def _formula_done(self, side: Side) -> bool:
        return self.counts[side] == FORMULA_SAMPLES

    def observe(self, frame: np.ndarray, time_sec: float) -> None:
        """得点読取りより前に呼ぶ。式の見本で確定した側は以後探索しない。
        数字で仮に決めた側 (W73 の旗) も、式の見本が 12 枚たまるまで式は取り続け、たまったら式の決め方で決め直す
        (旗なしと同じ最終の位置。数字は横 1 ピクセルに鈍いので、式の × で確かめる)。旗なしでは ready と同じ条件。"""
        if all(self._formula_done(side) for side in SIDES) or time_sec-self.last_sample < 1/SAMPLE_HZ-TIE_ATOL:
            return
        self.last_sample = time_sec
        frame = _ensure_1080p(frame)
        if frame is None:
            return
        for side in SIDES:
            if self._formula_done(side):
                continue
            took = self._sample(frame, side)
            if not took and self.digit_warmup and self.digit_counts[side] < DIGIT_SAMPLES:
                self._sample_digits_with_backoff(frame, side, time_sec)

    def _sample_digits_with_backoff(self, frame: np.ndarray, side: Side, time_sec: float) -> None:
        """不採用が続く側だけ間引き、採用できた次の走査から通常の頻度へ戻す。"""
        if not self.digit_backoff:
            self._sample_digits(frame, side)
            return
        hz = DIGIT_BACKOFF_HZ if self.digit_failures[side] >= DIGIT_BACKOFF_FAILURES else SAMPLE_HZ
        if time_sec - self.last_digit_sample[side] < 1 / hz - TIE_ATOL:
            return
        self.last_digit_sample[side] = time_sec
        before = self.digit_counts[side]
        self._sample_digits(frame, side)
        self.digit_failures[side] = 0 if self.digit_counts[side] > before else self.digit_failures[side] + 1

    def _sample(self, frame: np.ndarray, side: Side) -> bool:
        scores = candidate_scores(frame, side, self.ocr)
        if float(scores.max()) < FORMULA_MULT_NCC_MIN:
            return False
        dx, dy = select_offset(scores)
        _, _, labels, confs = self.ocr.read_side_detail_at_offset(frame, side, dx, dy)
        if not parse_formula_cells(labels, confs, float(scores.max())).valid:
            return False
        self.sums[side] += scores
        self.counts[side] += 1
        if self.counts[side] == FORMULA_SAMPLES:
            self.offsets[side] = select_final_offset(self.sums[side]/FORMULA_SAMPLES)
            self.ocr._region_offsets[side] = self.offsets[side]
        return True

    def _sample_digits(self, frame: np.ndarray, side: Side) -> None:
        """得点の 8 桁の確からしさの平均を位置ごとに足す。12 枚で一番よい位置に決める (W73)。"""
        batch = getattr(self.ocr, 'read_side_details_at_offsets', None)
        reads = (batch(frame, side, DIGIT_CANDIDATES) if batch is not None else
                 [self.ocr.read_side_detail_at_offset(frame, side, dx, dy) for dx, dy in DIGIT_CANDIDATES])
        means = np.array([float(np.mean(confs)) for _, _, _, confs in reads])
        _, _, labels, confs = reads[int(np.argmax(means))]
        if (float(means.max()) < DIGIT_SAMPLE_MEAN_MIN or min(confs) < DIGIT_SAMPLE_CELL_MIN
                or any(label is None for label in labels)):
            return
        self.digit_sums[side] += means
        self.digit_counts[side] += 1
        if self.digit_counts[side] == DIGIT_SAMPLES:
            self.offsets[side] = select_digit_offset(self.digit_sums[side]/DIGIT_SAMPLES)
            self.ocr._region_offsets[side] = self.offsets[side]

    def status(self) -> dict:
        """表示専用の状態。認識や評価の完了待ち条件にはしない。"""
        return {side: dict(ready=self._done(side),
                           samples=self.counts[side], offset=list(self.offsets[side]),
                           **({'digit_samples': self.digit_counts[side]} if self.digit_warmup else {}))
                for side in SIDES}

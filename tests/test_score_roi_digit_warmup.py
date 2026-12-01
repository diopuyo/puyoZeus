"""得点の 8 桁で得点の欄の枠を合わせる旗 (W73、2026-11-23) の試験。"""
import numpy as np
import pytest

from src.score_roi_alignment import (CANDIDATES, DIGIT_CANDIDATES, DIGIT_SAMPLES, FORMULA_SAMPLES, ScoreRoiAlignment,
                                     select_digit_offset)

FRAME = np.zeros((1080, 1920, 3), dtype=np.uint8)


class FakeOcr:
    """式は出ていない。得点の 8 桁の確からしさは位置ごとに決めた値を返す。"""

    def __init__(self, means: dict, default: float = 0.6, full: bool = True) -> None:
        self.means, self.default, self.full = means, default, full
        self._region_offsets = {'1P': (0, 0), '2P': (0, 0)}

    def multiply_scores_at_offsets(self, frame, side, candidates):
        return [0.0] * len(candidates)

    def read_side_detail_at_offset(self, frame, side, dx, dy):
        mean = self.means.get((side, dx, dy), self.default)
        labels = (0,) * 8 if self.full else (0,) * 7 + (None,)
        return 0, mean, labels, (mean,) * 8


def run(align: ScoreRoiAlignment, frames: int) -> None:
    for i in range(frames):
        align.observe(FRAME, i * 0.2)


@pytest.fixture
def warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('PUYO_SCORE_ROI_DIGIT_WARMUP', '1')


def test_flag_off_keeps_fixed_roi(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('PUYO_SCORE_ROI_DIGIT_WARMUP', raising=False)
    ocr = FakeOcr({('2P', -1, -1): 0.95})
    align = ScoreRoiAlignment(ocr)
    run(align, 30)
    assert ocr._region_offsets['2P'] == (0, 0) and not align.ready
    assert 'digit_samples' not in align.status()['2P']


def test_moves_misaligned_side_after_twelve_samples(warmup: None) -> None:
    ocr = FakeOcr({('2P', -1, -1): 0.95, ('2P', 0, 0): 0.85, ('1P', 0, 0): 0.95})
    align = ScoreRoiAlignment(ocr)
    run(align, DIGIT_SAMPLES - 1)
    assert ocr._region_offsets['2P'] == (0, 0) and not align.status()['2P']['ready']
    run_more = DIGIT_SAMPLES
    for i in range(DIGIT_SAMPLES - 1, run_more):
        align.observe(FRAME, i * 0.2)
    assert ocr._region_offsets['2P'] == (-1, -1)
    assert ocr._region_offsets['1P'] == (0, 0)
    assert align.ready and align.status()['2P']['offset'] == [-1, -1]


def test_poor_frames_are_not_counted(warmup: None) -> None:
    ocr = FakeOcr({('2P', -1, -1): 0.88})  # 一番よい位置でも平均 0.90 未満 (式・演出)
    align = ScoreRoiAlignment(ocr)
    run(align, 40)
    assert align.status()['2P']['digit_samples'] == 0 and ocr._region_offsets['2P'] == (0, 0)


def test_missing_digit_frames_are_not_counted(warmup: None) -> None:
    ocr = FakeOcr({('2P', -1, -1): 0.95}, full=False)
    align = ScoreRoiAlignment(ocr)
    run(align, 40)
    assert align.status()['2P']['digit_samples'] == 0


def test_close_scores_take_the_best() -> None:
    """数字は横 1 ピクセルに鈍い。差 0.003 でも一番の位置を取る (11/23、39_01 の 1P の実測の値)。"""
    scores = np.full(len(DIGIT_CANDIDATES), 0.5)
    scores[DIGIT_CANDIDATES.index((-1, -1))] = 0.9616
    scores[DIGIT_CANDIDATES.index((0, -1))] = 0.9587
    assert select_digit_offset(scores) == (-1, -1)


def test_exact_tie_prefers_smaller_move() -> None:
    scores = np.full(len(DIGIT_CANDIDATES), 0.5)
    scores[DIGIT_CANDIDATES.index((0, 0))] = 0.95
    scores[DIGIT_CANDIDATES.index((1, 0))] = 0.95
    assert select_digit_offset(scores) == (0, 0)


class FormulaLaterOcr(FakeOcr):
    """formula=True の間は式 40×1 が出ていて、× らしさは (-1,-1) が一番。"""

    formula = False

    def multiply_scores_at_offsets(self, frame, side, candidates):
        if not self.formula:
            return [0.0] * len(candidates)
        return [0.9 if c == (-1, -1) else 0.5 for c in candidates]

    def read_side_detail_at_offset(self, frame, side, dx, dy):
        if not self.formula:
            return super().read_side_detail_at_offset(frame, side, dx, dy)
        return 40, 0.9, (None, None, 4, 0, None, None, None, 1), (0.0, 0.0, 0.95, 0.95, 0.0, 0.0, 0.0, 0.95)


def test_formula_samples_redecide_after_digits(warmup: None) -> None:
    """数字で仮に決めた後も式の見本は取り続け、12 枚で式の決め方に置き換える (旗なしと同じ最終の位置)。"""
    ocr = FormulaLaterOcr({('2P', 0, -1): 0.95, ('1P', 0, 0): 0.95})
    align = ScoreRoiAlignment(ocr)
    run(align, DIGIT_SAMPLES)
    assert ocr._region_offsets['2P'] == (0, -1) and align.ready
    ocr.formula = True
    for i in range(DIGIT_SAMPLES, DIGIT_SAMPLES + FORMULA_SAMPLES):
        align.observe(FRAME, i * 0.2)
    assert ocr._region_offsets['2P'] == (-1, -1) and align.status()['2P']['samples'] == FORMULA_SAMPLES
    for i in range(DIGIT_SAMPLES + FORMULA_SAMPLES, DIGIT_SAMPLES + FORMULA_SAMPLES + 5):
        align.observe(FRAME, i * 0.2)
    assert align.status()['2P']['samples'] == FORMULA_SAMPLES   # 式で決めた側はもう取らない


def test_flag_off_samples_like_before(monkeypatch: pytest.MonkeyPatch) -> None:
    """旗なしは式の見本だけ。12 枚で決まり、以後は取らない。"""
    monkeypatch.delenv('PUYO_SCORE_ROI_DIGIT_WARMUP', raising=False)
    ocr = FormulaLaterOcr({})
    ocr.formula = True
    align = ScoreRoiAlignment(ocr)
    run(align, FORMULA_SAMPLES + 5)
    assert align.ready and ocr._region_offsets == {'1P': (-1, -1), '2P': (-1, -1)}
    assert align.status()['1P']['samples'] == FORMULA_SAMPLES and len(CANDIDATES) == 169

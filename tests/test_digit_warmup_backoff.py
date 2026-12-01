"""既定OFFの間引き、側別の失敗数、採用後の5Hz復帰を確かめる。"""
import numpy as np
import pytest

from src.score_roi_alignment import (
    DIGIT_BACKOFF_ENV, DIGIT_BACKOFF_FAILURES, DIGIT_SAMPLES, ScoreRoiAlignment,
)

FRAME = np.zeros((1080, 1920, 3), dtype=np.uint8)
FRAME_HZ = 30


class ClockOcr:
    """指定時刻からのみ採用できる8桁を返す。"""

    def __init__(self, starts: dict[str, float]) -> None:
        self.starts = starts
        self.time = 0.0
        self.calls = {'1P': [], '2P': []}
        self._region_offsets = {'1P': (0, 0), '2P': (0, 0)}

    def multiply_scores_at_offsets(self, frame: np.ndarray, side: str, candidates: tuple) -> list[float]:
        return [0.0] * len(candidates)

    def read_side_details_at_offsets(self, frame: np.ndarray, side: str, offsets: tuple) -> list[tuple]:
        self.calls[side].append(self.time)
        confidence = 0.95 if self.time >= self.starts[side] else 0.5
        return [(0, confidence, (0,) * 8, (confidence,) * 8) for _ in offsets]


def run(align: ScoreRoiAlignment, seconds: float) -> list[dict]:
    states = []
    for index in range(round(seconds * FRAME_HZ)):
        align.ocr.time = index / FRAME_HZ
        align.observe(FRAME, align.ocr.time)
        states.append(align.status())
    return states


@pytest.mark.parametrize('setting', [None, '0'])
def test_off_matches_previous_observe(monkeypatch: pytest.MonkeyPatch, setting: str | None) -> None:
    monkeypatch.setenv('PUYO_SCORE_ROI_DIGIT_WARMUP', '1')
    if setting is None:
        monkeypatch.delenv(DIGIT_BACKOFF_ENV, raising=False)
    else:
        monkeypatch.setenv(DIGIT_BACKOFF_ENV, setting)
    old = ScoreRoiAlignment(ClockOcr({'1P': 3.0, '2P': 0.0}))
    new = ScoreRoiAlignment(ClockOcr({'1P': 3.0, '2P': 0.0}))
    monkeypatch.setattr(old, '_sample_digits_with_backoff', lambda frame, side, time: old._sample_digits(frame, side))
    assert not new.digit_backoff
    assert run(old, 8) == run(new, 8)
    assert old.ocr.calls == new.ocr.calls
    for side in ('1P', '2P'):
        np.testing.assert_array_equal(old.digit_sums[side], new.digit_sums[side])


def test_failure_threshold_is_per_side_and_acceptance_restores_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('PUYO_SCORE_ROI_DIGIT_WARMUP', '1')
    monkeypatch.setenv(DIGIT_BACKOFF_ENV, '1')
    align = ScoreRoiAlignment(ClockOcr({'1P': 2.0, '2P': 0.0}))
    run(align, 6)
    assert DIGIT_BACKOFF_FAILURES == 5
    assert align.ocr.calls['1P'][:8] == [0.0, 0.2, 0.4, 0.6, 0.8, 1.8, 2.8, 3.0]
    assert align.ocr.calls['2P'] == [index / 5 for index in range(DIGIT_SAMPLES)]
    assert align.digit_counts == {'1P': DIGIT_SAMPLES, '2P': DIGIT_SAMPLES}
    assert align.digit_failures == {'1P': 0, '2P': 0}


def test_backoff_alone_does_not_enable_digit_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('PUYO_SCORE_ROI_DIGIT_WARMUP', raising=False)
    monkeypatch.setenv(DIGIT_BACKOFF_ENV, '1')
    align = ScoreRoiAlignment(ClockOcr({'1P': 0.0, '2P': 0.0}))
    run(align, 3)
    assert align.ocr.calls == {'1P': [], '2P': []}


def test_later_failure_streak_can_backoff_again(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('PUYO_SCORE_ROI_DIGIT_WARMUP', '1')
    monkeypatch.setenv(DIGIT_BACKOFF_ENV, '1')
    align = ScoreRoiAlignment(ClockOcr({'1P': 0.0, '2P': 0.0}))
    run(align, 0.2)
    align.ocr.starts = {'1P': 3.0, '2P': 3.0}
    for index in range(1, 16):
        align.ocr.time = index / 5
        align.observe(FRAME, align.ocr.time)
    assert align.ocr.calls['1P'] == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 2.0, 3.0]
    assert align.digit_failures['1P'] == 0

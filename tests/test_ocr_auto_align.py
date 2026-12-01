"""位置合わせの幾何、採用の条件、誤読監視、旗の既定値を検証する。"""
from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace
import threading
from typing import Any

import cv2
import numpy as np
import pytest

from src import image_free_digit
from src.image_free_digit import ImageFreeScoreOcr
from src.ocr_auto_align import (AutoAlign, CANDIDATES, Evidence, IDENTITY,
                                REQUIRED_SUPPORT, CHECK_INTERVAL, CANDIDATES_PER_FRAME,
                                choose, crop_aligned, evaluate)
from src.score_ocr import _formula_invalid


class ZeroMultiply:
    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.zeros(len(features))


class SyntheticOcr:
    """合成の桁との画素差を信頼度にして、校正器の幾何だけを測る。"""

    def __init__(self, template: np.ndarray) -> None:
        self.template = template.reshape(-1).astype(float) / 255
        self._student = {'multiply': ZeroMultiply()}
        self._region_offsets = {'1P': (0, 0), '2P': (0, 0)}
        self.batch_sizes: list[int] = []

    def _labels_and_confidences(self, features: np.ndarray) -> tuple:
        self.batch_sizes.append(len(features))
        error = np.mean((features - self.template) ** 2, axis=1)
        return np.ones(len(features), dtype=int), np.exp(-30 * error)

    def _assemble_digits(self, labels: np.ndarray, confs: np.ndarray) -> tuple:
        return (11111111, float(min(confs)), tuple(labels), tuple(confs))


def synthetic(monkeypatch: pytest.MonkeyPatch, offset: tuple[int, int]) -> tuple:
    template = np.zeros((50, 40, 3), dtype=np.uint8)
    cv2.putText(template, '1', (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (255, 255, 255), 3)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    dx, dy = offset
    for index in range(8):
        x = 355 + index * 40 + dx
        frame[898 + dy:948 + dy, x:x + 40] = template
    monkeypatch.setattr(image_free_digit, 'digit_features',
                        lambda cell: cell.reshape(-1).astype(float) / 255)
    return SyntheticOcr(template), frame


@pytest.mark.parametrize('offset', [(-1, -2), (2, 3), (0, -4), (-4, 0)])
def test_synthetic_offset(monkeypatch: pytest.MonkeyPatch, offset: tuple) -> None:
    ocr, frame = synthetic(monkeypatch, offset)
    values = evaluate(ocr, frame, '1P', CANDIDATES)
    baseline = next(value for value in values if value.transform == IDENTITY)
    assert choose(values, baseline) == (*offset, 1.0)


def test_identity_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    ocr, frame = synthetic(monkeypatch, (0, 0))
    align = AutoAlign()
    for _ in range(65):
        align.roi(ocr, frame.copy(), '1P')
    assert align.sides['1P'].transform == IDENTITY
    assert align.sides['1P'].searches == 0


def test_incremental_search_calibrates_without_large_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    ocr, frame = synthetic(monkeypatch, (-1, -2))
    align = AutoAlign()
    for _ in range((REQUIRED_SUPPORT + 1) * CHECK_INTERVAL):
        align.roi(ocr, frame.copy(), '1P')
    assert align.sides['1P'].transform == (-1, -2, 1.0)
    assert align.sides['1P'].searches == REQUIRED_SUPPORT
    assert max(ocr.batch_sizes) <= CANDIDATES_PER_FRAME * image_free_digit.DIGIT_COUNT


def evidence(transform: tuple, quality: float, score: int | None) -> Evidence:
    return Evidence(transform, quality, score, _formula_invalid('mult'))


@pytest.mark.parametrize('bad', [0, 1234])
def test_zero_or_added_digit_cannot_win(bad: int) -> None:
    base = evidence(IDENTITY, 0.6, 60)
    assert choose([evidence((1, 0, 1.0), 0.99, bad)], base) == IDENTITY


def test_three_samples_required() -> None:
    align = AutoAlign()
    state = align.sides['1P']
    for index in range(REQUIRED_SUPPORT):
        state.baseline = evidence(IDENTITY, 0.6, 60)
        state.evidence = [evidence((-1, -1, 1.0), 0.95, 60)]
        align._finish(state)
        assert state.transform == ((-1, -1, 1.0) if index == REQUIRED_SUPPORT - 1 else IDENTITY)


def detail(score: int | None) -> tuple:
    return (score, 0.95, (0,) * 8, (0.95,) * 8)


def test_guard_rejects_decrease_and_same_frame_does_not_reset() -> None:
    align = AutoAlign()
    state = align.sides['1P']
    state.transform = (-1, -1, 1.0)
    frame = np.zeros((1, 1, 3), dtype=np.uint8)
    assert align.guard('1P', detail(100), detail(100), frame)[0] == 100
    assert align.guard('1P', detail(90), detail(90), frame.copy())[0] is None
    zero = frame.copy()
    for _ in range(4):
        assert align.guard('1P', detail(0), detail(0), zero)[0] is None
    assert state.zero_count == 1
    align.guard('1P', detail(0), detail(0), frame.copy())
    assert align.guard('1P', detail(0), detail(0), frame.copy())[0] == 0


def test_scale_crops_about_roi_center() -> None:
    frame = np.indices((1080, 1920))[1].astype(np.float32)
    roi = crop_aligned(frame, '1P', (0, 0, 1.04))
    assert roi.shape == (65, 320)
    assert float(roi[32, 160]) == pytest.approx(515, abs=0.05)
    assert float(roi[32, 260] - roi[32, 160]) == pytest.approx(104, abs=0.05)


@pytest.mark.parametrize('enabled', [False, True])
def test_flag_default_off(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    monkeypatch.delenv('PUYO_OCR_AUTO_ALIGN', raising=False)
    if enabled:
        monkeypatch.setenv('PUYO_OCR_AUTO_ALIGN', '1')
    shared = SimpleNamespace(model={}, memo=OrderedDict(), lock=threading.Lock())
    monkeypatch.setattr(image_free_digit, '_shared_student', lambda path: shared)
    ocr = ImageFreeScoreOcr()
    assert (ocr._auto_align is not None) == enabled

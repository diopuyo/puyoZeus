"""候補の一括分類を逐次分類とラベル・信頼度の完全一致で比べる。"""
from collections import OrderedDict
from pathlib import Path
import os
import threading

import joblib
import numpy as np
import pytest

from src import image_free_digit as digit
from src.score_roi_alignment import DIGIT_CANDIDATES, DIGIT_SAMPLES, ScoreRoiAlignment

FRAME_SHAPE = (1080, 1920, 3)
SIDES = ('1P', '2P')


class PixelEstimator:
    """セルごとに決まる欠測と確信度で補正の分岐を通す。"""

    def __init__(self, confidence: bool = False) -> None:
        self.confidence = confidence

    def predict(self, features: np.ndarray) -> np.ndarray:
        values = np.abs(features.sum(axis=1))
        return 0.8 + (values % 20) / 100 if self.confidence else (values * 100).astype(int) % 11


@pytest.fixture(autouse=True)
def model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = Path(os.environ['DIGIT_BATCH_TEST_MODEL']) if 'DIGIT_BATCH_TEST_MODEL' in os.environ else tmp_path / 'digit.joblib'
    if 'DIGIT_BATCH_TEST_MODEL' not in os.environ:
        joblib.dump(dict(schema=digit.MODEL_SCHEMA, feature_size=digit.FEATURE_SIZE,
                         labels=PixelEstimator(), confidence=PixelEstimator(True), multiply=PixelEstimator(True)), path)
    monkeypatch.setattr(digit, 'DEFAULT_MODEL', path)


class SequentialOcr(digit.ImageFreeScoreOcr):
    """基点の補正・特徴抽出順をそのまま使う比較対象。"""

    def _predict_digit_cells_uncached(self, cells: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        features = np.stack([digit.digit_features(c) for c in cells])
        labels, confidences = (a.copy() for a in self._labels_and_confidences(features))
        dark = [(i, digit._normalize_dark_digit(c)) for i, c in enumerate(cells)]
        dark = [(i, c) for i, c in dark if c is not cells[i]]
        if dark:
            data = np.stack([digit.digit_features(c) for _, c in dark])
            proposed, scores = self._labels_and_confidences(data)
            for (i, _), value, score in zip(dark, proposed, scores):
                if (value != digit.UNKNOWN_LABEL and value != labels[i] and score >= digit.NCC_MIN_CONFIDENCE
                        and (labels[i] == digit.UNKNOWN_LABEL or score > confidences[i])):
                    labels[i], confidences[i] = value, score
        unknown = np.flatnonzero(labels == digit.UNKNOWN_LABEL)
        if len(unknown):
            groups = [(*digit._occlusion_views(cells[i]), *digit._foreground_views(cells[i]),
                       *digit._alignment_views(cells[i])) for i in unknown]
            features = np.stack([digit.digit_features(v) for g in groups for v in g])
            values, scores = (a.reshape(len(unknown), -1) for a in self._labels_and_confidences(features))
            for i, labels_i, scores_i in zip(unknown, values, scores):
                restored = self._agree_recovery(labels_i, scores_i)
                if restored is not None:
                    labels[i], confidences[i] = restored
        return labels, confidences


def isolated(cls: type[digit.ImageFreeScoreOcr]) -> digit.ImageFreeScoreOcr:
    ocr = cls()
    ocr._digit_memo = OrderedDict()
    ocr._memo_lock = threading.Lock()
    return ocr


@pytest.mark.parametrize('side', SIDES)
@pytest.mark.parametrize('level', [0, 40, 255])
def test_all_candidates_exact(side: str, level: int) -> None:
    rng = np.random.default_rng(74)
    frame = rng.integers(0, level + 1, FRAME_SHAPE, dtype=np.uint8)
    before, after = isolated(SequentialOcr), isolated(digit.ImageFreeScoreOcr)
    expected = [before.read_side_detail_at_offset(frame, side, dx, dy) for dx, dy in DIGIT_CANDIDATES]
    assert after.read_side_details_at_offsets(frame, side, DIGIT_CANDIDATES) == expected
    assert after.read_side_details_at_offsets(frame, side, DIGIT_CANDIDATES) == expected


@pytest.mark.parametrize('frame', [None, np.empty((0, 0, 3)), np.zeros((540, 960, 3), dtype=np.uint8)])
def test_invalid_and_resized_frames(frame: np.ndarray | None) -> None:
    ocr = isolated(digit.ImageFreeScoreOcr)
    offsets = [(0, 0), (10000, 10000), (-10000, -10000), (0, 0)]
    expected = [ocr.read_side_detail_at_offset(frame, '1P', dx, dy) for dx, dy in offsets]
    assert ocr.read_side_details_at_offsets(frame, '1P', offsets) == expected
    assert ocr.read_side_details_at_offsets(frame, '1P', []) == []


def test_identical_pixels_are_classified_once(monkeypatch: pytest.MonkeyPatch) -> None:
    ocr = isolated(digit.ImageFreeScoreOcr)
    calls = []

    def predict(cells: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        calls.append(len(cells))
        return np.zeros(len(cells), dtype=int), np.ones(len(cells))

    monkeypatch.setattr(ocr, '_predict_digit_cells_uncached', predict)
    frame = np.zeros(FRAME_SHAPE, dtype=np.uint8)
    reads = ocr.read_side_details_at_offsets(frame, '1P', DIGIT_CANDIDATES)
    assert len(reads) == len(DIGIT_CANDIDATES)
    assert calls == [1]


@pytest.mark.parametrize('confidence', [0.79, 0.89, 0.90, 0.95])
def test_sample_acceptance_and_final_offset_exact(monkeypatch: pytest.MonkeyPatch, confidence: float) -> None:
    monkeypatch.setenv('PUYO_SCORE_ROI_DIGIT_WARMUP', '1')
    before, after = isolated(SequentialOcr), isolated(digit.ImageFreeScoreOcr)
    monkeypatch.setattr(before, 'read_side_details_at_offsets', None)

    def predict(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(len(features), dtype=int), np.full(len(features), confidence)

    for ocr in (before, after):
        monkeypatch.setattr(ocr, '_labels_and_confidences', predict)
    old, new = ScoreRoiAlignment(before), ScoreRoiAlignment(after)
    frame = np.zeros(FRAME_SHAPE, dtype=np.uint8)
    for _ in range(DIGIT_SAMPLES):
        for side in SIDES:
            old._sample_digits(frame, side)
            new._sample_digits(frame, side)
        assert old.status() == new.status()
        for side in SIDES:
            np.testing.assert_array_equal(old.digit_sums[side], new.digit_sums[side])
    assert before._region_offsets == after._region_offsets

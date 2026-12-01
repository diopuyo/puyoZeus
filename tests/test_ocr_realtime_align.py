"""置換時の排他、探索予算、シーン変更、低信頼度保持を確認する。"""
from types import SimpleNamespace

import numpy as np
import pytest

from src import ocr_realtime_align as realtime
from src.ocr_auto_align import IDENTITY, REQUIRED_SUPPORT
from src.ocr_realtime_align import RealtimeAutoAlign
from tests.test_ocr_auto_align import synthetic


def test_scene_change_realigns(monkeypatch: pytest.MonkeyPatch) -> None:
    ocr, original = synthetic(monkeypatch, (0, 0))
    _, moved = synthetic(monkeypatch, (1, 2))
    align = RealtimeAutoAlign()
    for _ in range(40):
        align.roi(ocr, original.copy(), '1P')
    assert align.sides['1P'].support == REQUIRED_SUPPORT
    assert align.sides['1P'].searches == 0
    for _ in range(600):
        align.roi(ocr, moved.copy(), '1P')
        if align.sides['1P'].transform == (1, 2, 1.0):
            break
    assert align.sides['1P'].transform == (1, 2, 1.0)
    assert max(ocr.batch_sizes) == 8
    assert align.scene_changes >= 1


def test_budget_does_not_start_another_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    ocr, frame = synthetic(monkeypatch, (1, 2))
    align = RealtimeAutoAlign()
    clock = [0.0]
    original = realtime.evaluate

    def measured(*args: object) -> list:
        result = original(*args)
        clock[0] += 0.0008
        return result

    monkeypatch.setattr(realtime, 'evaluate', measured)
    monkeypatch.setattr(realtime.time, 'perf_counter', lambda: clock[0])
    align.roi(ocr, frame, '1P')
    assert len(align.sides['1P'].evidence) == 0
    assert align.budget_yields == 1


@pytest.mark.parametrize('seconds', [0.0003, 0.002, 0.004])
def test_budget_is_shared_across_both_sides(monkeypatch: pytest.MonkeyPatch,
                                          seconds: float) -> None:
    ocr, frame = synthetic(monkeypatch, (1, 2))
    ocr._region_offsets['2P'] = (0, 0)
    align = RealtimeAutoAlign()
    clock = [0.0]
    original = realtime.evaluate

    def measured(*args: object) -> list:
        result = original(*args)
        clock[0] += seconds
        return result

    monkeypatch.setattr(realtime, 'evaluate', measured)
    monkeypatch.setattr(realtime.time, 'perf_counter', lambda: clock[0])
    for side in ('1P', '2P'):
        align.roi(ocr, frame, side)
    if seconds > realtime.SEARCH_BUDGET_SEC:
        assert align.frame_calls == 1
    else:
        assert align.frame_calls > 1
        assert align.frame_seconds <= realtime.FRAME_BUDGET_SEC
    assert align.atomic_overruns == int(seconds > realtime.FRAME_BUDGET_SEC)


@pytest.mark.parametrize('side', ['1P', '2P'])
def test_small_snapshot_preserves_all_candidate_pixels(side: str) -> None:
    from src.ocr_auto_align import CANDIDATES, crop_aligned
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    offsets = {side: (3, -2)}
    sample, origin = realtime.search_sample(SimpleNamespace(_region_offsets=offsets), frame, side)
    adjusted = tuple(value - start for value, start in zip(offsets[side], origin))
    for candidate in CANDIDATES:
        expected = crop_aligned(frame, side, candidate, offsets[side])
        actual = crop_aligned(sample, side, candidate, adjusted)
        assert np.array_equal(expected, actual), candidate
    assert sample.nbytes < frame.nbytes / 20
    saved = sample.copy()
    frame[:] = 0
    assert np.array_equal(saved, sample)


@pytest.mark.parametrize('support', [0, REQUIRED_SUPPORT])
def test_low_confidence_is_missing_after_scene_change(support: int) -> None:
    align = RealtimeAutoAlign()
    align.sides['1P'].support = support
    detail = (51, 0.55, (0,) * 8, (0.55,) * 8)
    result = align.pending_detail('1P', detail)
    assert result[0] is None
    assert result[2:] == detail[2:]


@pytest.mark.parametrize('enabled', [False, True])
def test_pipeline_preserves_initial_alignment(enabled: bool) -> None:
    from src.board import Board
    from src.recognition_pipeline import RecognitionPipeline
    from src.score_ocr import ScoreOcr
    from tests.test_recognition_pipeline import _StubImageReader, _StubMatchDetector
    ocr = ScoreOcr({i: np.zeros((50, 40), dtype=np.uint8) for i in range(10)})
    ocr._auto_align = RealtimeAutoAlign() if enabled else None
    pipe = RecognitionPipeline(_StubImageReader(Board(), Board()), _StubMatchDetector(),
                               score_ocr=ocr, enable_score_roi_alignment=True)
    assert pipe._score_roi_alignment is not None
    if enabled:
        assert ocr._auto_align.bootstrap is pipe._score_roi_alignment


def test_same_frame_only_searches_once(monkeypatch: pytest.MonkeyPatch) -> None:
    ocr, frame = synthetic(monkeypatch, (1, 2))
    align = RealtimeAutoAlign()
    align.roi(ocr, frame, '1P')
    calls = len(ocr.batch_sizes)
    for _ in range(5):
        align.roi(ocr, frame, '1P')
    assert len(ocr.batch_sizes) == calls
    assert align.sides['1P'].count == 1


@pytest.mark.parametrize('enabled', [False, True])
def test_main_and_b3_share_only_when_enabled(enabled: bool) -> None:
    from src.phase_j.live_score_share import share_aligned_ocr
    main = SimpleNamespace(_auto_align=RealtimeAutoAlign() if enabled else None)
    other = SimpleNamespace()
    observation = SimpleNamespace(ocr=other)
    share_aligned_ocr(SimpleNamespace(_score_ocr=main), observation)
    assert observation.ocr is (main if enabled else other)


def test_pending_score_keeps_tracker_and_ex_previous_value() -> None:
    from src.score_ocr import ScoreTracker
    from src.phase_j.live_ex_ledger import ObsLedger
    align = RealtimeAutoAlign()
    tracker = ScoreTracker('1P', SimpleNamespace())
    tracker._apply_read(44)
    ledger = ObsLedger()
    ledger._adopt_score(0, 44, 1.0)
    ledger._adopt_score(0, 44, 1.1)
    for score in (50, 51):
        missing = align.pending_detail('1P', (score, 0.55, (), ()))[0]
        tracker._apply_read(missing)
        assert tracker.last_score == 44
        ledger._adopt_score(0, missing, 1.2)
        assert ledger.st[0].adopted == 44


def test_same_frame_detail_cache_is_shared_and_new_frame_is_read() -> None:
    from src.image_free_digit import ImageFreeScoreOcr
    from src.phase_j.live_score_share import share_aligned_ocr
    ocr = ImageFreeScoreOcr.__new__(ImageFreeScoreOcr)
    ocr._auto_align = RealtimeAutoAlign()
    ocr._auto_align.sides['1P'].next_check = 1000
    ocr._region_offsets = {'1P': (0, 0)}
    ocr._avg_min_confidence = 0.5
    calls = []

    def predict(cells: list) -> tuple:
        calls.append(len(cells))
        return np.ones(8, dtype=int), np.full(8, 0.99)

    ocr._predict_digit_cells = predict
    observation = SimpleNamespace(ocr=None)
    share_aligned_ocr(SimpleNamespace(_score_ocr=ocr), observation)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    expected = ocr.read_side_detail(frame, '1P')
    assert observation.ocr.read_side_detail(frame, '1P') == expected
    assert calls == [8]
    assert observation.ocr.read_side_detail(frame.copy(), '1P') == expected
    assert calls == [8, 8]


def test_search_sample_owns_its_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    ocr, frame = synthetic(monkeypatch, (1, 2))
    align = RealtimeAutoAlign()
    align.roi(ocr, frame, '1P')
    sample = align.sides['1P'].sample
    assert sample is not None
    expected = sample.copy()
    frame[:] = 0
    assert np.array_equal(sample, expected)


def test_small_quality_loss_requires_two_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.test_ocr_auto_align import evidence
    align = RealtimeAutoAlign()
    state = align.sides['1P']
    state.support = REQUIRED_SUPPORT
    align.qualities['1P'] = 0.83
    monkeypatch.setattr(realtime, 'evaluate', lambda *args: [evidence(IDENTITY, 0.81, 44)])
    monkeypatch.setattr(align, '_advance', lambda *args: None)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    state.count = 1
    ocr = SimpleNamespace(_region_offsets={'1P': (0, 0)})
    align._observe(ocr, frame, '1P', state)
    assert state.searches == 0
    state.count = state.next_check
    align._observe(ocr, frame.copy(), '1P', state)
    assert state.searches == 1
    assert state.support == 0


def test_formula_cache_requires_same_frame_and_digit_inputs() -> None:
    from src.image_free_digit import ImageFreeScoreOcr
    from src.score_ocr import _formula_invalid
    ocr = ImageFreeScoreOcr.__new__(ImageFreeScoreOcr)
    ocr._auto_align = RealtimeAutoAlign()
    ocr._auto_align.sides['1P'].next_check = 1000
    ocr._region_offsets = {'1P': (0, 0)}
    calls = []

    def parse(*args: object) -> object:
        calls.append(1)
        return _formula_invalid('mult')

    ocr._parse_formula = parse
    ocr._match_mult_cell = lambda *args: 0.0
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    first = ocr.read_formula_side(frame, '1P', (0,) * 8, (0.99,) * 8)
    assert ocr.read_formula_side(frame, '1P', (0,) * 8, (0.99,) * 8) is first
    assert len(calls) == 1
    ocr.read_formula_side(frame, '1P', (1,) * 8, (0.99,) * 8)
    assert len(calls) == 2
    ocr.read_formula_side(frame.copy(), '1P', (1,) * 8, (0.99,) * 8)
    assert len(calls) == 3

"""軽量化でも探索窓・盤面正規化・観測の独立性が変わらないことを確かめる。"""
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src.board import Board
from src.chain import ChainSimulator
from src import chain_boundary_visual as visual
from src.chain_start_board import ChainStartBoard
from src.next_slide_detector import NextSlideDetector

NCC_ABSOLUTE_TOLERANCE = 5e-5
CHANNEL_VALUES = 256


def reference_eyes(frame: np.ndarray, side: str) -> list[int | None]:
    """列ごとの旧計算を、まとめた計算の独立な比較対象にする。"""
    found = []
    height, width = visual.EYE_TEMPLATE_SHAPE
    for col in range(visual.COLUMNS):
        left = visual.FIELD_LEFT[side] + visual.CELL_WIDTH * col
        roi = frame[visual.FIELD_TOP:visual.FIELD_TOP+visual.EYE_SEARCH_HEIGHT,
                    left:left+visual.CELL_WIDTH]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        scores = cv2.matchTemplate(gray, visual.EYE_TEMPLATE, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        saturation = cv2.cvtColor(roi[y:y+height, x:x+width], cv2.COLOR_BGR2HSV)[:, :, 1]
        found.append(y if score >= visual.EYE_MATCH_MIN
                     and saturation.mean() < visual.EYE_MAX_SATURATION else None)
    return found


@pytest.mark.parametrize('side', ['1P', '2P'])
@pytest.mark.parametrize('shift_x', [0, 12, 13, 40, 63])
def test_batched_eyes_preserve_column_edges(side: str, shift_x: int) -> None:
    frame = np.zeros((*visual.FRAME_SHAPE, 3), dtype=np.uint8)
    height, width = visual.EYE_TEMPLATE_SHAPE
    for col in range(visual.COLUMNS - 1):
        left = visual.FIELD_LEFT[side] + visual.CELL_WIDTH * col + shift_x
        top = visual.FIELD_TOP + col * visual.MOVE_MIN
        frame[top:top+height, left:left+width] = visual.EYE_TEMPLATE[:, :, None]
    expected = reference_eyes(frame, side)
    assert visual.top_eyes(frame, side) == expected
    assert visual.top_eyes(frame, side, entry_only=True) == [
        y if y is not None and y <= visual.ENTRY_MAX_Y else None for y in expected]


@pytest.mark.parametrize('shift_y', [-2, -3, -29, -30, -31, -45, -46])
@pytest.mark.parametrize('side', ['1P', '2P'])
def test_shared_next_search_preserves_both_ranges(side: str, shift_y: int) -> None:
    previous = np.zeros((*visual.FRAME_SHAPE, 3), dtype=np.uint8)
    current = previous.copy()
    rng = np.random.default_rng(20261120)
    half = visual.PATCH_HALF
    for x, y in visual.DNEXT_CENTERS[side]:
        patch = rng.integers(0, 256, (half*2, half*2, 3), dtype=np.uint8)
        previous[y-half:y+half, x-half:x+half] = patch
        current[y-half+shift_y:y+half+shift_y, x-half:x+half] = patch
    expected = any(visual._pair_motion(previous, current, visual.DNEXT_CENTERS[side], up, visual.SEARCH_X)
                   for up in (visual.SEARCH_UP, visual.DNEXT_SEARCH_UP))
    expected |= visual._pair_motion(previous, current, visual.NEXT_CENTERS[side],
                                    visual.NEXT_SEARCH_UP, visual.NEXT_SEARCH_X)
    assert visual.verified_next_motion(previous, current, side, include_upper=True) == expected


def test_identical_top_is_not_reexamined(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = np.zeros((*visual.FRAME_SHAPE, 3), dtype=np.uint8)
    mock = Mock(side_effect=AssertionError('同じ上端を再検査した'))
    monkeypatch.setattr(visual, 'top_eyes', mock)
    assert not visual.incoming_ojama(frame, frame.copy(), '1P', reject_static=True)
    mock.assert_not_called()


@pytest.mark.parametrize('kind', ['texture', 'uniform_template', 'uniform_area', 'dim', 'brightness'])
def test_color_correlation_preserves_channel_normalization(kind: str) -> None:
    rng = np.random.default_rng(20261120)
    side = visual.PATCH_HALF * 2
    area = rng.integers(0, 256, (side+visual.NEXT_SEARCH_UP, side+visual.NEXT_SEARCH_X, 3), dtype=np.uint8)
    patch = area[:side, :side].copy()
    if kind == 'uniform_template':
        patch[:] = [80, 140, 240]
    elif kind == 'uniform_area':
        area[:] = [80, 140, 240]
    elif kind == 'dim':
        area //= 64
        patch //= 64
    elif kind == 'brightness':
        patch = np.minimum(patch.astype(np.int16)+visual.MOVE_MIN, 255).astype(np.uint8)
    expected = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
    actual = visual._color_match_scores(area, patch)
    np.testing.assert_allclose(actual, expected, atol=NCC_ABSOLUTE_TOLERANCE, rtol=0)
    assert cv2.minMaxLoc(actual)[3] == cv2.minMaxLoc(expected)[3]


def test_history_copies_observation_and_reuses_identical_candidates() -> None:
    history = ChainStartBoard()
    board = Board()
    for index in range(6):
        history.push(float(index), board)
    board._grid[-1, :4] = 1
    simulator = Mock(wraps=ChainSimulator())
    found = history.find(SimpleNamespace(trigger_sec=0.0), SimpleNamespace(valid=True, product=40), 6.0, simulator)
    assert found is None
    assert simulator.simulate.call_count == 1
    assert history.simulation is None


def test_deferred_normalization_preserves_selected_board_and_reset() -> None:
    history = ChainStartBoard()
    board = Board()
    board._grid[-1, :4] = 1
    board._grid[0, 0] = 10
    board._grid[1, -1] = 7
    history.push(1.0, board)
    reading, event = SimpleNamespace(valid=True, product=40), SimpleNamespace(trigger_sec=1.0)
    found = history.find(event, reading, 1.1, ChainSimulator())
    assert found is not None
    assert found._grid[0, 0] == 0 and found._grid[1, -1] == 9
    assert history.simulation.chain_count == 1
    history.reset()
    assert history.checked is None and history.simulation is None
    assert history.find(event, reading, 1.2, ChainSimulator()) is None


@pytest.mark.parametrize('blue', [0, 1, 127, 128, 254, 255])
def test_fast_gray_is_bit_identical_for_all_sums(blue: int) -> None:
    red, green = np.meshgrid(np.arange(CHANNEL_VALUES, dtype=np.uint8),
                             np.arange(CHANNEL_VALUES, dtype=np.uint8))
    frame = np.stack([np.full_like(red, blue), green, red], axis=2)
    roi = (0, CHANNEL_VALUES, 0, CHANNEL_VALUES)
    expected = NextSlideDetector._extract_roi_gray(frame, roi)
    actual = NextSlideDetector._extract_roi_gray_fast(frame, roi)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('kind', ['float', 'rgba', 'none', 'invalid_roi'])
def test_fast_gray_preserves_other_inputs(kind: str) -> None:
    frame = np.zeros((visual.PATCH_HALF, visual.PATCH_HALF, 3), dtype=np.uint8)
    roi = (0, visual.PATCH_HALF, 0, visual.PATCH_HALF)
    if kind == 'float':
        frame = frame.astype(np.float32) + np.float32(1 / 3)
    elif kind == 'rgba':
        frame = np.concatenate([frame, frame[:, :, :1]], axis=2)
    elif kind == 'none':
        frame = None
    else:
        roi = (-1, visual.PATCH_HALF, 0, visual.PATCH_HALF)
    expected = NextSlideDetector._extract_roi_gray(frame, roi)
    actual = NextSlideDetector._extract_roi_gray_fast(frame, roi)
    if expected is None:
        assert actual is None
    else:
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('constructor', [False, True])
def test_fast_gray_preserves_slide_result_and_cache(monkeypatch: pytest.MonkeyPatch, constructor: bool) -> None:
    from src import next_slide_detector
    from src.recog_speed_py import ITEM_SLIDE_GRAY
    monkeypatch.setattr(next_slide_detector, 'enabled', lambda name: name == ITEM_SLIDE_GRAY)
    original = NextSlideDetector(side='1P')
    fast = NextSlideDetector(side='1P', fast_gray=constructor)
    previous = np.zeros((*visual.FRAME_SHAPE, 3), dtype=np.uint8)
    rng = np.random.default_rng(20261120)
    buffer_ids = None
    for _ in range(6):
        current = previous.copy()
        for y1, y2, x1, x2 in original._get_rois():
            current[y1:y2, x1:x2] = rng.integers(0, CHANNEL_VALUES, (y2-y1, x2-x1, 3), dtype=np.uint8)
        assert fast.update(previous, current, verify_upper=not constructor) == original.update(previous, current)
        assert fast._gray_cache is not None and original._gray_cache is not None
        for actual, expected in zip(fast._gray_cache[1], original._gray_cache[1]):
            np.testing.assert_array_equal(actual, expected)
        current_ids = [id(value) for value in fast._diff_buffers.values()]
        assert buffer_ids is None or current_ids == buffer_ids
        buffer_ids = current_ids
        previous = current
    fast.reset()
    assert not fast._diff_buffers

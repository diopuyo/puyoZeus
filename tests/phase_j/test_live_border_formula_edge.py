"""外枠1辺と連鎖式の候補。保存した録画の測定値を本体の分岐に通す。"""
from types import SimpleNamespace
from typing import Iterable

import cv2
import numpy as np
import pytest

from src.image_reader import DEFAULT_P1_REGION, DEFAULT_P2_REGION
from src.phase_j.live_border_grace import UnconfirmedBorderPosition, verify_screen
from src.phase_j.live_device import GRID_MARGIN, PuyoScreenVerifier, frame_border_matches
from src.production_config import (DISTRIBUTION_LIVE_BORDER_FORMULA_EDGE,
                                   LIVE_BORDER_FORMULA_EDGE_ENV, RELEASE_LIVE_ENV_DEFAULTS)
from src.score_ocr import ScoreOcr

SIZE = (1920, 1080)
WIDTH, HEIGHT = 384, 720
SIDES = ('1P', '2P')
EDGES = ('top', 'bottom', 'left', 'right')
OUTSIDE_POSITION = 32
COMPLETE = (WIDTH, WIDTH, HEIGHT, HEIGHT)


def lines(lengths: tuple[int, ...], shifted: str = '') -> np.ndarray | None:
    origin = GRID_MARGIN
    result = []
    for edge, length in zip(EDGES, lengths, strict=True):
        delta = (OUTSIDE_POSITION if edge in ('top', 'left') else -OUTSIDE_POSITION) if edge == shifted else 0
        if length == 0:
            continue
        if edge in ('top', 'bottom'):
            y = origin + (HEIGHT if edge == 'bottom' else 0) + delta
            result.append((origin, y, origin+length, y))
        else:
            x = origin + (WIDTH if edge == 'right' else 0) + delta
            result.append((x, origin, x, origin+length))
    return np.asarray(result, dtype=np.int32).reshape(-1,1,4) if result else None


def verifier(monkeypatch: pytest.MonkeyPatch, scores: tuple[int | None, ...], formula: str | None,
             enabled: bool = True, grids: Iterable[SimpleNamespace | None] = (None, None)) -> PuyoScreenVerifier:
    monkeypatch.setenv(LIVE_BORDER_FORMULA_EDGE_ENV, str(int(enabled)))
    monkeypatch.setenv('PUYO_LIVE_SINGLE_SCORE_WITH_BOARDS', '1')
    fake = SimpleNamespace(read_side=lambda _, side: (scores[SIDES.index(side)], 1),
                           read_formula_side=lambda _, side: SimpleNamespace(valid=side==formula))
    monkeypatch.setattr(ScoreOcr, 'load_default', lambda: fake)
    base = PuyoScreenVerifier(relaxed=True, check_feedback=False, allow_entry_alignment=False)
    answers = iter(grids)
    monkeypatch.setattr(base.grid, 'detect', lambda _: next(answers))
    return base


@pytest.mark.parametrize('label,sides,scores,formula,passed', [
    ('W77 f3656', (COMPLETE, (384,384,293,720)), (5705,None), '2P', True),
    ('別の保留 c134_01 f2554', ((384,384,379,720), COMPLETE), (88016,None), '2P', True),
    ('決着 c142_02 f1800', (COMPLETE, (384,0,720,720)), (None,31587), '1P', False),
    ('決着 c142_03 f349', ((384,0,720,720), COMPLETE), (19497,None), '2P', False),
    ('開始39_01 f2266', (COMPLETE, (384,384,407,720)), (0,0), None, False),
    ('操作案内39_01 f424', (COMPLETE, (384,384,330,720)), (0,0), None, False),
    ('切替39_01 f2254', (COMPLETE, (0,0,0,0)), (0,0), None, False),
    ('両盤の不足', ((384,384,350,720), (384,384,720,350)), (None,500), '1P', False),
    ('他方の得点が欠ける', ((384,384,350,720), COMPLETE), (None,None), '1P', False),
])
def test_saved_shape(monkeypatch: pytest.MonkeyPatch, label: str, sides: tuple, scores: tuple,
                     formula: str | None, passed: bool) -> None:
    returned = iter(lines(shape) for shape in sides)
    monkeypatch.setattr(cv2, 'HoughLinesP', lambda *a, **k: next(returned))
    check = verifier(monkeypatch, scores, formula)
    image = np.zeros((*reversed(SIZE),3), dtype=np.uint8)
    assert check(image) is passed, label


@pytest.mark.parametrize('edge', EDGES)
def test_same_position_rule_on_each_edge(monkeypatch: pytest.MonkeyPatch, edge: str) -> None:
    lengths = tuple(n//2 if name == edge else n for n,name in zip(COMPLETE, EDGES, strict=True))
    responses = iter((lines(lengths), lines(lengths, shifted=edge)))
    monkeypatch.setattr(cv2, 'HoughLinesP', lambda *a, **k: next(responses))
    crop = np.zeros((HEIGHT+2*GRID_MARGIN, WIDTH+2*GRID_MARGIN, 3), dtype=np.uint8)
    for expected in (True, False):
        shortfalls: list[bool] = []
        assert not frame_border_matches(crop, WIDTH, HEIGHT, single_in_range_out=shortfalls)
        assert shortfalls == [expected]


def test_flag_off_and_position_unconfirmed(monkeypatch: pytest.MonkeyPatch) -> None:
    assert DISTRIBUTION_LIVE_BORDER_FORMULA_EDGE
    assert RELEASE_LIVE_ENV_DEFAULTS[LIVE_BORDER_FORMULA_EDGE_ENV] == '1'
    raw = np.zeros((*reversed(SIZE),3), dtype=np.uint8)
    cases = [(False, raw, False), (True, UnconfirmedBorderPosition(raw).copy(), False), (True, raw, True)]
    for enabled,image,passed in cases:
        responses = iter((lines(COMPLETE), lines((384,384,293,720))))
        monkeypatch.setattr(cv2, 'HoughLinesP', lambda *a, **k: next(responses))
        check = verifier(monkeypatch, (5705,None), '2P', enabled)
        assert verify_screen(check, image, 0., SIZE, 0) is passed


def test_rejects_invalid_other_grid_position(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cv2, 'HoughLinesP', lambda *a, **k: lines((384,384,350,720)))
    misplaced = SimpleNamespace(top_left=(0,0), bottom_right=(WIDTH+GRID_MARGIN+120,HEIGHT))
    check = verifier(monkeypatch, (None,520), '1P', grids=(None,misplaced))
    assert check.regions == (DEFAULT_P1_REGION, DEFAULT_P2_REGION)
    assert not check(np.zeros((*reversed(SIZE),3), dtype=np.uint8))
    assert check.failure is not None and check.failure.side == '1P'

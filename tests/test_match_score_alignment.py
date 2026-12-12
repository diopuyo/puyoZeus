"""試合単位の固定と、得点8桁の探索を検査する。"""
from types import SimpleNamespace

import numpy as np
import pytest

from src.match_score_alignment import FORMULA_ALIGNMENT_ENV, GRID, MatchScoreAlignment, SIDES
from src.phase_j.live_score_share import share_aligned_ocr
from src.score_ocr import SCORE_1P_REGION, DIGIT_HEIGHT, DIGIT_WIDTH, DIGIT_TOP, ScoreOcr

FRAME = np.zeros((1080, 1920, 3), np.uint8)


class Reader(ScoreOcr):
    def __init__(self) -> None:
        self._region_offsets = dict.fromkeys(SIDES, (0, 0))
        self.target = {'1P': (-8, 6), '2P': (8, -8)}
        self.calls = 0
        self.strength = 0.92

    def digit_alignment_scores(self, frame: np.ndarray, side: str,
                               offsets: list[tuple[int, int]]) -> np.ndarray:
        self.calls += 1
        return np.array([self.strength if p == self.target[side] else 0.0 for p in offsets])


def sample(align: MatchScoreAlignment, start: float, ticks: int = 6) -> None:
    for i in range(ticks):
        align.observe_match(FRAME, start+i/2, start)


def test_formula_alignment_confirms_an_odd_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    class FormulaReader(Reader):
        show_formula = False

        def multiply_scores_at_offsets(self, frame: np.ndarray, side: str,
                                       offsets: tuple[tuple[int, int], ...]) -> np.ndarray:
            return np.array([float(self.show_formula and p == (-1, -1)) for p in offsets])

        def read_side_detail_at_offset(self, frame: np.ndarray, side: str,
                                       dx: int, dy: int) -> tuple:
            return None, 0., (None, None, 4, 0, None, None, None, 1), (1.,)*8

    monkeypatch.setenv(FORMULA_ALIGNMENT_ENV, '1')
    reader = FormulaReader()
    reader.target = dict.fromkeys(SIDES, (0, -1))
    alignment = MatchScoreAlignment(reader)
    sample(alignment, 0)
    assert alignment.offsets == reader.target
    reader.show_formula = True
    for sec in (8., 9.):
        alignment.observe_match(FRAME, sec, 0)
    assert alignment.offsets == reader.target
    alignment.observe_match(FRAME, 10., 0)
    assert all(alignment.side_formula_ready(side) for side in SIDES)
    assert reader._region_offsets == dict.fromkeys(SIDES, (-1, -1))
    alignment.reset()
    assert not any(alignment.side_formula_ready(side) for side in SIDES)
    assert reader._region_offsets == alignment.original


def test_match_freezes_and_next_start_relearns() -> None:
    reader = Reader()
    align = MatchScoreAlignment(reader)
    sample(align, 10)
    first = dict(reader.target)
    assert align.offsets == first
    reader.target = dict.fromkeys(SIDES, (0, 0))
    align.observe_match(FRAME, 14, 10)
    align.observe_match(FRAME, 30, -1)
    assert reader.calls == 6 and reader._region_offsets == first
    sample(align, 40)
    assert reader.calls == 12 and reader._region_offsets == reader.target


def test_weak_digits_timeout_and_reset() -> None:
    reader = Reader()
    reader.strength = 0.50
    align = MatchScoreAlignment(reader)
    sample(align, 0)
    reader.strength = 1.
    align.observe_match(FRAME, 7, 0)
    assert reader.calls == 6 and not any(align.counts.values())
    sample(align, 30)
    align.reset()
    assert reader._region_offsets == dict.fromkeys(SIDES, (0, 0))
    assert not any(align.counts.values())


def test_clean_samples_can_replace_conflicting_first_vote() -> None:
    reader = Reader()
    align = MatchScoreAlignment(reader)
    sample(align, 0, 2)
    reader.target = dict.fromkeys(SIDES, (0, 2))
    for i in range(2, 8):
        align.observe_match(FRAME, i/2, 0)
    assert align.offsets == reader.target


def test_b3_uses_same_frame_and_formula_crop() -> None:
    reader = Reader()
    owner = SimpleNamespace(_match_score_alignment=MatchScoreAlignment(reader), _score_ocr=reader)
    observation = SimpleNamespace(ocr=object())
    share_aligned_ocr(owner, observation)
    assert observation.ocr is reader


def test_template_backend_recovers_at_search_edge() -> None:
    rng = np.random.default_rng(42)
    digits = {i: rng.integers(0, 256, (DIGIT_HEIGHT, DIGIT_WIDTH), dtype=np.uint8) for i in range(10)}
    reader = ScoreOcr(digits)
    frame = np.zeros_like(FRAME)
    y, _, x, _ = SCORE_1P_REGION
    dx, dy = (-8, 8)
    for i in range(8):
        left, top = x+dx+i*DIGIT_WIDTH, y+dy+DIGIT_TOP
        frame[top:top+DIGIT_HEIGHT, left:left+DIGIT_WIDTH] = digits[i][:, :, None]
    scores = reader.digit_alignment_scores(frame, '1P', list(GRID))
    assert GRID[int(scores.argmax())] == (dx, dy)


def test_entry_hint_is_verified_again_after_input_changes() -> None:
    reader = Reader()
    align = MatchScoreAlignment(reader)
    align.entry_offsets = reader.target.copy()
    sample(align, 10)
    assert align.offsets == reader.target and reader.calls == 6
    reader.target = dict.fromkeys(SIDES, (0, 0))
    sample(align, 20)
    assert align.offsets == reader.target and reader.calls == 18

def test_scene_offsets_survive_reset_and_allow_new_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(FORMULA_ALIGNMENT_ENV, '1')
    reader = Reader()
    alignment = MatchScoreAlignment(reader)
    reader._mult_template_gray = None
    alignment.set_scene_offsets({'1P': (-1, -1), '2P': (0, -2)})
    assert reader._region_offsets == alignment.scene_offsets
    alignment.reset()
    assert reader._region_offsets == alignment.scene_offsets
    assert all(alignment.side_ready(side) for side in SIDES)
    sample(alignment, 10., ticks=9)
    assert reader._region_offsets == reader.target
    alignment.set_scene_offsets({})
    alignment.reset()
    assert not any(alignment.side_ready(side) for side in SIDES)
    assert reader._region_offsets == dict.fromkeys(SIDES, (0, 0))

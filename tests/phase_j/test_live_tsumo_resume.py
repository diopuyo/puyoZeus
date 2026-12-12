from dataclasses import replace

import numpy as np
import pytest

from src.phase_j import live_tsumo_resume as continuation
from src.phase_j.live_tsumo_resume import LiveTsumoResume
from src.phase_j.live_verify_split import SOFT_HOLD_MAX_SEC
from src.recognition_pipeline import PipelineResult
from src.tsumo_count_next import PreviewCount
from tests.test_tsumo_count_next import sample


_SCORES = (1800, 1200)
_BOARD_CHECKED = dict(transport_ready=True, normalized=True, failure=dict(stage='score', side='2P'))


def _result(stamp: float, scores: tuple[int | None, int | None] = _SCORES) -> PipelineResult:
    result = sample(stamp)
    return replace(result, p1=replace(result.p1, score=scores[0]),
                   p2=replace(result.p2, score=scores[1]))


def _held(diag: dict = _BOARD_CHECKED) -> LiveTsumoResume:
    resume = LiveTsumoResume()
    tracker = PreviewCount()
    tracker.seed = 25
    tracker.sides[0].floor, tracker.sides[0].floor_time = 32, 3.5
    resume.observe(tracker, _result(4.), 4.)
    resume.hold('no_puyo_screen', diag, resetting=True)
    return resume


def test_score_continuity_recovers_only_seed_and_floor() -> None:
    resume, tracker = _held(), PreviewCount()
    resume.observe(tracker, _result(4.2, (None, 1200)), 4.2)
    assert tracker.seed is None
    resume.observe(tracker, _result(4.3, (1820, 1200)), 4.3)
    assert tracker.seed == 25
    assert tracker.sides[0].floor == 32 and tracker.sides[0].floor_time == 3.5
    assert all(side.value is None and side.placements == 0 for side in tracker.sides)


@pytest.mark.parametrize('scores', [(0, 0), (1799, 1200), (1801, 1201)])
def test_scores_must_support_the_same_match(scores: tuple[int, int]) -> None:
    resume, tracker = _held(), PreviewCount()
    resume.observe(tracker, _result(4.2, scores), 4.2)
    assert tracker.seed is None


@pytest.mark.parametrize('issue', ['', 'ambiguous', 'score_decreased', 'stale_preview', 'no_scores'])
def test_resume_from_preview_requires_two_unique_positions(monkeypatch: pytest.MonkeyPatch, issue: str) -> None:
    monkeypatch.setenv(continuation.ENV_RESUME_FROM_PREVIEW, '1')
    now = 4.7
    previous = 4.
    minima = 20, 40
    queues = (((2, 5), (3, 4)), ((4, 3), (1, 1)))
    sequence = np.zeros(60, dtype=int)
    tracker, resume = PreviewCount(), LiveTsumoResume()
    resume.last = continuation.SeedEvidence(0, previous, _SCORES, tuple((n, previous) for n in minima))
    resume.hold('no_puyo_screen', _BOARD_CHECKED, resetting=True)
    for index, (old, queue, tape) in enumerate(zip(minima, queues, tracker.tape.sides, strict=True)):
        codes = [upper * continuation.ABS_BASE + lower for upper, lower in queue]
        start = old + continuation.FIRST_NEXT_INDEX + 1
        sequence[start:start + len(codes)] = codes
        if issue == 'ambiguous' and index == 0:
            separation = 3
            sequence[start + separation:start + separation + len(codes)] = codes
        tracker.sides[index].last_read = previous if issue == 'stale_preview' and index == 0 else now
        tape.queue, tape.candidate, tape.since = queue, queue, previous
    monkeypatch.setattr(continuation, 'seed_rows', lambda: sequence[None])
    first_score = {'score_decreased': 1799, 'no_scores': None}.get(issue, 1920)
    scores = first_score, None

    resume.restore(tracker, scores, now)

    assert tuple(s.value for s in tracker.sides) == ((None, None) if issue else (21, 41))
    assert tracker.seed == (None if issue else 0)


def test_transport_failure_discards_previous_seed() -> None:
    resume, tracker = _held({**_BOARD_CHECKED, 'transport_ready': False}), PreviewCount()
    resume.observe(tracker, _result(4.2), 4.2)
    assert tracker.seed is None


def test_resume_evidence_expires() -> None:
    resume, tracker = _held(), PreviewCount()
    now = 5. + SOFT_HOLD_MAX_SEC
    resume.observe(tracker, _result(now), now)
    assert tracker.seed is None and resume.pending is None


def test_formal_start_discards_held_seed() -> None:
    resume, tracker = _held(), PreviewCount(started=True)
    resume.observe(tracker, _result(4.2), 4.2)
    assert tracker.seed is None and resume.pending is None

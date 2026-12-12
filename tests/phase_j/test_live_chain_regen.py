from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest

from src.board import Board
from src.board_state_machine import BoardState
from src.chain_detector import CHAIN_MECHANISM_FORMULA_READ, ChainEvent
from src.phase_j.live_chain_regen import FLAG_ENV, LiveChainRegenCarry, enabled
from src.score_ocr import FormulaStep, FormulaStepAccumulator


@dataclass(frozen=True)
class _Side:
    side: str
    raw_cnn_board: Board
    score: int | None = None
    chain_event: ChainEvent | None = None
    next_pair: tuple[int, int] = (4, 4)
    dnext_pair: tuple[int, int] = (4, 5)
    state: BoardState = BoardState.CHAIN


@dataclass(frozen=True)
class _Result:
    p1: _Side
    p2: _Side
    frame_idx: int
    time_sec: float
    is_match_active: bool = True
    match_end_locked: bool = False


class _Ocr:
    _mult_template_gray = None

    def __init__(self) -> None:
        self._region_offsets = {'1P': (-1, -1), '2P': (0, 0)}

    def read_side_detail(self, obs: tuple[int | None, tuple[int, int] | None], side: str) -> tuple:
        assert self._region_offsets[side] == (-1, -1)
        return obs[0], 1.0, (), ()

    def read_formula_side(self, obs: tuple[int | None, tuple[int, int] | None], *args: object) -> SimpleNamespace:
        return (SimpleNamespace(valid=True, left=obs[1][0], right=obs[1][1]) if obs[1] else
                SimpleNamespace(valid=False, left=None, right=None))


def _board(rows: str) -> Board:
    visible = [[int(c) for c in row] for row in rows.split('/')]
    return Board.from_list([[0] * 6 for _ in range(13 - len(visible))] + visible)


_BEFORE = '010000/010000/010000/000001/041015/041011/004122/441121'
_AFTER = '010000/010000/010000/000001/000015/000011/001122/001121'


def _frame(tick: int, number: int | None, terms: tuple[int, int] | None = None) -> SimpleNamespace:
    return SimpleNamespace(index=tick, media_sec=tick / 30, captured_at=1024 + tick / 30, image=(number, terms))


def _start(stage: int, terms: tuple[int, int], score: int, interlude: bool) -> tuple[LiveChainRegenCarry, _Result]:
    board = _board(_BEFORE)
    product = terms[0] * terms[1]
    event = ChainEvent(44.0, 55.0, board, stage, 0, product, product, 0, 0, 0, False,
                       CHAIN_MECHANISM_FORMULA_READ)
    accum = FormulaStepAccumulator()
    accum.restore_prior_steps((FormulaStep(55.0, *terms),))
    accum._last_valid_t = 55.0
    accum._saw_interlude = interlude
    runtime = SimpleNamespace(_formula_accum_1p=accum, _score_tracker_1p=SimpleNamespace(last_score=score),
                              _score_ocr=_Ocr())
    prior = _Result(_Side('1P', board, score, event), _Side('2P', board, 5000), 1661, 1661 / 30)
    carry = LiveChainRegenCarry()
    carry.last = prior
    carry.hold(runtime, {'transport_ready': True, 'failure': {'stage': 'score', 'side': '2P'}})
    runtime._score_ocr._region_offsets['1P'] = (0, 0)
    fragment = replace(event, trigger_sec=58.0, chain_count=1)
    return carry, replace(prior, p1=replace(prior.p1, raw_cnn_board=_board(_AFTER), chain_event=fragment))


def test_carry_with_skipped_step_uses_score_difference() -> None:
    carry, result = _start(9, (40, 192), 34394, False)
    for tick in (1734, 1735):
        assert carry.publish(result, _frame(tick, 55694)) is result
    assert carry.publish(result, _frame(1739, None, (40, 256))) is result
    joined = carry.publish(result, _frame(1740, None, (40, 256))).p1.chain_event
    assert joined is not None
    assert (joined.trigger_sec, joined.chain_count, joined.base_score, joined.total_erased) == (44.0, 11, 31540, 14)
    assert carry.publish(result, _frame(1741, None)).p1.chain_event is joined


def test_unambiguous_next_step_needs_no_intermediate_number() -> None:
    carry, result = _start(2, (40, 8), 40224, True)
    assert carry.publish(result, _frame(1670, None, (80, 19))) is result
    joined = carry.publish(result, _frame(1671, None, (80, 19))).p1.chain_event
    assert joined is not None
    assert (joined.trigger_sec, joined.chain_count, joined.base_score) == (44.0, 3, 1840)


@pytest.mark.parametrize('reason', ['board', 'queue', 'formula', 'score', 'gap', 'expired'])
def test_contradiction_preserves_new_event(reason: str) -> None:
    carry, result = _start(9, (40, 192), 34394, False)
    number = {'score': 0, 'gap': 55594}.get(reason, 55694)
    for tick in (1734, 1735):
        carry.publish(result, _frame(tick, number))
    if reason == 'board':
        result = replace(result, p1=replace(result.p1, raw_cnn_board=_board('555555/444444')))
    if reason == 'queue':
        result = replace(result, p1=replace(result.p1, next_pair=(1, 2)))
    terms = (40, 1) if reason == 'formula' else (40, 256)
    tick = 1800 if reason == 'expired' else 1739
    assert carry.publish(result, _frame(tick, None, terms)) is result
    assert carry.publish(result, _frame(tick + 1, None, terms)) is result


def test_opening_drops_previous_match_event_only_in_menu() -> None:
    carry, active = _start(2, (40, 8), 40224, True)
    zero = _Side('1P', _board('000000'), 0, state=BoardState.MENU)
    carry.publish(_Result(zero, replace(zero, side='2P'), 525, 17.5, False), _frame(525, 0))
    stale = replace(zero, score=None, chain_event=active.p1.chain_event)
    opening = _Result(stale, replace(stale, side='2P'), 526, 526 / 30, False)
    cleared = carry.publish(opening, _frame(526, None))
    assert cleared.p1.chain_event is None and cleared.p2.chain_event is None
    assert carry.publish(active, _frame(527, 10)) is active


def test_flag_defaults_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(FLAG_ENV, raising=False)
    assert not enabled()
    monkeypatch.setenv(FLAG_ENV, '1')
    assert enabled()


_SCORE_FAILURE = {'transport_ready': True, 'failure': {'stage': 'score', 'side': '2P'}}


def _held_setup(active: bool) -> tuple[LiveChainRegenCarry, _Result, SimpleNamespace]:
    board = _board('111111/222222/333333/444444')
    event = ChainEvent(90.0, 94.0, board, 4, 6, 2100, 2100, 0, 0, 0, False,
                       CHAIN_MECHANISM_FORMULA_READ) if active else None
    first, second = _Side('1P', board), _Side('2P', board, chain_event=event)
    result = _Result(first, second, 2816, 2816 / 30)
    detector = SimpleNamespace(detect_both=lambda _: SimpleNamespace(p1=first, p2=second))
    accum = FormulaStepAccumulator()
    accum.restore_prior_steps((FormulaStep(93.0, 60, 35),))
    accum._last_valid_t = 93.5
    pipe = SimpleNamespace(_score_ocr=_Ocr(), _next_detector=detector, _formula_accum_2p=accum)
    carry = LiveChainRegenCarry()
    carry.publish(result, _frame(2816, None))
    return carry, result, pipe


def _held_step(carry: LiveChainRegenCarry, pipe: SimpleNamespace, tick: int, terms: tuple[int, int]) -> None:
    for index in (tick, tick + 1):
        frame = _frame(index, None, terms)
        carry.observe_hold(pipe, _SCORE_FAILURE, (frame.image, frame.captured_at))


def test_failed_side_reaches_eight_with_no_scores_and_a_smaller_board() -> None:
    carry, before, pipe = _held_setup(True)
    _held_step(carry, pipe, 2817, (50, 66))
    carry.hold(pipe, _SCORE_FAILURE)
    for tick, right in ((2859, 96), (2900, 128), (2941, 160)):
        _held_step(carry, pipe, tick, (40, right))
    after = replace(before, p2=replace(before.p2, raw_cnn_board=_board('444444'), chain_event=None))
    event = carry.publish(after, _frame(2969, None)).p2.chain_event
    assert event is not None
    assert (event.trigger_sec, event.chain_count, event.total_score) == (90.0, 8, 20760)


def test_first_step_observed_while_held_becomes_the_origin() -> None:
    carry, before, pipe = _held_setup(False)
    _held_step(carry, pipe, 2817, (40, 1))
    carry.hold(pipe, _SCORE_FAILURE)
    after = replace(before, p2=replace(before.p2, raw_cnn_board=_board('000011/222222/333333/444444')))
    updated = carry.publish(after, _frame(2819, None, (40, 1)))
    assert updated.p2.chain_event is not None
    assert (updated.p2.chain_event.chain_count, updated.p2.chain_event.trigger_sec) == (1, 2817 / 30)


@pytest.mark.parametrize('invalid', ['next', 'board', 'no_epoch'])
def test_held_steps_require_return_evidence(invalid: str) -> None:
    carry, before, pipe = _held_setup(True)
    _held_step(carry, pipe, 2817, (50, 66))
    if invalid != 'no_epoch':
        carry.hold(pipe, _SCORE_FAILURE)
    side = replace(before.p2, chain_event=None)
    if invalid == 'next':
        side = replace(side, next_pair=(1, 2))
    elif invalid == 'board':
        side = replace(side, raw_cnn_board=_board('555555/555555/555555'))
    after = replace(before, p2=side)
    assert carry.publish(after, _frame(2819, None, (50, 66))) is after

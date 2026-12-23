"""外枠の一時保留で読んだ式を、試合と連鎖の同一性を保って反映する。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.chain_id_resolver import ObservationKind
from src.exchange_episode_tracker import ChainEventObservation
from src.exchange_event_features import SIDE_COLUMNS
from src.exchange_event_overlay import ExchangeEventOverlay
from src.exchange_event_tracker import ExchangeEventTracker
from src.exchange_ledger import PhysicalContext
from src.live_exchange_episode_tracker import LiveExchangeEpisodeTracker
from src.phase_j.live_chain_regen import FLAG_ENV, LiveChainRegenCarry
from src.phase_j.live_verify_split import SOFT_HOLD_MAX_SEC, VerifyFailure, diagnostics
from src.production_config import LIVE_CHAIN_REGEN_BORDER_ENV, RELEASE_LIVE_ENV_DEFAULTS
from src.score_ocr import FormulaStep
from tests.phase_j.test_live_chain_regen import _board, _frame, _held_setup, _Result
from tests.test_exchange_event_tracker import Models, static


BORDER = dict(transport_ready=True, **diagnostics(VerifyFailure('border', '2P', 1), True))
BORDER_INPUT = dict(transport_ready=True, **diagnostics(VerifyFailure('border', '2P', 2), True))
SIXTH = (40, 96)
FIFTH = (50, 66)
SCORE_4 = 8347
SCORE_5 = 11647
SCORE_6 = 15487
SCORE_1P = 5694
FIRST = (40, 1)


class _Ocr:
    def __init__(self) -> None:
        self._region_offsets = {'1P': (0, 0), '2P': (0, 0)}
        self.reads: list[str] = []

    def read_side(self, obs: dict, side: str) -> tuple[int | None, float]:
        self.reads.append(side)
        return obs[side][0], 1.0

    def read_side_detail(self, obs: dict, side: str) -> tuple:
        number, confidence = self.read_side(obs, side)
        return number, confidence, (), ()

    def read_formula_side(self, obs: dict, side: str, *detail: object) -> SimpleNamespace:
        terms = obs[side][1]
        return (SimpleNamespace(valid=True, left=terms[0], right=terms[1]) if terms else
                SimpleNamespace(valid=False, left=None, right=None))


def _setup(monkeypatch: pytest.MonkeyPatch, border: str | None = '1', carry_flag: str = '1',
           mode: str = 'match') -> tuple[LiveChainRegenCarry, _Result, SimpleNamespace]:
    monkeypatch.setenv(FLAG_ENV, carry_flag)
    if border is None:
        monkeypatch.delenv(LIVE_CHAIN_REGEN_BORDER_ENV, raising=False)
    else:
        monkeypatch.setenv(LIVE_CHAIN_REGEN_BORDER_ENV, border)
    carry, prior, pipe = _held_setup(True)
    event = replace(prior.p2.chain_event, chain_count=5, base_score=3300, total_score=3300)
    prior = replace(prior, p1=replace(prior.p1, score=SCORE_1P), p2=replace(prior.p2, score=SCORE_4, chain_event=event))
    if mode == 'zero_pair':
        prior = replace(prior, p1=replace(prior.p1, score=0), p2=replace(prior.p2, score=0))
    elif mode == 'menu':
        prior = replace(prior, is_match_active=False)
    elif mode == 'locked':
        prior = replace(prior, match_end_locked=True)
    pipe._score_ocr = _Ocr()
    pipe._score_tracker_1p = SimpleNamespace(last_score=SCORE_1P)
    pipe._score_tracker_2p = SimpleNamespace(last_score=SCORE_4)
    pipe._formula_accum_2p.reset()
    pipe._formula_accum_2p.restore_prior_steps((FormulaStep(93.0, *FIFTH),))
    pipe._formula_accum_2p._last_valid_t = 93.5
    carry.publish(prior, _frame(prior.frame_idx, None))
    return carry, prior, pipe


def _picture(offset: int, p2: tuple[int | None, tuple[int, int] | None],
             p1: tuple[int | None, tuple[int, int] | None] = (SCORE_1P, None)) -> SimpleNamespace:
    frame = _frame(2816 + offset, None)
    frame.image = {'1P': p1, '2P': p2}
    return frame


def _hold(carry: LiveChainRegenCarry, pipe: SimpleNamespace, offsets: tuple[int, ...],
          p2: tuple[int | None, tuple[int, int] | None] = (None, SIXTH),
          p1: tuple[int | None, tuple[int, int] | None] = (SCORE_1P, None),
          diag: dict = BORDER) -> None:
    for offset in offsets:
        frame = _picture(offset, p2, p1)
        carry.observe_hold(pipe, diag, (frame.image, frame.captured_at))


def test_both_sides_read_independently(monkeypatch: pytest.MonkeyPatch) -> None:
    carry, prior, pipe = _setup(monkeypatch)
    _hold(carry, pipe, (1, 2), p1=(None, FIRST))
    _hold(carry, pipe, (3,), diag=BORDER_INPUT)
    _hold(carry, pipe, (4, 5), (SCORE_6, None), (SCORE_1P + 40, None))
    frame = _picture(6, (SCORE_6 + 15, None), (SCORE_1P + 40, None))
    result = carry.publish(prior, frame)
    p1, p2 = result.p1.chain_event, result.p2.chain_event
    assert p1 is not None and p2 is not None
    assert (p1.trigger_sec, p1.chain_count, p1.base_score) == (2817 / 30, 1, 40)
    assert p2.trigger_sec == prior.p2.chain_event.trigger_sec
    assert (p2.chain_count, p2.base_score - prior.p2.chain_event.base_score) == (6, 3840)


@pytest.mark.parametrize(('border', 'carry_flag'), [(None, '0'), ('0', '1'), ('1', '0')])
def test_border_requires_both_flags(monkeypatch: pytest.MonkeyPatch, border: str | None, carry_flag: str) -> None:
    carry, prior, pipe = _setup(monkeypatch, border, carry_flag)
    assert RELEASE_LIVE_ENV_DEFAULTS[LIVE_CHAIN_REGEN_BORDER_ENV] == '1'
    _hold(carry, pipe, (1, 2))
    assert not pipe._score_ocr.reads
    assert carry.publish(prior, _picture(3, (SCORE_6, None))) is prior


@pytest.mark.parametrize('mode', ['zero_pair', 'menu', 'locked', 'two_edges'])
def test_border_hold_requires_an_active_match_and_one_edge(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    carry, prior, pipe = _setup(monkeypatch, mode=mode)
    _hold(carry, pipe, (1, 2), diag=BORDER_INPUT if mode == 'two_edges' else BORDER)
    assert not pipe._score_ocr.reads
    assert carry.publish(prior, _picture(3, (SCORE_6, None))) is prior


@pytest.mark.parametrize('missing', ['score', 'board', 'next', 'one_frame', 'nonconsecutive', 'timeout'])
def test_border_needs_confirmation_and_return_evidence(monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    carry, prior, pipe = _setup(monkeypatch)
    _hold(carry, pipe, (1,) if missing in ('one_frame', 'nonconsecutive') else (1, 2))
    if missing == 'nonconsecutive':
        _hold(carry, pipe, (2,), diag=BORDER_INPUT)
        _hold(carry, pipe, (3,))
    if missing == 'next':
        prior = replace(prior, p2=replace(prior.p2, next_pair=(1, 2), dnext_pair=(1, 1)))
    if missing == 'board':
        prior = replace(prior, p2=replace(prior.p2, raw_cnn_board=_board('555555/555555/555555')))
    offset = int(SOFT_HOLD_MAX_SEC * 30) + 1 if missing == 'timeout' else 4
    score = SCORE_6 + 1 if missing == 'score' else SCORE_6
    assert carry.publish(prior, _picture(offset, (score, None))) is prior


def _send_to_overlay(overlay: ExchangeEventOverlay, result: _Result, stamp: float) -> tuple:
    sides = result.p1, result.p2
    triggers = tuple(s.chain_event.trigger_sec if s.chain_event is not None else None for s in sides)
    changed = overlay._changed_chains(sides, triggers)
    observations = overlay._observations(result, stamp, changed)
    overlay.tracker.fire(t_sec=stamp, triggers=triggers, static=static(), observations=observations,
                         prefire_sides=np.zeros((2, len(SIDE_COLUMNS))), score_elapsed_sec=stamp)
    return tuple(observations)


def test_sixth_step_updates_one_exchange_and_ledger_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    carry, prior, pipe = _setup(monkeypatch)
    overlay = ExchangeEventOverlay.__new__(ExchangeEventOverlay)
    overlay._chain_keys = [None, None]
    overlay.tracker = ExchangeEventTracker(Models())
    overlay.tracker.boundary(1, 0.0)
    ledger = LiveExchangeEpisodeTracker(enabled=True)
    context = PhysicalContext(game_idx=1)
    stamp = prior.time_sec
    obs, = _send_to_overlay(overlay, prior, stamp)
    ledger.observe_frame(t_sec=stamp, context=context, chain_observations=(
        ChainEventObservation('2P', stamp, obs.mechanism, obs.chain_count, obs.total_score, 0, 1, stamp),))
    original = overlay.tracker.latest_chain('2P')
    _hold(carry, pipe, (1, 2))
    frame = _picture(3, (SCORE_6, None))
    updated = carry.publish(prior, frame)
    obs, = _send_to_overlay(overlay, updated, frame.media_sec)
    assert (obs.kind, obs.chain_count, obs.total_score) == (ObservationKind.FORMULA_STEP, 6, 7140)
    snapshot = ledger.observe_frame(t_sec=frame.media_sec, context=context, chain_observations=(
        ChainEventObservation('2P', frame.media_sec, obs.mechanism, obs.chain_count, obs.total_score,
                              0, 1, frame.media_sec),))
    assert snapshot.resolved_chain_count == 0
    assert overlay.tracker.latest_chain('2P') is original
    chain, = overlay.tracker.resolver.active()
    assert (chain.chain_id, chain.step_count, chain.provisional_score) == (original.chain_id, 6, 7140)
    ledger_chain, = ledger._resolver.active()
    assert (ledger_chain.step_count, ledger_chain.provisional_score) == (6, 7140)
    assert len(ledger._live_amount) == 1

    # 本体の古い5段目が残っても発火の再通知にならず、本体が6段目に届けばそのまま通す。
    older = carry.publish(prior, _picture(4, (SCORE_6, None)))
    assert not _send_to_overlay(overlay, older, older.time_sec)
    assert carry.publish(updated, _picture(5, (SCORE_6, None))) is updated


def test_step_already_in_core_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    carry, prior, pipe = _setup(monkeypatch)
    _hold(carry, pipe, (1, 2))
    event = replace(prior.p2.chain_event, chain_count=6, total_score=7140, base_score=7140)
    result = replace(prior, p2=replace(prior.p2, chain_event=event))
    assert carry.publish(result, _picture(3, (SCORE_6, None))) is result


@pytest.mark.parametrize('observe_promotion', [True, False])
def test_return_requires_a_visible_path_between_next_queues(
        monkeypatch: pytest.MonkeyPatch, observe_promotion: bool) -> None:
    carry, prior, pipe = _setup(monkeypatch)
    middle = replace(prior.p2, next_pair=(4, 5), dnext_pair=(2, 3))
    final = replace(prior.p2, next_pair=(2, 3), dnext_pair=(1, 2))
    pipe._next_detector.detect_both = lambda _image: SimpleNamespace(p1=prior.p1, p2=prior.p2)
    _hold(carry, pipe, (1, 2))
    _hold(carry, pipe, (3, 4), (SCORE_6, None))
    if observe_promotion:
        pipe._next_detector.detect_both = lambda _image: SimpleNamespace(p1=prior.p1, p2=middle)
    _hold(carry, pipe, (5, 6), (SCORE_6 + 6, None))
    recovery = replace(prior, p2=final)
    result = carry.publish(recovery, _picture(7, (SCORE_6 + 15, None)))
    assert result.p2.chain_event.chain_count == (6 if observe_promotion else 5)

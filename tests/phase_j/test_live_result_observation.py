from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
import pytest

from src.phase_j.live_match_number import PublicMatchNumber
from src.phase_j.live_result_observation import FLAGS, ResultObservation, winner_text


@pytest.mark.parametrize(("outline", "detected"), [
    ((45, 85, 225), True),
    ((50, 150, 225), False),
])
def test_foreground_distinguishes_lower_outline(outline: tuple[int, int, int], detected: bool) -> None:
    # 同じ幅、同じ白い前景を使い、「やった！」と「全消し」の縁の違いだけを変える。
    image = np.zeros((225, 400, 3), dtype=np.uint8)
    band = image[76:99, 55:139]
    band[:] = outline
    band[::3] = 255
    assert winner_text(image) is detected


@dataclass(frozen=True)
class Event:
    trigger_sec: float


@dataclass(frozen=True)
class Side:
    chain_event: Event | None


@dataclass(frozen=True)
class Result:
    p1: Side
    p2: Side


def test_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    for flag in FLAGS:
        monkeypatch.delenv('PUYO_LIVE_RESULT_'+flag, raising=False)
    assert ResultObservation.configured() is None


def test_public_zero_keeps_internal_keys() -> None:
    numbers = PublicMatchNumber(require_zero=True)
    numbers.boundary(1, True, False, False, (None, None))
    numbers.boundary(2, True, False, True, (0, 0))
    assert [numbers.number(k) for k in range(3)] == [0, 0, 1]


def test_confirmation_needs_distinct_source_times() -> None:
    r = ResultObservation(frozenset({'FIRST_CONFIRM'}))
    r.observe(2.0, 2.0)
    r.observe(2.2, 2.0)
    assert r.first == 2.0 and r.confirmed is None
    r.observe(2.3, 2.2)
    assert r.confirmed == 2.3


def test_disappearance_records_first_absent_frame() -> None:
    r = ResultObservation(frozenset({'DISAPPEAR'}))
    r.observe(1, 1)
    r.observe(1.2, None)
    r.observe(1.25, 1.25)
    r.observe(1.3, None)
    assert r.first == 1
    r.observe(1.6, None)
    assert r.first is None and r.disappeared == 1.3


def test_remove_new_chain_only() -> None:
    r = ResultObservation(frozenset({'CHAIN_GUARD'}))
    source = Result(Side(Event(1.0)), Side(Event(2.2)))
    r.observe(2.0, 2.0)
    after = r.published(source)
    assert after.p1 == source.p1 and after.p2.chain_event is None
    assert source.p2.chain_event is not None
    r.observe(2.3, None)
    assert r.published(source).p2.chain_event is None


def test_old_published_row_uses_its_capture_time() -> None:
    n = PublicMatchNumber(visual=True)
    n.observe_zero(1, False, (40, None))
    n.observe_zero(2, True, (None, None))
    n.observe_zero(3, True, (0, 0))
    assert [n.decorate(dict(game=7,t_sec=t))['public_game'] for t in (1,2,3)] == [0,1,1]


def test_trace_retains_media_time_in_spool() -> None:
    from src.phase_j.live_observation_diagnostics import archive_terminal_observation
    mark = ResultObservation(frozenset({'TRACE'}))
    mark.observe(3.5, 3.2)
    owner = SimpleNamespace(result_observation=mark, _live_terminal_observations=[])
    packet = SimpleNamespace(frame=105, t_sec=3.5, captured_at=90., recognized_at=90.1)
    archive_terminal_observation(owner, packet, True)
    event = owner._live_terminal_observations[0]
    assert event['result_times']['first'] == 3.2
    assert event['result_times']['confirmed'] == 3.5


def test_blank_input_does_not_create_boundary() -> None:
    from src.phase_j.live_zero_pair import visible_zero_pair
    assert not visible_zero_pair(np.full((225,400,3),120,dtype=np.uint8))


def test_public_number_in_live_evaluation_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    import ast
    from scripts.replay_forced_boundary_20261011 import FakeBridge, MINI_GENERATE, make_packet
    from scripts.visualize_advantage_overlay import (
        _detect_score_reset, accept_formal_boundary, update_score_reset_latch)
    from src.phase_j.live_bridge import adapt_loop

    monkeypatch.setenv('PUYO_LIVE_BOUNDARY_ZERO_GLYPHS', '1')
    monkeypatch.setenv('PUYO_LIVE_BOUNDARY_ZERO_PAIR', '1')
    packets = [make_packet(i, t, s) for i,(t,s) in enumerate(
        [(1., (100, 200)), (2., (None, None)), (3., (0, 0))])]
    for i,packet in enumerate(packets):
        packet.evaluation_result = packet.result
        packet.pipeline = SimpleNamespace(zero_pair=i==2)
    bridge = FakeBridge(packets, {1})
    bridge.public_matches = PublicMatchNumber(require_zero=True, visual=True)
    bridge.record_public_boundary = lambda g,f,s,p: bridge.public_matches.boundary(g,f,s,False,p)
    tree = ast.parse(MINI_GENERATE)
    loop = next(n for n in tree.body[0].body if isinstance(n,ast.For))
    adapt_loop(loop, public_match_number=True)
    namespace = dict(_live_bridge=bridge, _detect_score_reset=_detect_score_reset,
                     accept_formal_boundary=accept_formal_boundary, update_score_reset_latch=update_score_reset_latch,
                     _drive_ojama=lambda *a,**kw: None, _RESOLVED=SimpleNamespace(_counter_tracker=None))
    exec(compile(ast.fix_missing_locations(tree), '<境界の試験>', 'exec'),namespace)
    namespace['generate'](None)
    assert bridge.public_matches.starts == [3.]


def test_trace_keeps_held_observations() -> None:
    from src.phase_j.live_match_end_feed import feed

    stamp = 0.5
    detector = SimpleNamespace(update=lambda image, t: False, last_detection=None,
                               last_detection_t=None, lock_started_t=None)
    owner = SimpleNamespace(_match_end_detector=detector, _live_terminal_observations=[])
    mark = ResultObservation(frozenset({'TRACE'}))
    session = SimpleNamespace(pipe=owner, result_observation=mark)
    feed(session, np.zeros((20,20,3), dtype=np.uint8), stamp)
    row = owner._live_terminal_observations[0]
    assert row['held'] and not row['ready']
    assert row['result_times'] == mark.fields()
    assert row['pair_lock_started'] is None

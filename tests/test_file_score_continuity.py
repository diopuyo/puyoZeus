from fractions import Fraction
from types import SimpleNamespace

import pytest

from src.phase_j.live_file_score_continuity import FileScoreContinuity
from src.phase_j.live_file_replay import FileCapture


@pytest.fixture
def border(monkeypatch: pytest.MonkeyPatch) -> tuple:
    reader = SimpleNamespace(read_side=lambda image, side: (image[int(side == '2P')], None))
    monkeypatch.setattr('src.phase_j.live_file_score_continuity.ScoreOcr.load_default', lambda: reader)
    tracker = FileScoreContinuity()
    tracker.remember(SimpleNamespace(p1=SimpleNamespace(score=40), p2=SimpleNamespace(score=70)), 2., 3)
    clock = FileCapture(iter(()), Fraction(1, 15360), None, Fraction(0), None, lambda _: None)
    device = SimpleNamespace(file_capture=clock, result_animation_sample=((40, None), 2.1))
    session = SimpleNamespace(source=SimpleNamespace(active_source=device), epoch=3,
                              _calibration_invalid=False, _input_diagnostics=dict(
                                  transport_ready=True, normalized=True, failure=dict(stage='border')))
    return tracker, session, device


def test_file_border_gap_needs_positive_evidence(border: tuple) -> None:
    tracker, session, device = border
    device.result_animation_sample = ((None, None), 2.1)
    assert not tracker.keep(session, 'no_puyo_screen')
    device.result_animation_sample = ((40, None), 2.2)
    assert tracker.keep(session, 'no_puyo_screen')
    device.result_animation_sample = ((None, None), 2.3)
    assert tracker.keep(session, 'no_puyo_screen')
    device.result_animation_sample = ((40, 0), 2.4)
    assert not tracker.keep(session, 'no_puyo_screen')


@pytest.mark.parametrize('phase,stage,epoch,stamp,transport,invalid', [
    ('frozen','border',3,2.1,True,False), ('no_puyo_screen','grid_position',3,2.1,True,False),
    ('no_puyo_screen','border',4,2.1,True,False), ('no_puyo_screen','border',3,3.0,True,False),
    ('no_puyo_screen','border',3,2.1,False,False), ('no_puyo_screen','border',3,2.1,True,True)])
def test_file_border_does_not_bridge_other_losses(border: tuple, phase: str, stage: str,
                                                  epoch: int, stamp: float, transport: bool, invalid: bool) -> None:
    tracker, session, device = border
    session.epoch, session._calibration_invalid = epoch, invalid
    session._input_diagnostics.update(transport_ready=transport, failure=dict(stage=stage))
    device.result_animation_sample = ((40, 70), stamp)
    assert not tracker.keep(session, phase)


def test_file_score_gap_with_other_score_visible(border: tuple) -> None:
    tracker, session, device = border
    session._input_diagnostics['failure'] = dict(stage='score', side='2P')
    device.result_animation_sample = ((40, None), 2.1)
    assert tracker.keep(session, 'no_puyo_screen')


@pytest.mark.parametrize('active,side,stamp,expected', [
    (True, '2P', 2.1, True), (False, '2P', 2.1, False), (True, '1P', 2.1, False),
    (True, '2P', 3.0, False)])
def test_unreadable_scores_after_verified_board(border: tuple, active: bool, side: str,
                                                stamp: float, expected: bool) -> None:
    tracker, session, device = border
    session._in_match = active
    session._input_diagnostics['failure'] = dict(stage='score', side=side)
    device.result_animation_sample = ((None, None), stamp)
    assert tracker.keep(session, 'no_puyo_screen') == expected

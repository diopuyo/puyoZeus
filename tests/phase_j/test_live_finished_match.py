from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.board import Board
from src.board_state_machine import BoardState
from src.phase_j.live_device_session import DeviceSession
from src.phase_j.live_finished_match import FinishedMatch
from src.phase_j.live_partial_score import partial_notice
from src.recognition_pipeline import PipelineResult, SideResult


def result(stamp: float, scores: tuple[int | None, int | None], active: bool, locked: bool,
           states: tuple[BoardState, BoardState] = (BoardState.MENU, BoardState.MENU)) -> PipelineResult:
    colors = Board()
    sides = [SideResult(side, state, colors, None, None, None, score, 0, None)
             for side, state, score in zip(('1P', '2P'), states, scores)]
    return PipelineResult(round(stamp * 30), stamp, active, *sides, match_end_locked=locked)


def session() -> DeviceSession:
    device = object.__new__(DeviceSession)
    device.pipe = SimpleNamespace(_score_ocr=Mock())
    device.source = SimpleNamespace(active_source=SimpleNamespace(_scene_alignment=SimpleNamespace(ocr_offsets={})))
    device._finished_match = FinishedMatch()
    device.warmup = None
    device.publishing_ready = True
    device.emit = Mock()
    return device


@pytest.mark.parametrize(('end', 'finished_scores', 'resume', 'resume_scores', 'states', 'menu_sec'), [
    (3177.367, (8791, 3659), 3184.367, (None, None), (BoardState.MENU, BoardState.CHAIN), 3300.0),
    (3997.433, (5906, 19673), 4005.467, (None, 19673), (BoardState.MENU, BoardState.CHAIN), 4100.0),
], ids=['c16', 'c113'])
def test_tail_after_end_does_not_report_another_game(
    end: float, finished_scores: tuple[int, int], resume: float, resume_scores: tuple[int | None, int | None],
    states: tuple[BoardState, BoardState], menu_sec: float,
) -> None:
    device = session()
    terminal = result(end, finished_scores, False, True)
    assert device._display_result(terminal) == (terminal, terminal)
    device.hold('no_puyo_screen')
    candidate = result(resume, resume_scores, True, False, states)
    projected, internal = device._display_result(candidate)
    assert not projected.is_match_active and not internal.is_match_active
    assert projected.p1 is candidate.p1 and projected.p2 is candidate.p2
    assert not device._display_result(result(resume + 0.033, finished_scores, True, False, states))[0].is_match_active

    frame = SimpleNamespace(index=round(menu_sec * 30), media_sec=menu_sec, captured_at=menu_sec,
                            dropped_before=0, image=None, visible_sides=(True, False))
    notice = partial_notice(device, frame)
    assert not notice.result().is_match_active
    assert not notice.ready_for_publication(device)
    assert not notice.side_observations and notice.b3 is None
    device.pipe._score_ocr.read_side_detail_at_offset.assert_not_called()
    device.emit.assert_called_with(dict(phase='no_puyo_screen', progress=0))


@pytest.mark.parametrize('opening', ['scores', 'board'])
def test_new_game_releases_wait_without_changing_result(opening: str) -> None:
    device = session()
    device._display_result(result(90., (700, 800), False, True))
    device.hold('no_puyo_screen')
    assert not device._display_result(result(97., (None, 800), True, False))[0].is_match_active
    if opening == 'scores':
        next_game = result(100., (1, 0), True, False)
    else:
        next_game = result(100., (None, 30), True, False)
        next_game = replace(next_game, p1=replace(next_game.p1, confirmed_board=Board()))
    assert device._display_result(next_game) == (next_game, next_game)
    assert not device.waiting_after_finish


@pytest.mark.parametrize('scenario', ['no_finish', 'no_hold', 'verified_resume', 'off'])
def test_regular_recognition_is_preserved(scenario: str) -> None:
    device = session()
    if scenario == 'off':
        device._finished_match = None
    if scenario != 'no_finish':
        device._display_result(result(90., (700, 800), False, True))
    if scenario != 'no_hold':
        device.hold('no_puyo_screen')
    scores = (700, 800) if scenario == 'verified_resume' else (None, 800)
    frame = result(97., scores, True, False)
    assert device._display_result(frame) == (frame, frame)


@pytest.mark.parametrize('enabled', [False, True])
def test_file_resume_reports_waiting_after_finished_match(enabled: bool) -> None:
    device = session()
    if not enabled:
        device._finished_match = None
    device._display_result(result(90., (700, 800), False, True))
    device.hold('no_puyo_screen')
    device.file_resuming = True
    device.warmup = SimpleNamespace(ready=True, observe=lambda *_: dict(phase='ready'),
                                    status=lambda phase: dict(phase=phase))
    device.restore_calibration_metadata = Mock()
    device.pipe._reader = SimpleNamespace(_classifier=None)
    device.pipe.update = Mock(return_value=result(97., (None, 800), True, False))
    assert device.update(2910, 97., None).is_match_active is not enabled
    assert not device.publishing_ready
    device.emit.assert_called_with(dict(phase='no_puyo_screen' if enabled else 'score_unconfirmed_after_hold'))

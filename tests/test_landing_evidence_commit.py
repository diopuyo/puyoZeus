"""連鎖入りに引き継ぐ色の根拠、範囲と寿命を確かめる。"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from src import board_persist_adopt as persist
from src.board import Board, COLOR_BLUE, COLOR_EMPTY, COLOR_GREEN, COLOR_RED
from src.board_state_machine import BoardState
from src.drift_detector import DriftResult
from src.recognition_pipeline import PipelineResult, RecognitionPipeline, SideResult
from src.row1_publication import evaluation_result

BOTTOM, ABOVE, TOP = 12, 11, 1
LEFT, SPAWN = 0, 2


def boards() -> tuple[Board, Board]:
    before = Board()
    before.set(BOTTOM, LEFT, COLOR_RED)
    published = before.copy()
    published.set(ABOVE, LEFT, COLOR_BLUE)
    published.set(ABOVE - 1, LEFT, COLOR_GREEN)
    return before, published


def side(board: Board, raw: Board, state: BoardState) -> SideResult:
    return SideResult("1P", state, raw, None, board, DriftResult(0, 0, False, False),
                      None, 0, None, raw_cnn_board=raw)


def pipeline(board: Board) -> RecognitionPipeline:
    pipe = RecognitionPipeline.__new__(RecognitionPipeline)
    pipe._sm_1p = pipe._sm_2p = SimpleNamespace(context=SimpleNamespace(confirmed_board=board))
    pipe._landing_entry_evidence = {}
    return pipe


def result(frame: int, first: SideResult, *, active: bool = True) -> PipelineResult:
    second = replace(side(Board(), Board(), BoardState.MENU), side="2P")
    return PipelineResult(frame, frame * persist.FRAME_SEC, active, first, second)


def test_default_on_and_explicit_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(persist.ENV_LANDING_EVIDENCE_COMMIT, raising=False)
    assert persist.landing_entry_enabled()
    monkeypatch.setenv(persist.ENV_LANDING_EVIDENCE_COMMIT, '0')
    assert not persist.landing_entry_enabled()
    monkeypatch.setenv(persist.ENV_LANDING_EVIDENCE_COMMIT, '1')
    assert persist.landing_entry_enabled()


@pytest.mark.parametrize('state', [BoardState.STABLE, BoardState.TSUMO_FALL])
def test_only_first_chain_frame_inherits_visible_landing(state: BoardState) -> None:
    before, visible = boards()
    pipe = pipeline(before)
    prior = result(1, side(visible, visible, state))
    assert pipe._publish_landing_entry(prior) is prior
    current = result(2, side(before, visible, BoardState.CHAIN))
    shown = pipe._publish_landing_entry(current)
    assert shown.p1.confirmed_board == visible
    assert evaluation_result(shown).p1.confirmed_board is before
    assert before.get(ABOVE, LEFT) == COLOR_EMPTY
    following = replace(current, frame_idx=3, time_sec=3 * persist.FRAME_SEC)
    assert pipe._publish_landing_entry(following) is following


@pytest.mark.parametrize('observed', [COLOR_EMPTY, COLOR_RED])
def test_does_not_keep_color_if_current_raw_disagrees(observed: int) -> None:
    before, visible = boards()
    evidence = persist.landing_entry_evidence(before, visible, visible, visible)
    raw = visible.copy()
    raw.set(ABOVE, LEFT, observed)
    raw.set(ABOVE - 1, LEFT, COLOR_EMPTY)
    assert persist.landing_entry_snapshot(before, evidence, raw, visible) is before


def test_requires_support_and_preserves_existing_public_color() -> None:
    before, visible = boards()
    floating = visible.copy()
    floating.set(BOTTOM, LEFT, COLOR_EMPTY)
    assert persist.landing_entry_evidence(before, floating, floating, floating) is None
    evidence = persist.landing_entry_evidence(before, visible, visible, visible)
    assert persist.landing_entry_snapshot(before, evidence, floating, floating) is before
    changed = before.copy()
    changed.set(ABOVE, LEFT, COLOR_RED)
    assert persist.landing_entry_snapshot(changed, evidence, visible, visible).get(ABOVE, LEFT) == COLOR_RED


def test_excludes_hidden_row_and_spawn_cell() -> None:
    before = Board()
    for row in range(TOP + 1, BOTTOM + 1):
        before.set(row, SPAWN, COLOR_BLUE)
    visible = before.copy()
    visible.set(TOP, SPAWN, COLOR_RED)
    visible.set(0, SPAWN, COLOR_BLUE)
    assert persist.landing_entry_evidence(before, visible, visible, visible) is None


@pytest.mark.parametrize('interruption', ['gap', 'inactive', 'ojama'])
def test_does_not_inherit_across_interruption(interruption: str) -> None:
    before, visible = boards()
    pipe = pipeline(before)
    pipe._publish_landing_entry(result(1, side(visible, visible, BoardState.STABLE)))
    if interruption != 'gap':
        pipe._publish_landing_entry(result(2, side(visible, visible, BoardState.OJAMA_FALL),
                                           active=interruption != 'inactive'))
    current = result(3, side(before, visible, BoardState.CHAIN))
    assert pipe._publish_landing_entry(current) is current


def test_keeps_existing_evaluation_board() -> None:
    before, visible = boards()
    pipe = pipeline(before)
    pipe._publish_landing_entry(result(1, side(visible, visible, BoardState.STABLE)))
    evaluation = Board()
    current = result(2, replace(side(before, visible, BoardState.CHAIN), evaluation_confirmed_board=evaluation))
    shown = pipe._publish_landing_entry(current)
    assert shown.p1.confirmed_board == visible
    assert evaluation_result(shown).p1.confirmed_board is evaluation

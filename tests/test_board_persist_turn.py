from collections import Counter
from dataclasses import replace

import pytest

from src.board import Board
from src.board_state_machine import BoardState
from src.board_persist_turn import PersistTurn
from src.recognition_pipeline import PipelineResult, RecognitionPipeline, SideResult


def side(queue: tuple, row: int = 3, state: BoardState = BoardState.STABLE) -> SideResult:
    board = Board()
    board.set(row, 2, 1)
    board.set(row + 1, 2, 2)
    return SideResult("1P", state, board, None, board, None, None, 0, None,
                      next_pair=queue[0], dnext_pair=queue[1], raw_cnn_board=board)


A, B, C = (1, 2), (2, 3), (4, 5)


def test_count_follows_confirmed_preview_and_airborne_motion() -> None:
    turn = PersistTurn()
    for t in (0., .15):
        turn.observe(0, side((A, B)), t)
    turn.observe(0, side((B, C)), .2)
    turn.observe(0, side((B, C)), .35)
    assert turn.counts == [1, 0]
    falling = side((B, C), row=4)
    assert turn.observe(0, falling, .39) == BoardState.TSUMO_FALL
    assert turn.observe(0, falling, .43) == BoardState.STABLE
    assert turn.observe(0, side((B, C), row=5), 1.) == BoardState.STABLE
    assert turn.counts == [1, 0]


def test_board_exit_animation_is_not_a_falling_pair() -> None:
    turn = PersistTurn()
    for t, q in ((0., (A, B)), (.15, (A, B)), (.2, (B, C)), (.35, (B, C))):
        turn.observe(0, side(q), t)
    moved = side((B, C), row=4)
    for col in (0, 1, 3, 4):
        moved.raw_cnn_board.set(10, col, 3)
    assert turn.observe(0, moved, .39) == BoardState.STABLE


def test_effect_and_chain_do_not_get_a_falling_state() -> None:
    turn = PersistTurn()
    for t, q in ((0., (A, B)), (.15, (A, B)), (.2, (B, C)), (.35, (B, C))):
        turn.observe(0, side(q), t)
    assert turn.observe(0, side((B, C), 4, BoardState.CHAIN), .39)==BoardState.CHAIN
    assert turn.observe(0, side((B, C), 5), .43)==BoardState.STABLE


def test_count_switch_and_match_end(monkeypatch: pytest.MonkeyPatch) -> None:
    pipe = RecognitionPipeline.__new__(RecognitionPipeline)
    pipe._tsumo_count_1p = Counter({1: 8})
    pipe._persist_turn = PersistTurn()
    pipe._persist_turn.counts[0] = 7
    monkeypatch.setenv("PUYO_BOARD_PERSIST_ADOPT", "0")
    assert pipe.tsumo_count("1P") == 4
    monkeypatch.setenv("PUYO_BOARD_PERSIST_ADOPT", "1")
    assert pipe.tsumo_count("1P") == 7
    value = PipelineResult(0, 0.0, False, side((A, B)), side((A, B)))
    assert pipe._publish_persist_turn(value) is value
    assert pipe._persist_turn is None


def test_supported_pair_and_moving_preview_do_not_create_a_fall() -> None:
    turn = PersistTurn()
    for t, q in ((0., (A, B)), (.15, (A, B)), (.2, (B, C)), (.35, (B, C))):
        turn.observe(0, side(q), t)
    supported = side((B, C), 4)
    supported.raw_cnn_board.set(6, 2, 3)
    assert turn.observe(0, supported, .39) == BoardState.STABLE
    sliding = side((C, A))
    for t in (.5, .7):
        turn.observe(0, replace(sliding, next_slide_motion=True), t)
    assert turn.counts[0] == 1


def test_public_state_change_preserves_original_boards_and_context() -> None:
    pipe = RecognitionPipeline.__new__(RecognitionPipeline)
    pipe._persist_turn = None
    for frame, (t, q, row) in enumerate(((0., (A, B), 3), (.15, (A, B), 3),
                                        (.2, (B, C), 3), (.35, (B, C), 3), (.39, (B, C), 4))):
        first = side(q, row)
        packet = PipelineResult(frame_idx=frame, time_sec=t, is_match_active=True, p1=first, p2=side((A,B)))
        published = pipe._publish_persist_turn(packet)
    assert first.state == BoardState.STABLE
    assert published.p1.state == BoardState.TSUMO_FALL
    assert published.p1.confirmed_board is first.confirmed_board
    assert published.p1.raw_cnn_board is first.raw_cnn_board
    assert published.p2 is packet.p2

from dataclasses import replace

import pytest

from src.board import Board
from src.board_state_machine import BoardState
from src.recognition_pipeline import PipelineResult, RecognitionPipeline, SideResult
from src.settled_tsumo_count import SettledTsumoCount
from src.tsumo_count_next import OPENING_RESET_SEC, PreviewCount


A, B, C = (1, 2), (4, 4), (3, 5)


def sample(t: float, queue: tuple = (A, B), active: bool = True,
           slide: bool = False, state: BoardState = BoardState.STABLE) -> PipelineResult:
    board = Board()
    side = SideResult("1P", state, board, None, board, None, None, 0, None,
                      next_pair=queue[0], dnext_pair=queue[1], raw_cnn_board=board,
                      next_slide_motion=slide)
    return PipelineResult(0, t, active, side, replace(side, side="2P"))


@pytest.mark.parametrize("board_flag", ["0", "1"])
def test_confirmed_shift_and_common_getter(monkeypatch: pytest.MonkeyPatch, board_flag: str) -> None:
    monkeypatch.setenv("PUYO_BOARD_PERSIST_ADOPT", board_flag)
    count = PreviewCount()
    pipe = RecognitionPipeline.__new__(RecognitionPipeline)
    pipe._preview_count = count
    count.update(sample(0., active=False))
    for t, queue in ((.1, (A, B)), (.24, (A, B)), (.3, (B, C))):
        count.update(sample(t, queue))
    assert pipe.tsumo_count("1P") == pipe.tsumo_count("2P") == 0
    count.update(sample(.44, (B, C)))
    count.update(sample(.50, (B, C), state=BoardState.CHAIN))
    assert pipe.tsumo_count("1P") == pipe.tsumo_count("2P") == 1
    count.update(sample(.6, active=False))
    assert pipe.tsumo_count("1P") is None


def test_clip_already_active_has_no_absolute_origin() -> None:
    count = PreviewCount()
    for t, queue in ((0., (A, B)), (.14, (A, B)), (.2, (B, C)), (.34, (B, C))):
        count.update(sample(t, queue))
    assert count.sides[0].value is None
    assert count.sides[0].reason == "mid_match"


@pytest.mark.parametrize(('enabled', 'seed_match'), [(True, True), (True, False), (False, True)])
def test_chain_advance_requires_matching_seed(monkeypatch: pytest.MonkeyPatch, enabled: bool,
                                              seed_match: bool) -> None:
    import numpy as np
    from src import tsumo_seed_position as pos
    from src.tsumo_count_next import ENV_SEED_CHAIN_ADVANCE

    monkeypatch.setenv(ENV_SEED_CHAIN_ADVANCE, str(int(enabled)))
    pairs = [(2, 3), A, B, C, (5, 5)]
    monkeypatch.setattr(pos, 'seed_rows', lambda: np.array([[a * pos.ABS_BASE + b for a, b in pairs]]))
    counter = PreviewCount(started=True)
    counter.seed = 0
    counter.update(sample(0., (A, B)))
    counter.update(sample(.2, (A, B)))
    queue = B, C if seed_match else (1, 3)
    counter.update(sample(.45, queue, state=BoardState.CHAIN))
    assert counter.sides[0].value == 0
    counter.update(sample(.49, queue, state=BoardState.CHAIN))
    counter.update(sample(.65, queue, state=BoardState.CHAIN))
    assert counter.sides[0].value is None
    counter.update(sample(.7, (None, None), slide=True, state=BoardState.GRAVITY_SETTLE))
    assert counter.sides[0].value == (1 if enabled and seed_match else None)


@pytest.mark.parametrize('enabled', [False, True])
def test_read_gap_resolves_seed_repeat_within_time(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    import numpy as np
    from src import tsumo_seed_position as pos
    from src.tsumo_count_next import ENV_SEED_READ_GAP

    monkeypatch.setenv(ENV_SEED_READ_GAP, str(int(enabled)))
    old, repeated = 49, 55
    pairs = [(5, 5)] * 70
    start = old + pos.FIRST_NEXT_INDEX
    pairs[start:start + 3] = A, B, C
    duplicate = repeated + pos.FIRST_NEXT_INDEX
    pairs[duplicate:duplicate + 2] = B, C
    monkeypatch.setattr(pos, 'seed_rows', lambda: np.array([[a * pos.ABS_BASE + b for a, b in pairs]]))
    counter = PreviewCount()
    for stamp in (0., .2, .45):
        counter.update(sample(stamp, (A, B)))
    assert counter.sides[0].value == old
    for stamp in (1.05, 1.2):
        counter.update(sample(stamp, (B, C)))
    assert counter.sides[0].value == (old + 1 if enabled else None)


def test_cut_with_occupied_boards_after_menu_is_not_an_opening() -> None:
    count = PreviewCount()
    count.update(sample(0., active=False))
    for t in (.1, .24):
        result = sample(t)
        result.p1.raw_cnn_board.set(12, 1, 2)
        count.update(result)
    assert count.sides[0].value is None


def test_missed_preview_and_new_match() -> None:
    count = PreviewCount(started=True)
    count.update(sample(0.))
    count.update(sample(.14))
    count.update(sample(.7, (None, None)))
    assert count.sides[0].reason == "read_gap" and count.sides[0].value is None
    count.update(sample(.8, active=False))
    count.update(sample(.9))
    count.update(sample(1.04))
    assert count.sides[0].value == 0


def test_score_boundary_during_opening_rollover_preserves_observations() -> None:
    pipe = RecognitionPipeline.__new__(RecognitionPipeline)
    tracker = pipe._preview_count = PreviewCount(started=True)
    settled = pipe._settled_tsumo = SettledTsumoCount()
    tracker.update(sample(0.))
    tracker.update(sample(.14))
    tracker.update(sample(.18, (B, C)))
    resets = []

    def reset(match_start_sec: float) -> None:
        resets.append(match_start_sec)
        pipe._preview_count = PreviewCount(started=True)
        pipe._settled_tsumo = SettledTsumoCount()

    pipe.reset = reset
    pipe._reset_for_score_boundary(.20)
    assert resets == [.20] and pipe._preview_count is tracker
    assert pipe._settled_tsumo is settled
    tracker.update(sample(.32, (B, C)))
    assert all(side.value == 1 for side in tracker.sides)


def test_opening_without_two_rollovers_or_after_timeout_is_not_preserved() -> None:
    tracker = PreviewCount(started=True)
    tracker.update(sample(0.))
    tracker.update(sample(.14))
    assert not tracker.same_opening(.2)
    tracker.update(sample(.18, (B, C)))
    assert tracker.same_opening(.20)
    assert not tracker.same_opening(OPENING_RESET_SEC + .01)


@pytest.mark.parametrize("motion", [False, True])
def test_repeated_preview_records_independent_evidence(motion: bool) -> None:
    count = PreviewCount(started=True)
    for t in (0., .14):
        count.update(sample(t, (B, B)))
    assert count.sides[0].value == 0
    count.update(sample(.2, (B, B), slide=motion, state=BoardState.TSUMO_FALL))
    count.update(sample(.3, (B, B)))
    first = count.sides[0].evidence
    count.update(sample(.44, (B, B)))
    assert (first or count.sides[0].evidence) == ("slide+landing" if motion else "landing")
    assert count.sides[0].value is None


def test_incompatible_queue_loses_origin_without_adding_a_hand() -> None:
    count = PreviewCount(started=True)
    for t in (0., .15):
        count.update(sample(t))
    for t in (.2, .4, .72):
        count.update(sample(t, (C, A)))
    assert count.sides[0].value is None
    assert count.sides[0].reason == "discontinuous_queue"

def test_seed_recovers_without_ledger_jump(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    from src import tsumo_seed_position as pos
    pairs = (A, B, C, A, B, A, C, B)
    rows = np.array([[a * pos.ABS_BASE + b for a, b in pairs]])
    monkeypatch.setattr(pos, "seed_rows", lambda: rows)
    count = PreviewCount()
    for t in (0., .14):
        count.update(sample(t, (A, B)))
    # The only occurrence after the first (active) pair is at index 3.
    assert count.sides[0].value == 2
    assert count.sides[0].recovered_after == 1
    assert count.sides[0].placements == 0 and not count.sides[0].advanced
    for t in (.2, .34):
        count.update(sample(t, (B, A)))
    assert count.sides[0].value == 3
    assert count.sides[0].placements == 1 and count.sides[0].advanced


def test_ambiguous_position_still_emits_rollover(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    from src import tsumo_seed_position as pos
    pairs = (B, A, B, C, A, B, C)
    rows = np.array([[a * pos.ABS_BASE + b for a, b in pairs]])
    monkeypatch.setattr(pos, "seed_rows", lambda: rows)
    count = PreviewCount()
    for t in (0., .14):
        count.update(sample(t))
    for t in (.2, .34):
        count.update(sample(t, (B, C)))
    assert count.sides[0].value is None
    assert count.sides[0].placements == 1 and count.sides[0].advanced


def test_identical_window_keeps_all_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    from src import tsumo_seed_position as pos
    pairs = (A, A, B, B, B, C, A)
    monkeypatch.setattr(pos, "seed_rows", lambda: np.array([[a * pos.ABS_BASE + b for a, b in pairs]]))
    cursor = pos.SeedPositions()
    cursor.observe((A, B), False, None)
    cursor.observe((B, B), False, None)
    assert cursor.value(0) is None
    cursor.observe((B, C), False, None)
    assert cursor.value(0) == 3

def test_absolute_recovery_is_not_a_placement() -> None:
    from src.record_redesign_observer import RecordObserver, SideHistory
    observer = RecordObserver()
    history = SideHistory()
    frame = dict(game_idx=0, frame=1, t_sec=1.)
    side = dict(side="1P", confirmed_board=None, landing_diag=None, ledger_dropped=0,
                next_slide_motion=False, chain=None, tsumo_count=None, placement_total=0)
    assert observer._settled(frame, side, history) == []
    observer._start(frame, side, history)
    side.update(placement_total=1, placement_delta=1)
    assert observer._settled(frame, side, history)[0]["tsumo_count"] is None
    side.update(tsumo_count=40, placement_delta=0)
    assert observer._settled(frame, side, history) == []
    assert observer._finish(frame, side, history)["intervening_tsumo"] == 1


def test_absolute_count_missing_for_i1_and_second(monkeypatch: pytest.MonkeyPatch) -> None:
    from math import isnan
    from types import SimpleNamespace
    import numpy as np
    from src.indicators_v2 import tsumo_count_rate
    from src.phase_j._live_ex_frozen.src import dl1k_retr as retr
    assert isnan(tsumo_count_rate(None).raw)
    table = SimpleNamespace(predict_absolute=lambda seed, first, count:
                            np.repeat(np.arange(first, first+count)[:, None], 2, axis=1))
    engine = SimpleNamespace(knowledge=SimpleNamespace(lookup=SimpleNamespace(table=table)),
                             absolute_tsumo_counts=(None, 12))
    monkeypatch.setattr(retr, "game_seed", lambda engine: 7)
    assert retr.seed_pairs(engine, 0, False) == (None, "pos_unknown")
    assert retr.seed_pairs(engine, 1, False)[0][0] == (12, 12)
    assert retr.seed_pairs(engine, 1, True)[0][0] == (13, 13)

@pytest.mark.parametrize('drop_game,flag,allowed', [(2, '1', True), (1, '1', False), (None, '1', False), (2, '0', False)])
def test_retr_position_fallback_only_in_dropped_game(monkeypatch: pytest.MonkeyPatch,
                                                   drop_game: int | None, flag: str, allowed: bool) -> None:
    from types import SimpleNamespace
    import numpy as np
    from src.phase_j import live_retr_position_fallback as fallback
    from src.phase_j._live_ex_frozen.src import dl1k_retr as retr, dl1k_retr_history as history

    monkeypatch.setenv(fallback.ENV, flag)
    monkeypatch.setattr(retr, 'seed_pairs', retr.seed_pairs)
    monkeypatch.setattr(retr, 'game_seed', lambda engine: 7)
    recovered = [(4, 5)] * retr.DEPTH
    monkeypatch.setattr(history, 'recover', lambda *args: recovered)
    table = SimpleNamespace(predict_absolute=lambda seed, first, count:
                            np.repeat(np.arange(first, first+count)[:, None], 2, axis=1))
    engine = SimpleNamespace(knowledge=SimpleNamespace(lookup=SimpleNamespace(table=table)),
                             absolute_tsumo_counts=(None, 12), state=SimpleNamespace(game_idx=2),
                             _retr_position_drop_game=drop_game)
    assert fallback.install()
    assert not fallback.install()
    assert retr.seed_pairs(engine, 0, False) == ((recovered, 'ok') if allowed else (None, 'pos_unknown'))
    assert retr.seed_pairs(engine, 1, False)[0][0] == (12, 12)
    assert engine.absolute_tsumo_counts == (None, 12)


def test_retr_position_drop_is_sent_only_for_dropped_input(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from src.phase_j.live_ex_capture import CaptureEx
    from src.phase_j.live_retr_position_fallback import ENV

    raw = dict(state={'state': 'STABLE'})
    row = dict(game_idx=2, _v49f={'raw': (raw, raw)})
    frame = SimpleNamespace(media_sec=3.0, dropped_before=0)
    monkeypatch.setenv(ENV, '1')
    capture = CaptureEx()
    assert 'retr_position_dropped' not in capture.capture(None, frame, row)
    frame.dropped_before = 1
    assert capture.capture(None, frame, row)['retr_position_dropped'] is True
    monkeypatch.setenv(ENV, '0')
    assert 'retr_position_dropped' not in CaptureEx().capture(None, frame, row)


def test_exit_identical_window_waits_for_linked_position(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    from src import tsumo_seed_position as pos
    pairs = (C, A, B, B, B, C, A)
    monkeypatch.setattr(pos, "seed_rows", lambda: np.array([[a * pos.ABS_BASE + b for a, b in pairs]]))
    count = PreviewCount(started=True)
    for start, queue in ((0., (A, B)), (.2, (B, B)), (.4, (B, C))):
        for t in (start, start+.14):
            count.update(sample(t, queue))
    assert count.sides[0].value == 2
    assert count.sides[0].placements == 2

def test_first_confirmed_roll_after_read_gap_still_places_one() -> None:
    count = PreviewCount(started=True)
    for t in (0., .14):
        count.update(sample(t))
    count.update(sample(.7, (None, None)))
    assert count.sides[0].value is None
    for t in (.8, .94):
        count.update(sample(t, (B, C)))
    assert count.sides[0].advanced and count.sides[0].placements == 1

def test_disconnected_shifted_cells_are_not_a_stable_queue() -> None:
    before = ((1, 4), (2, 5))
    assert PreviewCount.intermediate(before, sample(0, ((4, 2), (5, 2))).p1)
    assert not PreviewCount.intermediate(before, sample(0, ((2, 5), (2, 2))).p1)


def test_conflict_needs_linked_shift_and_published_missing_frame() -> None:
    from src.tsumo_count_next import PreviewSide
    side = PreviewSide(value=30, floor=30, floor_time=0.)
    for stamp in (1., 2., 3.):
        PreviewCount.reconcile(side, 75, stamp)
        assert side.value == 30
    side.placements += 1
    side.value += 1
    PreviewCount.reconcile(side, 76, 4.)
    assert side.value is None
    side.unknown_frames += 1
    PreviewCount.reconcile(side, 76, 4.01)
    assert side.value is None
    PreviewCount.reconcile(side, 76, 7.)
    assert side.value is None
    PreviewCount.reconcile(side, 77, 7.2)
    assert side.value == 77


def test_recovery_rejects_earlier_or_impossibly_fast_positions() -> None:
    from src.tsumo_count_next import MIN_PLACEMENT_SEC, PreviewSide
    side = PreviewSide(floor=7, floor_time=2., unknown_frames=1)
    PreviewCount.reconcile(side, 6, 20.)
    assert side.value is None
    PreviewCount.reconcile(side, 9, 2.+MIN_PLACEMENT_SEC)
    assert side.value is None
    PreviewCount.reconcile(side, 9, 2.+2*MIN_PLACEMENT_SEC)
    assert side.value is None
    PreviewCount.reconcile(side, 10, 2.+3*MIN_PLACEMENT_SEC)
    assert side.value == 10


def test_same_frame_loss_cannot_bypass_conflict_check() -> None:
    from src.tsumo_count_next import PreviewSide
    side = PreviewSide(floor=30, floor_time=0., reason="identical_preview")
    PreviewCount.reconcile(side, 75, 10.)
    assert side.value == 30 and side.reason == "position_suspect"
    PreviewCount.reconcile(side, 75, 20.)
    assert side.value == 30

def test_paused_mid_slide_does_not_replace_trusted_position(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    from src import tsumo_seed_position as pos
    q0, q1, q2 = (1, 4), (2, 5), (2, 2)
    middle = ((4, 2), (5, 2))
    pairs = [(3, 3)] * 80
    pairs[31:34] = [q0, q1, q2]
    pairs[76:78] = middle
    monkeypatch.setattr(pos, "seed_rows", lambda: np.array([[a * pos.ABS_BASE+b for a,b in pairs]]))
    counter = PreviewCount()
    for step in range(6):
        counter.update(sample(step/30, (q0, q1)))
    assert counter.sides[0].value == 30
    for step in range(6, 80):
        counter.update(sample(step/30, middle))
        assert counter.sides[0].value == 30 and counter.sides[0].placements == 0
    for step in (80, 81):
        counter.update(sample(step/30, (q1, q2)))
    assert counter.sides[0].value == 31 and counter.sides[0].placements == 1

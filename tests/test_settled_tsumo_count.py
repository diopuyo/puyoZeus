from dataclasses import replace

import numpy as np
import pytest

from src.board import Board
from src.board_state_machine import BoardState
from src.chain_detector import ChainEvent
from src.phase_j.live_bridge import PipelineView
from src.recognition_pipeline import PipelineResult
from src.settled_tsumo_count import SettledTsumoCount, _Side, _project
from src.tsumo_count_next import PreviewCount
from src.tsumo_seed_position import ABS_BASE
from tests.test_tsumo_count_next import A, B, C, sample


def picture(stamp: float, first: int = 0, second: int = 0, score: int = 0,
            state: BoardState = BoardState.STABLE, queue: tuple = (A, B)) -> PipelineResult:
    actual = sample(stamp, queue,state=state)
    players = []
    for player,count in zip((actual.p1,actual.p2),(first,second),strict=True):
        field = Board()
        for x in range(2*count):
            field.set(12,x,1+x%2)
        players.append(replace(player,score=score,raw_cnn_board=field,confirmed_board=field))
    return replace(actual,p1=players[0],p2=players[1])


@pytest.fixture
def first_three_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = np.array([[a * ABS_BASE + b for a, b in (A, B, C)]])
    monkeypatch.setattr('src.settled_tsumo_count.seed_rows', lambda: rows)


def test_advances_at_confirmed_contact_before_next_moves() -> None:
    counter = SettledTsumoCount()
    helper = PreviewCount(started=True)
    counter.start()
    assert counter.observe(picture(0.),helper)==(0,0)
    assert counter.observe(picture(.3,first=1,score=12),helper)==(None,0)
    assert counter.observe(picture(.34,first=1,score=12),helper)==(1,0)
    assert helper.sides[0].value==0
    assert counter.observe(picture(.44,first=1,score=12),helper)==(1,0)
    helper.sides[0].value=1
    assert counter.observe(picture(.5,first=1,score=12,queue=(B,C)),helper)==(1,0)


def test_duplicate_receipt_does_not_add_a_second_placement() -> None:
    counter,helper = SettledTsumoCount(),PreviewCount(started=True)
    counter.start()
    counter.observe(picture(0.),helper)
    counter.settled('1P',.3,(1,2))
    counter.observe(picture(.3,first=1,score=12),helper)
    counter.observe(picture(.34,first=1,score=12),helper)
    counter.settled('1P',.4,(1,2))
    assert counter.observe(picture(.44,first=1,score=12),helper)==(1,0)


def test_distinct_placements_advance_while_preview_number_is_unchanged() -> None:
    counter,helper = SettledTsumoCount(),PreviewCount(started=True)
    counter.start()
    counter.observe(picture(0.),helper)
    counter.observe(picture(.3,first=1,score=12),helper)
    assert counter.observe(picture(.34,first=1,score=12),helper)[0]==1
    counter.observe(picture(.5,first=1,score=12,queue=(B,C)),helper)
    counter.observe(picture(.54,first=1,score=12,queue=(B,C)),helper)
    counter.observe(picture(.8,first=2,score=24,queue=(B,C)),helper)
    assert counter.observe(picture(.84,first=2,score=24,queue=(B,C)),helper)[0]==2


def test_contact_before_ojama_fall_is_counted_once() -> None:
    counter,helper = SettledTsumoCount(),PreviewCount(started=True)
    counter.start()
    counter.observe(picture(0.),helper)
    assert counter.observe(picture(.3,first=1,score=12),helper)[0] is None
    assert counter.observe(picture(.34,first=1,score=12,state=BoardState.OJAMA_FALL),helper)[0]==1
    assert counter.observe(picture(.40,first=1,score=12,state=BoardState.OJAMA_FALL),helper)[0]==1


def test_visible_contact_and_inferred_hidden_piece_can_complete_a_pair() -> None:
    counter = SettledTsumoCount()
    helper = PreviewCount(started=True)
    base = Board()
    for row in range(2, 13):
        base.set(row, 0, 1 + row % 2)
    opening = picture(0.)
    opening = replace(opening, p1=replace(opening.p1, raw_cnn_board=base, confirmed_board=base))
    assert counter.observe(opening, helper)[0] == 0
    raw = Board.from_list(base._grid.tolist())
    raw.set(1, 0, 3)
    confirmed = Board.from_list(raw._grid.tolist())
    confirmed.set(0, 0, 3)
    landing = replace(opening, time_sec=.3, p1=replace(opening.p1, raw_cnn_board=raw, confirmed_board=confirmed))
    assert counter.observe(landing, helper)[0] is None
    assert counter.observe(replace(landing, time_sec=.34), helper)[0] == 1


def test_input_resumption_keeps_contact_seen_before_the_seed_is_known(first_three_pairs: None) -> None:
    counter, helper = SettledTsumoCount(), PreviewCount()
    counter.hold()
    assert counter.observe(picture(0., queue=(B, C)), helper)[0] is None
    assert counter.observe(picture(.08, first=1, queue=(B, C)), helper)[0] is None
    helper.seed = 0
    helper.sides[0].value = 0
    assert counter.observe(picture(.12, first=1, queue=(B, C)), helper)[0] == 1


def test_ojama_animation_can_obscure_columns_away_from_contact(first_three_pairs: None) -> None:
    counter, helper = SettledTsumoCount(), PreviewCount(started=True)
    helper.seed = 0
    original = picture(0., queue=(B, C))
    noisy = Board()
    for row in range(10, 13):
        noisy.set(row, 5, 3)
    initial = replace(original, p1=replace(original.p1, raw_cnn_board=noisy, confirmed_board=noisy))
    assert counter.observe(initial, helper)[0] == 0
    landing = picture(.30, first=1, state=BoardState.OJAMA_FALL, queue=(B, C))
    assert counter.observe(landing, helper)[0] is None
    assert counter.observe(replace(landing, time_sec=.38), helper)[0] == 1


def test_opening_reads_a_pair_already_in_contact_on_the_first_observation() -> None:
    counter, helper = SettledTsumoCount(), PreviewCount(started=True)
    counter.start()
    assert counter.observe(picture(.3, first=1), helper)[0] == 0
    assert counter.observe(picture(.34, first=1), helper)[0] is None
    assert counter.observe(picture(.38, first=1), helper)[0] == 1


def test_previous_confirmed_board_cannot_settle_a_pair_that_is_still_moving() -> None:
    counter, helper = SettledTsumoCount(), PreviewCount(started=True)
    counter.start()
    counter.observe(picture(0.), helper)
    contact = picture(.3, first=1)
    assert counter.observe(contact, helper)[0] is None
    moving = picture(.34)
    moving = replace(moving, p1=replace(moving.p1, confirmed_board=contact.p1.confirmed_board))
    assert counter.observe(moving, helper)[0] == 0


def test_current_chain_event_confirms_contact_once_when_placement_was_obscured() -> None:
    counter, helper = SettledTsumoCount(), PreviewCount(started=True)
    helper.sides[0].value=1
    assert counter.observe(picture(0., first=1), helper)[0] == 1
    first = ChainEvent(trigger_sec=.3, end_sec=.5, before_board=Board(), chain_count=1,
                       total_erased=4, total_score=40, base_score=40, all_clear_bonus_applied=False,
                       ojama_sent=0, leftover_score=40, is_all_clear=False)
    result = picture(.5, first=1, state=BoardState.CHAIN)
    observed = replace(result, p1=replace(result.p1, chain_event=first))
    assert counter.observe(observed, helper)[0] == 2
    assert counter.observe(replace(observed, time_sec=.53), helper)[0] == 2


def test_estimated_chain_needs_observed_score_before_it_can_confirm_contact() -> None:
    counter, helper = SettledTsumoCount(), PreviewCount(started=True)
    helper.sides[0].value=1
    counter.observe(picture(0., first=1), helper)
    possible = ChainEvent(trigger_sec=.3, end_sec=.5, before_board=Board(), chain_count=1,
                          total_erased=4, total_score=40, base_score=40, all_clear_bonus_applied=False,
                          ojama_sent=0, leftover_score=40, is_all_clear=False, score_estimated=True)
    result = picture(.5, first=1, score=100, state=BoardState.CHAIN)
    result = replace(result, p1=replace(result.p1, chain_event=possible))
    assert counter.observe(result, helper)[0] == 1
    actual = replace(result, time_sec=.6, p1=replace(result.p1, score=140))
    assert counter.observe(actual, helper)[0] == 2


def test_opening_graphics_cannot_settle_a_pair_through_a_chain_state() -> None:
    counter, helper = SettledTsumoCount(), PreviewCount(started=True)
    counter.start()
    counter.observe(picture(0.), helper)
    assert counter.observe(picture(.3, first=1, state=BoardState.CHAIN), helper)[0] == 0
    assert counter.observe(picture(.34, first=1, state=BoardState.CHAIN), helper)[0] == 0
    assert counter.observe(picture(.5), helper)[0] == 0
    assert counter.observe(picture(.8, first=1), helper)[0] is None
    assert counter.observe(picture(.84, first=1), helper)[0] == 1


def test_opening_after_ordinary_boundary_waits_for_supported_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('PUYO_LIVE_CHAIN_REGEN_CARRY', '1')
    counter, helper = SettledTsumoCount(), PreviewCount(started=True)
    counter.start()
    counter.observe(picture(0.), helper)
    for tick in range(5):
        result = picture(.3 + tick / 30, first=1, score=13, state=BoardState.GRAVITY_SETTLE)
        assert counter.observe(replace(result, p1=replace(result.p1, confirmed_board=None)), helper)[0] == 0
    final = picture(.3 + 5 / 30, first=1, score=13, state=BoardState.GRAVITY_SETTLE)
    assert counter.observe(replace(final, p1=replace(final.p1, confirmed_board=None)), helper)[0] == 1


def test_first_two_contacts_can_be_seen_despite_a_delayed_match_state() -> None:
    counter, helper = SettledTsumoCount(), PreviewCount(started=True)
    counter.start()
    counter.observe(picture(0.), helper)
    assert counter.observe(picture(.3, first=1, score=12, state=BoardState.MENU), helper)[0] is None
    assert counter.observe(picture(.38, first=1, score=12, state=BoardState.MENU), helper)[0] == 1
    assert counter.observe(picture(.6, first=2, score=24), helper)[0] is None
    assert counter.observe(picture(.64, first=2, score=24), helper)[0] == 2


def test_opening_queue_can_confirm_the_second_contact_without_a_shift() -> None:
    previous = Board()
    previous.set(12, 0, 4)
    previous.set(11, 0, 1)
    raw = previous.copy()
    raw.set(12, 1, A[0])
    raw.set(11, 1, A[1])
    queue = tuple(x * ABS_BASE + y for x, y in (A, B))
    side = _Side(phase=0, count=1, queue=queue, landed_at=0., landed_floor=previous._grid)
    player = replace(picture(.5, score=25).p1, raw_cnn_board=raw, confirmed_board=previous)
    assert side.observe(player, None, None, .5, recover_contacts=True) is None
    assert side.observe(player, None, None, .54, recover_contacts=True) == 2
    assert side.observe(player, None, None, .58, recover_contacts=True) == 2


def test_covered_empty_board_requires_a_settled_vertical_pair_and_fixed_score() -> None:
    raw = Board()
    raw.set(2, 2, 9)
    raw.set(11, 5, 4)
    raw.set(12, 5, 5)
    side = _Side(phase=2, count=2, base=Board()._grid, falling_at=.96)
    player = replace(picture(1., score=2173, state=BoardState.OJAMA_FALL).p1, raw_cnn_board=raw)
    assert side.observe(player, None, None, 1., recover_contacts=True) == 2
    player = replace(player, score=2174)
    for tick in range(1, 4):
        assert side.observe(player, None, None, 1. + tick / 30, recover_contacts=True) == 2
    assert side.observe(player, None, None, 1. + 4 / 30, recover_contacts=True) == 3
    assert side.observe(player, None, None, 1. + 5 / 30, recover_contacts=True) == 3


def test_ground_read_gap_after_rollover_cannot_count_the_same_cells_twice() -> None:
    counter, helper = SettledTsumoCount(), PreviewCount(started=True)
    counter.start()
    counter.observe(picture(0.), helper)
    counter.observe(picture(.3, first=1), helper)
    assert counter.observe(picture(.34, first=1), helper)[0] == 1
    helper.sides[0].value=1
    assert counter.observe(picture(.5, queue=(B,C)), helper)[0] == 1
    assert counter.observe(picture(.6, first=1, queue=(B,C)), helper)[0] == 1
    assert counter.observe(picture(.64, first=1, queue=(B,C)), helper)[0] == 1


def test_confirmed_contact_recovers_after_a_raw_board_read_overlays_empty_cells(first_three_pairs: None) -> None:
    counter, helper = SettledTsumoCount(), PreviewCount(started=True)
    counter.start()
    helper.seed = 0
    helper.sides[0].value = 1
    base = Board()
    base.set(12, 0, 2)
    obscured = Board()
    obscured.set(12, 0, 2)
    obscured.set(11, 0, 1)
    obscured.set(10, 0, 3)
    placed = Board()
    placed.set(12, 0, 2)
    placed.set(11, 0, B[0])
    placed.set(10, 0, B[1])

    def observe(stamp: float, raw: Board, confirmed: Board) -> int | None:
        current = picture(stamp, score=60, queue=(None, None))
        player = replace(current.p1, raw_cnn_board=raw, confirmed_board=confirmed)
        return counter.observe(replace(current, p1=player), helper)[0]

    assert observe(.2, obscured, base) == 1
    assert observe(.5, placed, base) == 1
    assert observe(.6, placed, placed) is None
    assert observe(.64, placed, placed) == 2


def test_contact_uses_cells_seen_empty_while_the_previous_chain_settled(first_three_pairs: None) -> None:
    counter, helper = SettledTsumoCount(), PreviewCount(started=True)
    counter.start()
    helper.seed = 0
    helper.sides[0].value = 1
    lower = Board()
    lower.set(12, 0, 2)
    lower.set(12, 1, 3)
    earlier = Board()
    earlier.set(12, 0, 2)
    earlier.set(12, 1, 3)
    earlier.set(11, 0, 1)
    placed = Board()
    placed.set(12, 0, 2)
    placed.set(12, 1, 3)
    placed.set(11, 0, B[0])
    placed.set(11, 1, B[1])

    def observe(stamp: float, raw: Board, confirmed: Board | None, state: BoardState) -> int | None:
        current = picture(stamp, score=60, state=state, queue=(None, None))
        player = replace(current.p1, raw_cnn_board=raw, confirmed_board=confirmed)
        return counter.observe(replace(current, p1=player), helper)[0]

    assert observe(.2, earlier, earlier, BoardState.STABLE) == 1
    assert observe(.4, lower, None, BoardState.GRAVITY_SETTLE) == 1
    assert observe(.44, lower, None, BoardState.GRAVITY_SETTLE) == 1
    assert observe(.56, placed, placed, BoardState.STABLE) is None
    assert observe(.60, placed, placed, BoardState.STABLE) == 2


def test_erase_during_chain_releases_the_old_contact_after_two_reads() -> None:
    cells = ((11, 0, 1), (12, 0, 1))
    side = _Side(last_contact=cells)
    empty = Board()
    previous = Board()
    for y, x, c in cells:
        previous.set(y, x, c)

    side.release_cleared_contact(BoardState.CHAIN, empty._grid, previous._grid, .1)
    assert side.last_contact == cells
    side.release_cleared_contact(BoardState.CHAIN, empty._grid, previous._grid, .14)
    assert side.last_contact is None


def test_airborne_pair_does_not_confirm_an_unrelated_contact() -> None:
    cells = ((8, 0, 1), (9, 0, 1))
    side = _Side()
    confirmed = Board()

    assert side.contact_with_airborne_pair(cells, confirmed._grid, airborne=True)
    confirmed.set(9, 0, 1)
    assert side.contact_with_airborne_pair(cells, confirmed._grid, airborne=False)
    confirmed.set(8, 0, 1)
    assert not side.contact_with_airborne_pair(cells, confirmed._grid, airborne=False)


def test_horizontal_pair_on_high_support_stays_pending_with_a_conflicting_landing() -> None:
    cells = ((4, 1, 1), (4, 2, 3))
    side = _Side(phase=36, phase_since=.20, count=36, pair=(1, 3), falling_at=.50,
                 receipt=(.54, (2, 5)), pending=(cells, .50), pending_score=30)
    floor = Board()
    floor.set(5, 1, 5)
    floor.set(5, 2, 5)
    player = picture(.58, score=30).p1

    assert side.confirm_contact(cells, player, floor._grid, .58, noisy=False) is None
    assert side.contact_uncertain
    assert side.count == 36


@pytest.mark.parametrize('seed', [None, 0])
def test_repeated_preview_can_rearm_a_split_pair(seed: int | None, monkeypatch: pytest.MonkeyPatch) -> None:
    counter, helper = SettledTsumoCount(), PreviewCount(started=True)
    counter.start()
    pair = (4, 5)
    queue = (pair, pair)
    rows = np.array([[a * ABS_BASE + b for a, b in (A, pair, pair, pair)]])
    monkeypatch.setattr('src.settled_tsumo_count.seed_rows', lambda: rows)
    helper.seed = seed
    counter.observe(picture(.0, queue=queue), helper)
    counter.observe(picture(.3, first=1, queue=queue), helper)
    assert counter.observe(picture(.34, first=1, queue=queue), helper)[0] == 1

    def observe(stamp: float, suspended: bool) -> int | None:
        state = BoardState.TSUMO_FALL if suspended else BoardState.STABLE
        result = picture(stamp, first=1, state=state, queue=queue)
        field = result.p1.raw_cnn_board
        assert field is not None
        field.set(12, 3, pair[0])
        field.set(8 if suspended else 12, 4, pair[1])
        return counter.observe(result, helper)[0]

    assert observe(.6, suspended=True) == 1
    assert observe(.72, suspended=False) is None
    assert observe(.76, suspended=False) == 2


@pytest.mark.parametrize('preview_changes', [False, True])
def test_recent_confirmed_landing_survives_until_seed_is_known(
    preview_changes: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    counter, helper = SettledTsumoCount(), PreviewCount()
    queue = (B, C)
    rows = np.array([[a * ABS_BASE + b for a, b in (C, A, B, C)]])
    monkeypatch.setattr('src.settled_tsumo_count.seed_rows', lambda: rows)
    counter.observe(picture(.10, queue=queue), helper)
    counter.settled('1P', .20, A)
    assert counter.observe(picture(.20, first=1, queue=queue), helper)[0] is None
    assert counter.observe(picture(.24, first=1, queue=queue), helper)[0] is None
    if preview_changes:
        counter.observe(picture(.30, first=1, queue=(C, B)), helper)
    helper.seed = 0
    helper.sides[0].value = 1
    result = picture(.45, first=1, state=BoardState.OJAMA_FALL, queue=queue)
    assert counter.observe(result, helper)[0] == (1 if preview_changes else 2)


def test_garbage_overlay_withholds_a_possible_vertical_landing() -> None:
    board = Board()
    board.set(12, 2, 3)
    raw = Board()
    raw.set(12, 2, 3)
    raw.set(11, 2, 2)
    raw.set(10, 2, 1)
    raw.set(9, 2, 2)
    side = _Side(phase=8, count=8, pair=A, base=board._grid, confirmed_base=board._grid)
    player = picture(1., state=BoardState.OJAMA_FALL).p1
    player = replace(player, raw_cnn_board=raw, confirmed_board=board)
    assert side.observe(player, None, None, 1.) is None
    assert side.count == 8


def test_vertical_landing_ignores_inferred_hidden_cell_during_garbage_animation() -> None:
    base = Board()
    for row in range(3, 13):
        base.set(row, 1, 4)
    cnn, stale = base.copy(), base.copy()
    cnn.set(1, 1, 2)
    cnn.set(2, 1, 5)
    cnn.set(2, 4, 5)
    stale.set(0, 1, 1)
    stale.set(1, 1, 2)
    stale.set(2, 1, 1)
    side = _Side(phase=33, count=33, pair=(2, 5), base=base._grid,
                 confirmed_base=base._grid, phase_started_on_stable_board=True)
    player = picture(1., score=297, state=BoardState.OJAMA_FALL).p1
    player = replace(player, raw_cnn_board=cnn, confirmed_board=stale)
    for tick in range(3):
        assert side.observe(player, None, None, 1. + tick / 30, recover_contacts=True) != 34
    assert side.observe(player, None, None, 1.1, recover_contacts=True) == 34


def test_vertical_projection_uses_the_same_cell_order_as_contact() -> None:
    field = Board()
    assert _project(field._grid, A, (5, 1, -1, 0)) == ((11, 1, 2), (12, 1, 1))


def test_supported_pivot_can_still_move_before_landing() -> None:
    cells = ((4, 4, 1), (5, 4, 2))
    floor = Board()._grid
    side = _Side(phase=7, count=7, pair=A, pending=(cells, .4), pending_score=12,
                 falling_at=.4, flying_at=.37, projected={((5, 3, 1), (5, 4, 2))})
    during_rotation = picture(.47, score=12).p1
    assert side.confirm_contact(cells, during_rotation, floor, .47, False) is None
    assert side.confirm_contact(cells, during_rotation, floor, .56, False) is None
    assert side.count == 7


def test_top_contact_in_garbage_does_not_use_old_unrelated_landing() -> None:
    board, raw = Board(), Board()
    for y in range(3, 13):
        board.set(y, 5, 4)
        raw.set(y, 5, 4)
    raw.set(1, 5, 2)
    raw.set(2, 5, 3)
    cells = ((1, 5, 2), (2, 5, 3))
    side = _Side(phase=9, count=9, pair=(2, 3), base=board._grid, confirmed_base=board._grid,
                 pending=(cells, .95), falling_at=.80, receipt=(.20, (1, 1)))
    player = picture(1., state=BoardState.OJAMA_FALL).p1
    player = replace(player, raw_cnn_board=raw, confirmed_board=board)
    assert side.observe(player, None, None, 1.) is None
    assert side.count == 9


def test_chain_state_without_a_confirmed_event_withholds_an_untracked_turn() -> None:
    result = picture(1., state=BoardState.CHAIN)
    side = _Side(phase=7, count=7, phase_since=.5)
    assert side.observe(result.p1, None, None, 1.) is None
    assert side.count == 7


def test_split_same_color_pair_can_still_roll_off_its_support() -> None:
    base = Board()._grid
    raw, ground = base.copy(), base.copy()
    raw[10, 4] = ground[10, 4] = raw[10, 5] = 2
    cells = ((9, 4, 2), (10, 4, 2))
    side = _Side(phase=8, count=8, pair=(2, 2), base=base, pending=(cells, .4), pending_score=12,
                 falling_at=.4, receipt=(.44, (1, 2)))
    side.remember_split_pivot(raw, ground, .37)
    player = picture(.47, score=12).p1
    assert side.confirm_contact(cells, player, ground, .47, False) is None
    assert side.count == 8
    placed = ((10, 4, 2), (10, 5, 2))
    assert side.confirm_contact(placed, player, raw, .50, False) is None
    assert side.confirm_contact(placed, player, raw, .54, False) == 9


def test_top_pair_can_be_confirmed_after_moving_off_and_back() -> None:
    cells = ((1, 3, 2), (1, 4, 4))
    before = Board()._grid
    before[2:, 3:5] = 1
    visible = before.copy()
    visible[1, 3:5] = [2, 4]
    side = _Side(disputed_top=(cells, 12), top_contact_score=12, contact_uncertain=True)
    player = picture(.4, score=12).p1
    assert side.recovered_top_contact(player, before, visible, .4) is None
    overlay = replace(player, state=BoardState.OJAMA_FALL, score=13)
    assert side.recovered_top_contact(overlay, visible, visible, .5) is None
    assert side.recovered_top_contact(overlay, before, visible, .53) is None
    assert side.recovered_top_contact(overlay, visible, visible, .57) == cells


def test_resume_keeps_the_analyzed_count_and_withholds_uncertain_publication() -> None:
    side = _Side(phase=7, count=7)
    garbage = picture(1., score=12, state=BoardState.OJAMA_FALL).p1
    assert side.count_after_hold(True, 6, 7, 7, garbage, 1.) == 7
    assert side.count_after_hold(True, 7, 7, 7, garbage, 2.) is None
    assert side.count == 7
    assert side.count_after_hold(False, 7, 7, 8, garbage, 2.1) == 8


def test_changed_preview_during_garbage_waits_for_confirmation(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = np.array([[a * ABS_BASE + b for a, b in (C, B, A, C, B)]])
    monkeypatch.setattr('src.settled_tsumo_count.seed_rows', lambda: rows)
    side = _Side(phase=1, count=1, pair=B, phase_since=.5)
    player = picture(.8, state=BoardState.OJAMA_FALL, queue=(C, B)).p1
    assert side.observe(player, 1, 0, .8) is None
    assert side.count == 1
    assert side.observe(player, 1, 0, .84) == 2


def test_one_obscured_cell_after_a_scored_contact_withholds_the_old_count() -> None:
    board = Board()
    raw = Board()
    raw.set(5, 3, 5)
    cells = ((5, 3, 5), (5, 4, 3))
    side = _Side(phase=12, count=12, pair=(3, 5), base=board._grid, pending=(cells, .8),
                 last_contact_read=(cells, .8), pending_score=10)
    player = picture(.84, score=12).p1
    player = replace(player, raw_cnn_board=raw, confirmed_board=board)
    assert side.observe(player, None, None, .84) is None
    assert side.count == 12


def test_known_count_survives_chain_and_input_hold() -> None:
    counter,helper = SettledTsumoCount(),PreviewCount(started=True)
    counter.start()
    counter.observe(picture(0.),helper)
    counter.observe(picture(.3,first=1,score=12),helper)
    counter.observe(picture(.34,first=1,score=12),helper)
    assert counter.observe(picture(.5,score=200,state=BoardState.CHAIN),helper)[0]==1
    counter.hold()
    inactive=replace(picture(.6),is_match_active=False)
    assert counter.observe(inactive,helper)==(None,None)
    helper.sides[0].value=1
    assert counter.observe(picture(.75,score=200),helper)[0]==1
    counter.start()
    assert counter.observe(picture(1.),PreviewCount(started=True))==(0,0)


def test_public_number_keeps_the_evaluation_input_separate() -> None:
    view=PipelineView((None,2),(None,None),(0,0),(False,False),evaluation_counts=(5,6))
    assert view.counts==(None,2)
    assert tuple(view.tsumo_count(s) for s in ('1P','2P'))==(5,6)

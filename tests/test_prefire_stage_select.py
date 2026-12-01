"""発火盤を式から捏造せず、実際の候補と段を照合する。"""
from src.prefire_stage_select import select
from src.record_prefire_selection import PrefireSelection
from src.record_redesign_observer import RecordObserver


def board(count: int = 4) -> list[list[int]]:
    value = [[0]*6 for _ in range(13)]
    value[-1][:count] = [1]*count
    return value


def step(left: int = 40, right: int = 1) -> dict:
    return dict(left=left, right=right, erased=left//10, multiplier=right, product=left*right)


def candidates(value: list, state: str = 'STABLE') -> list[dict]:
    return [dict(t=t, board=value, state=state) for t in (.9, 1.)]


def test_selects_observed_landed_board_instead_of_early_board() -> None:
    selected = select(board(), candidates(board(5)), [step(50,2)], 1., True)
    assert selected['board'] == board(5)
    assert selected['source_t'] == 1.


def test_unknown_is_not_filled_with_colour_or_garbage() -> None:
    value = board(5)
    value[-1][0] = 10
    assert select(value, candidates(value), [step(50,2)], 1.)['board'] is None


def test_single_frame_glow_is_not_supported() -> None:
    assert select(None, candidates(board())[:1], [step()], 1., True)['board'] is None


def test_floating_pair_or_ghost_is_rejected() -> None:
    value = board()
    value[8][5] = value[9][5] = 2
    assert select(None, candidates(value), [step()], 1., True)['board'] is None


def test_ojama_fall_is_not_a_landed_candidate() -> None:
    assert select(None, candidates(board(), 'OJAMA_FALL'), [step()], 1., False, True)['board'] is None


def test_later_stage_is_not_compared_to_first_stage() -> None:
    value = board()
    value[11][:4], value[10][3] = [2,2,2,1], 2
    selected = select(None, candidates(value), [step(40,8)], 1., True)
    assert selected['board'] == value


def test_no_matching_candidate_and_outside_window_are_unknown() -> None:
    assert select(None, candidates(board()), [step(50,2)], 1.)['board'] is None
    assert select(None, candidates(board()), [step()], 10.)['board'] is None


def test_default_observer_has_no_selector() -> None:
    assert RecordObserver().prefire_selector is None


def test_game_boundary_discards_previous_candidates() -> None:
    selector = PrefireSelection(True, True)
    side = dict(side='1P', state='STABLE', raw_cnn_board=board(), confirmed_board=board())
    selector.observe(dict(game_idx=0,t_sec=0.,frame=0), side, [])
    selector.observe(dict(game_idx=1,t_sec=1.,frame=30), side, [])
    assert len(selector.buffers['1P']) == 1


def test_matching_existing_origin_is_not_replaced_by_later_candidates() -> None:
    selected = select(board(), candidates(board(5)), [step()], 1., True, True)
    assert selected['board'] == board()


def test_publication_does_not_reuse_a_different_fire() -> None:
    from dataclasses import make_dataclass
    from types import SimpleNamespace
    from src.record_prefire_selection import publication
    Side = make_dataclass('Side', ['chain_event', 'prefire_snapshot'])
    Result = make_dataclass('Result', ['p1', 'p2'])
    selector = PrefireSelection()
    selector.fires['1P'] = dict(trigger=1., last=dict(board=board(),reason='observed_stage_match'))
    pipe = SimpleNamespace(_b3_capture=SimpleNamespace(observer=SimpleNamespace(prefire_selector=selector)))
    result = Result(Side(SimpleNamespace(trigger_sec=2.), None),Side(None,None))
    published = publication(pipe,result,2.)
    assert published.p1.prefire_snapshot['board'] is None
    assert published.p1.prefire_snapshot['reason'] == 'unmatched_fire_origin'
    assert result.p1.prefire_snapshot is None

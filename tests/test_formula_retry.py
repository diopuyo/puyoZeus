"""見張りによる棄却だけを近傍再読し、確定済み位置の得点を保つ。"""
from unittest.mock import Mock
import numpy as np
import pytest
from src.image_free_digit import ImageFreeScoreOcr, FORMULA_RETRY_SHIFTS
from src.score_ocr import FormulaReadResult
from src.ocr_realtime_align import RealtimeAutoAlign, RESET_SUPPORT


def formula(right: int | None) -> FormulaReadResult:
    return FormulaReadResult(valid=right is not None, left=40 if right else None,
                             right=right, product=40 * right if right else None,
                             mult_ncc=0.9, reject_reason=None if right else 'formula_combination_implausible')


@pytest.mark.parametrize('readings,expected', [([64] * 8, 64), ([None] * 8, None),
                                             ([64, 224] * 4, None), ([None] * 7 + [224], 224)])
def test_retry_requires_unique_value(readings: list, expected: int | None) -> None:
    ocr = object.__new__(ImageFreeScoreOcr)
    ocr._region_offsets = {'1P': (0, 0)}
    ocr._predict_digit_cells = Mock(return_value=(np.zeros(8), np.ones(8)))
    ocr._assemble_digits = Mock(return_value=(0, 1.0, (0,) * 8, (1.0,) * 8))
    ocr._match_mult_cell = Mock(return_value=0.9)
    ocr._parse_formula = Mock(side_effect=[formula(value) for value in readings])
    result = ocr._retry_guarded_formula(np.zeros((1080, 1920, 3), np.uint8), '1P', formula(None))
    assert result.right == expected
    assert ocr._parse_formula.call_count == len(FORMULA_RETRY_SHIFTS)


@pytest.mark.parametrize('confidence', [0.738, 0.759, 0.792, 0.816])
def test_bootstrap_position_preserves_existing_score(confidence: float) -> None:
    align = RealtimeAutoAlign()
    align.bootstrap = Mock()
    align.bootstrap.status.return_value = {'1P': {'offset': (-1, -1)}}
    align.bootstrapped.add('1P')
    align.sides['1P'].transform = (-1, -1, 1.0)
    detail = (714, confidence, (0,) * 8, (confidence,) * 8)
    assert align.pending_detail('1P', detail) == detail
    align.sides['1P'].transform = (1, 1, 1.0)
    assert align.pending_detail('1P', detail)[0] is None


def test_formula_session_retains_trigger_until_new_session() -> None:
    from types import SimpleNamespace
    from src.chain_start_board import ChainStartBoard
    history = ChainStartBoard()
    first = SimpleNamespace(t_sec=3.233)
    second = SimpleNamespace(t_sec=4.0)
    assert history.trigger_for_steps(2.933, (first,)) == 2.933
    assert history.trigger_for_steps(3.866, (first, second)) == 2.933
    assert history.trigger_for_steps(2.933, (SimpleNamespace(t_sec=6.0),)) == 6.0
    assert history.trigger_for_steps(8.0, (SimpleNamespace(t_sec=8.1),)) == 8.0
    history.reset()
    assert history.trigger_for_steps(9.0, (first,)) == 9.0


@pytest.mark.parametrize('order', [('1P','2P'), ('2P','1P')])
def test_zero_reset_is_confirmed_for_both_sides(order: tuple[str, str]) -> None:
    from src.ocr_auto_align import RESET_SUPPORT
    align = RealtimeAutoAlign()
    ocr = Mock()
    ocr._region_offsets = {'1P': (0,0), '2P': (0,0)}
    zero = (0,0.9,(0,)*8,(0.9,)*8)
    ocr._aligned_detail_without_guard.return_value = zero
    ocr._read_one_side_detail.return_value = zero
    for state in align.sides.values():
        state.transform = (-1,-1,1.0)
        state.previous_score = 100
    for number in range(RESET_SUPPORT):
        frame = np.zeros((1,1,3),np.uint8)
        for side in order:
            align.synchronize_zero(ocr,frame,side,zero,zero)
            value = align.guard(side,zero,zero,frame)[0]
            assert value == (0 if number == RESET_SUPPORT-1 else None)


@pytest.mark.parametrize('other_previous', [None,200])
def test_one_sided_zero_does_not_reset_positive_score(other_previous: int | None) -> None:
    align = RealtimeAutoAlign()
    ocr = Mock()
    ocr._region_offsets = {'1P':(0,0),'2P':(0,0)}
    ocr._aligned_detail_without_guard.return_value = (200,0.9,(),())
    ocr._read_one_side_detail.return_value = (200,0.9,(),())
    state = align.sides['1P']
    state.transform, state.previous_score = (-1,-1,1.0),100
    align.sides['2P'].previous_score = other_previous
    zero = (0,0.9,(),())
    for _ in range(5):
        frame = np.zeros((1,1,3),np.uint8)
        align.synchronize_zero(ocr,frame,'1P',zero,zero)
        assert align.guard('1P',zero,zero,frame)[0] is None


@pytest.mark.parametrize('other_previous', [None,200])
def test_unreadable_opponent_reset_requires_no_previous_score(other_previous: int | None) -> None:
    align = RealtimeAutoAlign()
    ocr = Mock()
    ocr._region_offsets = {'1P':(0,0),'2P':(0,0)}
    ocr._aligned_detail_without_guard.return_value = (None,0.4,(),())
    ocr._read_one_side_detail.return_value = (None,0.4,(),())
    state = align.sides['1P']
    state.transform, state.previous_score = (-1,-1,1.0),100
    align.sides['2P'].previous_score = other_previous
    zero = (0,0.9,(),())
    for number in range(RESET_SUPPORT):
        frame = np.zeros((1,1,3),np.uint8)
        align.synchronize_zero(ocr,frame,'1P',zero,zero)
        expected = 0 if other_previous is None and number == RESET_SUPPORT-1 else None
        assert align.guard('1P',zero,zero,frame)[0] == expected


@pytest.mark.parametrize('confirmed,allowed', [(True,True),(False,True),(True,False)])
def test_confirmed_formula_starts_without_prior_score(confirmed: bool, allowed: bool) -> None:
    from types import SimpleNamespace
    from src.board import Board
    from src.chain_detector import ChainEvent
    from src.chain_start_board import ChainStartBoard
    from src.recognition_pipeline import RecognitionPipeline
    pipe = object.__new__(RecognitionPipeline)
    pipe._formula_last_read_1p = formula(1)
    pipe._formula_new_step_1p = object() if confirmed else None
    pipe._formula_accum_1p = SimpleNamespace(steps=(SimpleNamespace(t_sec=3.2),),step_count=1,total_power=40)
    history = ChainStartBoard()
    history.find = Mock(return_value=None)
    pipe._continuity_boards = {'1P':history}
    pipe._chain_sim = Mock()
    pipe._active_chain_1p = None
    event = ChainEvent(3.2,5.2,Board(),1,4,40,40,0,0,0,False)
    pipe._apply_chain_formula_early_fire = Mock(side_effect=lambda *args:setattr(pipe,'_active_chain_1p',event))
    result = pipe._continuity_formula_event('1P',3.2,None,allow_start=allowed)
    assert (result is not None) == (confirmed and allowed)
    assert pipe._apply_chain_formula_early_fire.call_count == int(confirmed and allowed)

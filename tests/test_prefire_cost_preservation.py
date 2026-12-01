from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.board_visible_guard import display_mask
from src.formula_missing_retry import cached_retry, retry, evaluate_inputs, RETRY_CACHE_SIZE
from src.ocr_auto_align import SCORE_1P_REGION
from src.score_ocr import FormulaReadResult, FORMULA_MULT_CELL_INDEX, _crop_digit_cell, parse_formula_cells

REJECTED = FormulaReadResult(False,None,None,None,.65,'mult')
ACCEPTED = FormulaReadResult(True,40,1,40,.9)


@pytest.mark.parametrize('colour,hue',[(1,6),(2,115),(3,65),(4,27),(5,145)])
@pytest.mark.parametrize('shape',[(720,384),(721,385)])
def test_cell_hsv_preserves_full_image_ghost_and_real_puyo(colour: int, hue: int, shape: tuple) -> None:
    hsv = np.zeros((*shape,3),dtype=np.uint8)
    grid = np.zeros((13,6),dtype=int)
    for row,radius in ((4,12),(5,26)):
        grid[row,2] = colour
        center = (round(2.5*shape[1]/6),round((row-.5)*shape[0]/12))
        cv2.circle(hsv,center,radius,(hue,220,220),-1)
    frame = cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
    whole = display_mask(cv2.cvtColor(frame,cv2.COLOR_BGR2HSV),[grid])
    cells = display_mask(frame,[grid],bgr=True)
    np.testing.assert_array_equal(cells,whole)
    assert whole[4,2] and not whole[5,2]


def reader(result: FormulaReadResult) -> object:
    calls = []

    def calculate(frame: np.ndarray, side: str, rejected: FormulaReadResult) -> FormulaReadResult:
        calls.append(side)
        return result if result.valid else rejected
    return SimpleNamespace(_region_offsets={'1P':(0,0),'2P':(0,0)},
                           _retry_guarded_formula=calculate,calls=calls)


def test_same_pixels_are_reused_but_two_distinct_images_are_still_required() -> None:
    ocr = reader(ACCEPTED)
    image = np.zeros((1080,1920,3),dtype=np.uint8)
    args = ('1P',REJECTED,(None,)*8,(0.,)*8)
    assert retry(ocr,image,*args) is REJECTED
    assert retry(ocr,image,*args) is REJECTED
    assert retry(ocr,image.copy(),*args) is ACCEPTED
    assert ocr.calls == ['1P']


def test_cached_failure_returns_the_current_rejection() -> None:
    ocr = reader(REJECTED)
    image = np.zeros((1080,1920,3),dtype=np.uint8)
    other = FormulaReadResult(False,None,None,None,.62,'no_right')
    assert cached_retry(ocr,image,'1P',REJECTED) is REJECTED
    assert cached_retry(ocr,image.copy(),'1P',other) is other
    assert len(ocr.calls) == 1


def test_changed_roi_and_region_offset_invalidate_the_reuse() -> None:
    ocr = reader(ACCEPTED)
    image = np.zeros((1080,1920,3),dtype=np.uint8)
    cached_retry(ocr,image,'1P',REJECTED)
    image[0,0] = 255
    cached_retry(ocr,image,'1P',REJECTED)
    assert len(ocr.calls) == 1
    y1,y2,x1,x2 = SCORE_1P_REGION
    image[(y1+y2)//2,(x1+x2)//2] = 255
    cached_retry(ocr,image,'1P',REJECTED)
    ocr._region_offsets['1P'] = (1,0)
    cached_retry(ocr,image,'1P',REJECTED)
    assert len(ocr.calls) == 3


def test_cache_is_bounded_and_sides_are_separate() -> None:
    ocr = reader(ACCEPTED)
    image = np.zeros((1080,1920,3),dtype=np.uint8)
    y1,y2,x1,x2 = SCORE_1P_REGION
    for value in range(RETRY_CACHE_SIZE+2):
        image[(y1+y2)//2,(x1+x2)//2] = value
        cached_retry(ocr,image,'1P',REJECTED)
    assert len(ocr._missing_formula_retries) == RETRY_CACHE_SIZE
    cached_retry(ocr,image,'2P',REJECTED)
    assert ocr.calls[-1] == '2P'
    assert len(ocr._missing_formula_retries) == RETRY_CACHE_SIZE


@pytest.mark.parametrize('conflict',[False,True])
@pytest.mark.parametrize('raw_multiply',[.65,.9])
def test_batch_keeps_all_candidates_and_rejects_conflicting_formulas(conflict: bool, raw_multiply: float) -> None:
    calls = []

    def predict(cells: list) -> tuple:
        assert all(c[0,0,0]!=200 for c in cells)
        calls.append(len(cells))
        return np.array([40+int(c[0,0,0])*10 for c in cells]),np.ones(len(cells))

    def parse(cells: list, detail: tuple, multiply: float) -> FormulaReadResult:
        assert cells[FORMULA_MULT_CELL_INDEX][0,0,0]==200
        left = int(detail[2][0])
        return FormulaReadResult(True,left,1,left,multiply)
    ocr = SimpleNamespace(_predict_digit_cells=predict,
        _student={'multiply':SimpleNamespace(predict=lambda features:np.full(len(features),raw_multiply))},
        _recover_multiply=lambda cell,score:max(score,.9),
        _assemble_digits=lambda labels,confidences:(None,0,labels,confidences),_parse_formula=parse)
    inputs = [np.zeros((70,500,3),dtype=np.uint8) for _ in range(8)]
    if conflict:
        inputs[-1][:] = 1
    for roi in inputs:
        _crop_digit_cell(roi,FORMULA_MULT_CELL_INDEX,'1P')[:] = 200
    result = evaluate_inputs(ocr,inputs,'1P',REJECTED)
    assert calls == [56]
    assert result is REJECTED if conflict else result.left==40


def test_cache_does_not_bypass_the_current_stage_history(monkeypatch) -> None:
    monkeypatch.setenv('PUYO_FORMULA_PLAUSIBILITY','1')
    ocr = reader(FormulaReadResult(True,80,3,240,.9))
    first = np.zeros((1080,1920,3),dtype=np.uint8)
    retry(ocr,first,'1P',REJECTED,(None,)*8,(0.,)*8)
    second = first.copy()
    history = SimpleNamespace(steps=[SimpleNamespace(left=40,right=1)],last_valid_t=5.9,
        _placed_after_step=False,_session_reset_sec=3.,_new_session_min_gap_sec=2.)
    ocr._formula_missing_context = {'1P':(second,history,6.5666667)}
    result = retry(ocr,second,'1P',REJECTED,(None,)*8,(0.,)*8)
    assert not result.valid and result.reject_reason=='formula_stage_implausible'
    assert ocr.calls == ['1P']


@pytest.mark.parametrize('unused_digit',[None,0,9])
def test_multiply_cell_digit_does_not_affect_formula_parsing(unused_digit: int | None) -> None:
    labels = [None,None,4,0,unused_digit,None,None,1]
    assert parse_formula_cells(tuple(labels),(1.,)*8,.9)==ACCEPTED


def test_rejected_multiply_does_not_need_digit_classification() -> None:
    def forbidden(*args: object) -> None:
        raise AssertionError('invalid multiply must not classify digits')
    ocr = SimpleNamespace(_predict_digit_cells=forbidden,
        _student={'multiply':SimpleNamespace(predict=lambda features:np.full(len(features),.2))},
        _recover_multiply=lambda cell,score:score)
    inputs = [np.zeros((70,500,3),dtype=np.uint8) for _ in range(8)]
    assert evaluate_inputs(ocr,inputs,'1P',REJECTED) is REJECTED

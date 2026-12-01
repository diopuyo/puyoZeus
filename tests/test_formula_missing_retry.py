from types import SimpleNamespace
from src.formula_missing_retry import retry
from src.score_ocr import FormulaReadResult


def test_requires_two_distinct_images_without_lowering_acceptance() -> None:
    rejected = FormulaReadResult(False,None,None,None,.65,'mult')
    accepted = FormulaReadResult(True,40,1,40,.9)
    ocr = SimpleNamespace(_retry_guarded_formula=lambda *args:accepted)
    image = object()
    assert retry(ocr,image,'1P',rejected,(None,)*8,(0.,)*8) is rejected
    assert retry(ocr,image,'1P',rejected,(None,)*8,(0.,)*8) is rejected
    assert retry(ocr,object(),'1P',rejected,(None,)*8,(0.,)*8) is accepted


def test_normal_score_and_weak_multiply_do_not_retry() -> None:
    def forbidden(*args: object) -> None:
        raise AssertionError('retry must not run')
    ocr = SimpleNamespace(_retry_guarded_formula=forbidden)
    rejected = FormulaReadResult(False,None,None,None,.65,'mult')
    assert retry(ocr,object(),'1P',rejected,(0,)*8,(1.,)*8) is rejected
    weak = FormulaReadResult(False,None,None,None,.3,'mult')
    assert retry(ocr,object(),'1P',weak,(None,)*8,(0.,)*8) is weak


def test_valid_read_clears_previous_support() -> None:
    accepted = FormulaReadResult(True,40,1,40,.9)
    ocr = SimpleNamespace(_missing_formula_support={'1P':(object(),(40,1),2)})
    assert retry(ocr,object(),'1P',accepted,(None,)*8,(0.,)*8) is accepted
    assert '1P' not in ocr._missing_formula_support


def test_recovered_missing_tens_digit_is_rejected_by_current_stage(monkeypatch) -> None:
    monkeypatch.setenv('PUYO_FORMULA_PLAUSIBILITY','1')
    image=object()
    rejected=FormulaReadResult(False,None,None,None,.65,'mult')
    wrong=FormulaReadResult(True,80,3,240,.71)
    history=SimpleNamespace(steps=[SimpleNamespace(left=40,right=1)],last_valid_t=5.9,
        _placed_after_step=False,_session_reset_sec=3.,_new_session_min_gap_sec=2.)
    ocr=SimpleNamespace(_retry_guarded_formula=lambda *args:wrong,
        _formula_missing_context={'1P':(image,history,6.5666667)})
    result=retry(ocr,image,'1P',rejected,(None,)*8,(0.,)*8)
    assert not result.valid
    assert result.reject_reason=='formula_stage_implausible'


def test_stale_image_history_is_not_applied(monkeypatch) -> None:
    monkeypatch.setenv('PUYO_FORMULA_PLAUSIBILITY','1')
    image=object()
    rejected=FormulaReadResult(False,None,None,None,.65,'mult')
    accepted=FormulaReadResult(True,40,1,40,.9)
    ocr=SimpleNamespace(_retry_guarded_formula=lambda *args:accepted,
        _formula_missing_context={'1P':(object(),object(),1.)},
        _missing_formula_support={'1P':(object(),(40,1),1)})
    assert retry(ocr,image,'1P',rejected,(None,)*8,(0.,)*8) is accepted


def test_normal_read_after_recovered_first_stage_uses_same_history(monkeypatch) -> None:
    monkeypatch.setenv('PUYO_FORMULA_PLAUSIBILITY','1')
    image=object()
    wrong=FormulaReadResult(True,80,3,240,.71)
    history=SimpleNamespace(steps=[SimpleNamespace(left=40,right=1)],last_valid_t=5.9,
        _placed_after_step=False,_session_reset_sec=3.,_new_session_min_gap_sec=2.)
    ocr=SimpleNamespace(_formula_missing_context={'1P':(image,history,6.5666667)})
    result=retry(ocr,image,'1P',wrong,(None,)*8,(0.,)*8)
    assert not result.valid
    assert result.reject_reason=='formula_stage_implausible'

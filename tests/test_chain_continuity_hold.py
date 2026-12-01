"""式欠測・落下待ちの間も、実物の境界まで連鎖を保持する。"""
from types import SimpleNamespace

import pytest

from src.recognition_pipeline import RecognitionPipeline
from src.score_ocr import FormulaReadResult, FormulaStepAccumulator


@pytest.mark.parametrize('side', ['1P', '2P'])
@pytest.mark.parametrize('time_sec', [0.0, 0.5, 2.0, 60.0])
def test_gap_and_prediction_timeout_keep_chain(side: str, time_sec: float) -> None:
    pipe = RecognitionPipeline.__new__(RecognitionPipeline)
    pipe._chain_continuity = True
    pipe._active_chain_1p = object() if side == '1P' else None
    pipe._active_chain_2p = object() if side == '2P' else None
    pipe._formula_accum_1p = pipe._formula_accum_2p = None
    assert pipe._hold_chain_for_formula(side, time_sec)
    pipe._stash_and_clear_active_chain(side)
    assert not pipe._hold_chain_for_formula(side, time_sec)


@pytest.mark.parametrize('enabled', [False, True])
def test_idle_side_does_not_inherit_other_chain(enabled: bool) -> None:
    pipe = RecognitionPipeline.__new__(RecognitionPipeline)
    pipe._chain_continuity = enabled
    pipe._enable_chain_hold_until_formula_quiet = False
    pipe._active_chain_1p = None
    pipe._active_chain_2p = object()
    assert not pipe._hold_chain_for_formula('1P', 10.0)


def test_disabled_preserves_formula_quiet_behavior() -> None:
    pipe = RecognitionPipeline.__new__(RecognitionPipeline)
    pipe._chain_continuity = False
    pipe._enable_chain_hold_until_formula_quiet = True
    pipe._active_chain_1p = object()
    pipe._formula_accum_1p = SimpleNamespace(last_valid_t=1.0)
    assert pipe._hold_chain_for_formula('1P', 1.0)
    assert not pipe._hold_chain_for_formula('1P', 60.0)


@pytest.mark.parametrize('side', ['1P', '2P'])
def test_real_end_starts_next_fire_from_step_one(side: str) -> None:
    pipe = RecognitionPipeline.__new__(RecognitionPipeline)
    pipe._chain_continuity = True
    accum = FormulaStepAccumulator()
    setattr(pipe, '_active_chain_' + side.lower(), object())
    setattr(pipe, '_formula_accum_' + side.lower(), accum)
    accum.update(1.0, FormulaReadResult(True, 40, 1, 40, 1.0))
    accum.update(1.03, FormulaReadResult(True, 40, 1, 40, 1.0))
    accum.update(1.5, FormulaReadResult(True, 40, 8, 320, 1.0))
    accum.update(1.53, FormulaReadResult(True, 40, 8, 320, 1.0))
    assert accum.step_count == 2
    pipe._stash_and_clear_active_chain(side)
    accum.update(1.6, FormulaReadResult(True, 40, 1, 40, 1.0))
    accum.update(1.63, FormulaReadResult(True, 40, 1, 40, 1.0))
    assert (accum.step_count, accum.total_power) == (1, 40)

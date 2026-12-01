"""塊・色・段の制約と、低信頼度の上位桁が消える再現。"""
from types import SimpleNamespace

import numpy as np
import pytest

from src.formula_plausibility import chain_bonus, guard, guard_with_history, possible_stages
from src.score_ocr import FormulaReadResult, parse_formula_cells


@pytest.mark.parametrize('left,right,stage', [
    (40, 1, 1), (40, 8, 2), (40, 16, 3), (40, 32, 4),
    (40, 64, 5), (40, 96, 6), (40, 224, 10),
    (50, 2, 1), (60, 3, 1), (70, 4, 1), (80, 5, 1),
    (90, 6, 1), (100, 7, 1), (110, 10, 1), (120, 10, 1),
    (80, 3, 1), (80, 11, 2), (120, 6, 1), (160, 12, 1),
    (200, 24, 1), (40, 999, 35),
])
def test_possible_combinations(left: int, right: int, stage: int) -> None:
    assert stage in possible_stages(left, right)


@pytest.mark.parametrize('left,right', [(40, 4), (40, 5), (40, 2),
                                      (50, 1), (80, 2), (30, 1), (45, 8), (40, 1000)])
def test_impossible_combinations(left: int, right: int) -> None:
    assert not possible_stages(left, right)


def test_stage_mismatch_and_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    read = FormulaReadResult(True, 40, 64, 2560, 0.9, None)
    monkeypatch.delenv('PUYO_FORMULA_PLAUSIBILITY', raising=False)
    assert guard(read, stage=4) is read
    monkeypatch.setenv('PUYO_FORMULA_PLAUSIBILITY', '1')
    assert guard(read, stage=5) is read
    assert guard(read, stage=4).reject_reason == 'formula_stage_implausible'
    assert chain_bonus(100) == 999


@pytest.mark.parametrize('labels,confs', [
    ((None, None, 4, 0, None, None, 6, 4), (.1, .1, .9, .9, .1, .1, .61, .75)),
    ((None, None, 4, 0, None, None, None, 4), (.1, .1, .9, .9, .1, .68, .70, .76)),
    ((None, None, 4, 0, None, None, 1, 5), (.1, .1, .9, .9, .1, .1, .53, .75)),
])
def test_dropped_leading_digit_is_missing(monkeypatch: pytest.MonkeyPatch,
                                         labels: tuple, confs: tuple) -> None:
    monkeypatch.setenv('PUYO_FORMULA_PLAUSIBILITY', '0')
    assert parse_formula_cells(labels, confs, .71).valid
    monkeypatch.setenv('PUYO_FORMULA_PLAUSIBILITY', '1')
    read = parse_formula_cells(labels, confs, .71)
    assert not read.valid and read.product is None
    assert read.reject_reason == 'formula_combination_implausible'


def test_initial_alignment_precedes_monitoring(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ocr_realtime_align import RealtimeAutoAlign
    from tests.test_ocr_auto_align import synthetic
    ocr, frame = synthetic(monkeypatch, (0, 0))
    align = RealtimeAutoAlign()
    status = {'ready': False}
    align.bootstrap = SimpleNamespace(status=lambda: {'1P': status})
    align.roi(ocr, frame.copy(), '1P')
    assert align.sides['1P'].searches == 0
    assert align.sides['1P'].support == 0
    status['ready'] = True
    ocr._region_offsets['1P'] = (-1, -1)
    actual = align.roi(ocr, frame.copy(), '1P')
    from src.ocr_auto_align import crop_aligned
    assert np.array_equal(actual, crop_aligned(frame, '1P', (0, 0, 1), (-1, -1)))


# 1 段目 (40×1) の次: 2 段目 (8) は可。3 段目 (16) は 1 段の読み落としとして可 (11/21)。4 段目 (32) は 2 段飛びで不可。
@pytest.mark.parametrize('right,valid', [(1, True), (8, True), (16, True), (32, False)])
def test_known_chain_stage(monkeypatch: pytest.MonkeyPatch, right: int, valid: bool) -> None:
    monkeypatch.setenv('PUYO_FORMULA_PLAUSIBILITY', '1')
    accum = SimpleNamespace(steps=[SimpleNamespace(left=40, right=1)], last_valid_t=1.0,
                            _placed_after_step=False, _session_reset_sec=2.0)
    read = FormulaReadResult(True, 40, right, 40 * right, .9, None)
    assert guard_with_history(read, accum, 1.2).valid == valid
    # 長い欠測・置いた後は段を引き継がない。
    assert guard_with_history(read, accum, 4.0) is read
    accum._placed_after_step = True
    assert guard_with_history(read, accum, 1.2) is read


def test_mid_chain_start_has_unknown_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('PUYO_FORMULA_PLAUSIBILITY', '1')
    accum = SimpleNamespace(steps=[SimpleNamespace(left=40, right=64)], last_valid_t=1.0,
                            _placed_after_step=False, _session_reset_sec=2.0)
    read = FormulaReadResult(True, 40, 96, 3840, .9, None)
    assert guard_with_history(read, accum, 1.2) is read


def test_rejected_read_keeps_previous_power(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.score_ocr import FormulaStepAccumulator
    monkeypatch.setenv('PUYO_FORMULA_PLAUSIBILITY', '1')
    accum = FormulaStepAccumulator(confirm_frames=1)
    accum.update(1.0, FormulaReadResult(True, 40, 8, 320, .9, None))
    previous = accum.total_power
    bad = guard(FormulaReadResult(True, 40, 4, 160, .9, None))
    assert accum.update(1.1, bad) is None
    assert accum.total_power == previous == 320
    assert accum.step_count == 1


def test_bootstrap_keeps_score_decrease_guard() -> None:
    from src.ocr_realtime_align import RealtimeAutoAlign
    align = RealtimeAutoAlign()
    align.bootstrap = SimpleNamespace(status=lambda: {
        '1P': {'ready': True, 'offset': (-1, -1)}, '2P': {'ready': False, 'offset': (0, 0)}})
    ocr = SimpleNamespace(_region_offsets={'1P': (-1, -1), '2P': (0, 0)})
    old_frame = object()
    align.detail_frames['1P'] = align.formula_frames['1P'] = old_frame
    align.adopt_bootstrap(ocr)
    state = align.sides['1P']
    assert ocr._region_offsets['1P'] == (0, 0)
    assert state.transform == (-1, -1, 1.0)
    assert '1P' not in align.detail_frames and '1P' not in align.formula_frames
    detail = lambda score: (score, .95, (0,) * 8, (.95,) * 8)
    assert align.guard('1P', detail(500), detail(500), object())[0] == 500
    assert align.guard('1P', detail(490), detail(490), object())[0] is None
    align.adopt_bootstrap(ocr)
    assert state.previous_score == 500


def test_one_missed_stage_does_not_reject_the_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    """5 段目 (40×64) を読み落としても、6 段目 (40×96) 以降を捨てない (11/21、捨てると 2 秒後に連鎖が割れる)。"""
    monkeypatch.setenv('PUYO_FORMULA_PLAUSIBILITY', '1')
    steps = [SimpleNamespace(left=40, right=r) for r in (1, 8, 16, 32)]
    accum = SimpleNamespace(steps=steps, last_valid_t=1.0, _placed_after_step=False, _session_reset_sec=2.0)
    sixth = FormulaReadResult(True, 40, 96, 3840, .9, None)
    assert guard_with_history(sixth, accum, 1.4).valid
    steps.append(SimpleNamespace(left=40, right=96))
    seventh = FormulaReadResult(True, 40, 128, 5120, .9, None)
    assert guard_with_history(seventh, accum, 2.8).valid
    # 読み違い (13 倍を 3 倍) は今までどおり捨てる。
    misread = FormulaReadResult(True, 80, 3, 240, .9, None)
    assert not guard_with_history(misread, accum, 2.8).valid

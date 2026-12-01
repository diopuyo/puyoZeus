"""連鎖をつなぐ旗の時、段のあいだの「上端のおじゃま」で閉じた記録を続きの段の式で戻す決まり (W72 の残り、2026-11-23) の試験。"""
from types import SimpleNamespace

import numpy as np

import src.recognition_pipeline as rp
from src.continuity_ojama_reopen import REOPEN_SEC, OjamaCloseReopen
from src.recognition_pipeline import RecognitionPipeline
from src.score_ocr import FormulaStep, FormulaStepAccumulator


def steps(n: int) -> tuple:
    return tuple(FormulaStep(t_sec=float(i), left=40, right=8 * i) for i in range(n))


def test_next_link_multiplier_reopens() -> None:
    """znpv_01 2P の形: 4 段数えた後に閉じ、0.30 秒後に 40×64 (64 = 5 段目の連鎖ボーナス)。"""
    memo = OjamaCloseReopen()
    memo.remember('2P', 66.70, 'ev', steps(4))
    closed = memo.take('2P', 67.00, 64, 1)
    assert closed is not None and closed.event == 'ev' and len(closed.steps) == 4


def test_small_multiplier_is_a_new_chain() -> None:
    memo = OjamaCloseReopen()
    memo.remember('2P', 66.70, 'ev', steps(4))
    assert memo.take('2P', 67.00, 39, 1) is None


def test_too_late_is_a_new_chain() -> None:
    memo = OjamaCloseReopen()
    memo.remember('1P', 10.0, 'ev', steps(1))
    assert memo.take('1P', 10.0 + REOPEN_SEC + 0.05, 64, 1) is None


def test_memo_is_used_once_and_sides_are_independent() -> None:
    memo = OjamaCloseReopen()
    memo.remember('1P', 10.0, 'ev', steps(2))
    assert memo.take('2P', 10.3, 64, 1) is None
    assert memo.take('1P', 10.3, 1, 1) is None      # 続きでない式で覚えは消える
    assert memo.take('1P', 10.4, 64, 1) is None


def test_needs_counted_steps_and_first_new_step() -> None:
    memo = OjamaCloseReopen()
    memo.remember('1P', 10.0, 'ev', ())
    assert memo.take('1P', 10.3, 64, 1) is None
    memo.remember('1P', 10.0, 'ev', steps(2))
    assert memo.take('1P', 10.3, 64, 2) is None
    memo.remember('1P', 10.0, 'ev', steps(2))
    memo.reset()
    assert memo.take('1P', 10.3, 64, 1) is None


def test_accumulator_restores_prior_steps() -> None:
    accum = FormulaStepAccumulator()
    accum.restore_prior_steps(steps(3))
    assert accum.step_count == 3 and accum.steps[0].right == 0


def fake_pipeline(memo: OjamaCloseReopen | None) -> SimpleNamespace:
    accum = FormulaStepAccumulator()
    accum.restore_prior_steps(steps(4))
    ns = SimpleNamespace(_ojama_reopen=memo, _chain_continuity=memo is not None, _chain_end_ojama_signal=True,
                         _active_chain_1p=None, _active_chain_2p=SimpleNamespace(trigger_sec=61.47, chain_count=4),
                         _formula_accum_2p=accum, _last_chain_event_for_settle_2p=None, _prev_frame=None)
    ns._stash_and_clear_active_chain = lambda side: RecognitionPipeline._stash_and_clear_active_chain(ns, side)
    ns._reopen_after_ojama = lambda side, now, reading: RecognitionPipeline._reopen_after_ojama(ns, side, now, reading)
    return ns


def test_pipeline_close_then_reopen(monkeypatch) -> None:
    monkeypatch.setattr(rp, 'incoming_ojama', lambda *a, **k: True)
    ns = fake_pipeline(OjamaCloseReopen())
    frame = np.zeros((1, 1, 3), dtype=np.uint8)
    assert RecognitionPipeline._visual_ojama_chain_end(ns, '2P', frame, True, 66.70)
    assert ns._active_chain_2p is None and ns._formula_accum_2p.step_count == 0
    ns._formula_accum_2p.restore_prior_steps((FormulaStep(t_sec=67.0, left=40, right=64),))  # 5 段目が確定
    event = RecognitionPipeline._reopen_after_ojama(ns, '2P', 67.00, SimpleNamespace(right=64))
    assert event is not None and event.trigger_sec == 61.47
    assert ns._active_chain_2p is event and ns._formula_accum_2p.step_count == 5


def test_pipeline_without_flag_never_reopens(monkeypatch) -> None:
    monkeypatch.setattr(rp, 'incoming_ojama', lambda *a, **k: True)
    ns = fake_pipeline(None)
    frame = np.zeros((1, 1, 3), dtype=np.uint8)
    assert RecognitionPipeline._visual_ojama_chain_end(ns, '2P', frame, True, 66.70)
    assert RecognitionPipeline._reopen_after_ojama(ns, '2P', 67.00, SimpleNamespace(right=64)) is None


def test_reopen_replaces_same_frame_early_fire_record() -> None:
    """機能D の早出し (式 2 コマ連続) が同じコマで先に新しい記録を作っていても、続きの段なら閉じた記録へ戻す (znpv_01 2P 67.00 秒)。"""
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Ev:
        trigger_sec: float
        chain_count: int
        before_board: object = None
        mechanism: str = 'formula'
        total_score: int = 0
        base_score: int = 0
        score_estimated: bool = True

    memo = OjamaCloseReopen()
    closed = Ev(61.47, 4, mechanism='formula_read')
    memo.remember('2P', 66.70, closed, steps(4))
    accum = FormulaStepAccumulator()
    accum.restore_prior_steps((FormulaStep(t_sec=67.0, left=40, right=64),))
    history = SimpleNamespace(checked=None, trigger_for_steps=lambda trig, st: trig, find=lambda *a: None, simulation=None)
    early = Ev(67.0, 1)
    ns = SimpleNamespace(_ojama_reopen=memo, _formula_accum_2p=accum, _active_chain_2p=early,
                         _formula_last_read_2p=SimpleNamespace(valid=True, right=64, product=2560),
                         _formula_new_step_2p=object(), _continuity_boards={'2P': history}, _chain_sim=None,
                         _start_chain_estimate=lambda *a: None)
    ns._reopen_after_ojama = lambda side, now, reading: RecognitionPipeline._reopen_after_ojama(ns, side, now, reading)
    out = RecognitionPipeline._continuity_formula_event(ns, '2P', 67.00, early, allow_start=True)
    assert out.trigger_sec == 61.47 and out.chain_count == 5
    assert ns._active_chain_2p.trigger_sec == 61.47

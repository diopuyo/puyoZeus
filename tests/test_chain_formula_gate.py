"""式が出ない連鎖の記録を公開しない旗 (W72 の残り、2026-11-24) の試験。"""
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import pytest

from src.chain_formula_gate import (
    CONFIRM_SEC, DROP, HOLD, PASS, PRE_TRIGGER_SEC, ChainFormulaGate, enabled,
)

FRAME = 1 / 30


@dataclass(frozen=True)
class Side:
    side: str = '1P'
    chain_event: Any = None


@dataclass(frozen=True)
class Result:
    time_sec: float
    p1: Side
    p2: Side


def event(trigger: float) -> SimpleNamespace:
    return SimpleNamespace(trigger_sec=trigger, chain_count=1)


def run(gate: ChainFormulaGate, trigger: float, formula_at: set[float], until: float, ready: bool = True) -> list[str]:
    """trigger から until まで 30Hz で進め、各コマの判定を返す。formula_at のコマで式が読める。"""
    out = []
    for i in range(round((until - trigger) / FRAME) + 1):
        t = round(trigger + i * FRAME, 6)
        gate.observe('1P', any(abs(t - f) < 1e-6 for f in formula_at), t)
        out.append(gate.verdict('1P', trigger, ready, t))
    return out


def test_passes_when_formula_is_read_with_the_record() -> None:
    gate = ChainFormulaGate()
    assert run(gate, 10.0, {10.0}, 10.0) == [PASS]


def test_holds_until_formula_then_passes_for_good() -> None:
    gate = ChainFormulaGate()
    late = round(10.0 + 10 * FRAME, 6)   # 0.33 秒後に式 (正解にある記録の遅い例は 0.67 秒)
    verdicts = run(gate, 10.0, {late}, 11.5)
    assert verdicts[:10] == [HOLD] * 10 and set(verdicts[10:]) == {PASS}


def test_drops_record_without_formula_and_keeps_it_dropped() -> None:
    gate = ChainFormulaGate()
    verdicts = run(gate, 10.0, set(), 10.0 + CONFIRM_SEC)
    assert set(verdicts[:-1]) == {HOLD} and verdicts[-1] == DROP
    # 落とした後に式が出ても (次の本物の連鎖の式など) 戻さない
    gate.observe('1P', True, 11.2)
    assert gate.verdict('1P', 10.0, True, 11.2) == DROP


def test_formula_of_previous_chain_does_not_confirm_a_duplicate() -> None:
    gate = ChainFormulaGate()
    gate.observe('1P', True, 9.6)   # 前の連鎖の最後の式 (trigger の 0.4 秒前)
    assert 9.6 < 10.0 - PRE_TRIGGER_SEC
    assert run(gate, 10.0, set(), 10.0 + CONFIRM_SEC)[-1] == DROP


def test_formula_just_before_trigger_confirms() -> None:
    gate = ChainFormulaGate()
    gate.observe('1P', True, 9.9)
    assert gate.verdict('1P', 10.0, True, 10.0) == PASS


def test_passes_everything_before_alignment_is_ready() -> None:
    gate = ChainFormulaGate()
    assert run(gate, 10.0, set(), 12.0, ready=False) == [PASS] * len(run(ChainFormulaGate(), 10.0, set(), 12.0, ready=False))


def test_backdated_trigger_uses_formula_inside_window_only() -> None:
    gate = ChainFormulaGate()
    gate.observe('1P', True, 10.5)
    assert gate.verdict('1P', 10.0, True, 12.5) == PASS   # 記録が trigger より 2.5 秒後に出ても、窓の中の式で通す
    other = ChainFormulaGate()
    other.observe('1P', True, 11.5)                         # 窓 (trigger + 1 秒) の外の式では通さない
    assert other.verdict('1P', 10.0, True, 12.5) == DROP


def test_sides_are_independent_and_reset_forgets() -> None:
    gate = ChainFormulaGate()
    gate.observe('2P', True, 10.0)
    assert gate.verdict('1P', 10.0, True, 10.0) == HOLD
    assert gate.verdict('2P', 10.0, True, 10.0) == PASS
    gate.reset()
    assert gate.verdict('2P', 10.0, True, 10.0) == HOLD


def test_apply_removes_event_only_when_not_passed() -> None:
    gate = ChainFormulaGate()
    held = Side(chain_event=event(10.0))
    assert gate.apply('1P', held, True, 10.0).chain_event is None
    gate.observe('1P', True, 10.1)
    assert gate.apply('1P', held, True, 10.1) is held
    empty = Side()
    assert gate.apply('1P', empty, True, 10.1) is empty


def test_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('PUYO_CHAIN_FORMULA_GATE', raising=False)
    monkeypatch.delenv('PUYO_CHAIN_CONTINUITY', raising=False)
    assert not enabled()
    monkeypatch.setenv('PUYO_CHAIN_CONTINUITY', '1')
    assert enabled()
    monkeypatch.delenv('PUYO_CHAIN_CONTINUITY')
    monkeypatch.setenv('PUYO_CHAIN_FORMULA_GATE', '1')
    assert enabled()


class Alignment:
    def __init__(self, ready: dict[str, bool]) -> None:
        self.ready = ready

    def side_ready(self, side: str) -> bool:
        return self.ready[side]


def publish(gate: Any, alignment: Any, reads: dict[str, bool], result: Result) -> Result:
    from src.recognition_pipeline import RecognitionPipeline
    owner = SimpleNamespace(_chain_formula_gate=gate, _score_roi_alignment=alignment,
                            _formula_last_read_1p=SimpleNamespace(valid=reads['1P']),
                            _formula_last_read_2p=SimpleNamespace(valid=reads['2P']))
    owner._row1_formula_visible = lambda side: RecognitionPipeline._row1_formula_visible(owner, side)
    return RecognitionPipeline._publish_formula_gate(owner, result)


def test_pipeline_publish_step_hides_only_unconfirmed_ready_side() -> None:
    result = Result(10.0, Side('1P', event(10.0)), Side('2P', event(10.0)))
    out = publish(ChainFormulaGate(), Alignment({'1P': True, '2P': False}), {'1P': False, '2P': False}, result)
    assert out.p1.chain_event is None          # 枠合わせ済みで式なし → 待つ
    assert out.p2 is result.p2                  # 枠合わせ前 → そのまま出す
    same = publish(ChainFormulaGate(), Alignment({'1P': True, '2P': True}), {'1P': True, '2P': True}, result)
    assert same is result                       # 両側とも式あり → 結果はそのまま


def test_pipeline_publish_step_is_identity_without_flag() -> None:
    result = Result(10.0, Side('1P', event(10.0)), Side('2P'))
    assert publish(None, Alignment({'1P': True, '2P': True}), {'1P': False, '2P': False}, result) is result


def test_pipeline_without_alignment_never_hides() -> None:
    result = Result(10.0, Side('1P', event(10.0)), Side('2P'))
    out = publish(ChainFormulaGate(), None, {'1P': False, '2P': False}, replace(result, time_sec=12.0))
    assert out.p1.chain_event is not None


@pytest.mark.parametrize("require_read", [False, True])
def test_digit_alignment_requires_first_valid_formula(monkeypatch: pytest.MonkeyPatch, require_read: bool) -> None:
    from src.chain_formula_gate import REQUIRE_FORMULA_ENV
    from src.score_roi_alignment import DIGIT_SAMPLES, FORMULA_SAMPLES, ScoreRoiAlignment
    monkeypatch.setenv(REQUIRE_FORMULA_ENV, str(int(require_read)))
    gate = ChainFormulaGate()
    alignment = ScoreRoiAlignment(SimpleNamespace())
    alignment.counts['2P'] = FORMULA_SAMPLES
    none = {'1P': False, '2P': False}
    initial = Result(1., Side('1P'), Side('2P'))
    publish(gate, alignment, {'1P': True, '2P': False}, initial)
    alignment.digit_counts['1P'] = DIGIT_SAMPLES
    result = Result(10., Side('1P', event(10.)), Side('2P', event(10.)))
    first = publish(gate, alignment, none, result)
    assert (first.p1.chain_event is not None) == require_read
    assert first.p2.chain_event is None
    publish(gate, alignment, {'1P': True, '2P': False}, replace(initial, time_sec=12.))
    later = Result(30., Side('1P', event(30.)), Side('2P'))
    assert publish(gate, alignment, none, later).p1.chain_event is None
    gate.reset()
    assert (publish(gate, alignment, none, later).p1.chain_event is not None) == require_read

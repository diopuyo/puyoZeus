"""連鎖の記録を、その側の掛け算式が読めてから出す (W72 の残り、2026-11-24)。

本物の連鎖は 1 段目が消えると得点の欄に掛け算式 (40 × 1 など) が出る。盤の変化から見つけた記録のうち、
式が出ない物は連鎖ではない。26 本 (連鎖をつなぐ旗の候補 40cd0c3b、頭 8 秒を除く) で得点の正解に無い記録 53 件は
試合の始まり (前の盤が消える)・試合の終わり (負けた側の盤が崩れる、ばたんきゅーの確定より 0.1〜1.4 秒早い)・
本物の連鎖の直後の重複で、得点の枠合わせが済んだ側の物はどれも trigger から 1 秒以内に式が出ない。
正解にある記録 217 件は、その側の式が trigger から 0.7 秒以内に読めている (196 件は記録の出始めと同じコマ)。

決まり: その側の得点の枠合わせが済んでいる (式の欄の位置が正しい) 時だけ、trigger の PRE_TRIGGER_SEC 前から
CONFIRM_SEC 後までにその側の有効な式が無い記録は出さない。式を待つ間は出さずに待つ (最大 CONFIRM_SEC、
発火前の盤の取り出しは 2.4 秒の履歴があるので崩れない)。枠合わせが済む前 (起動直後・切り抜きの頭) は式を読めない
ことがあるので、そのまま出す。認識の中の履歴・状態は変えず、公開する結果の chain_event だけを外す。

試算 (保存物、claude_jobs/recog_light_20261121/formula_gate_sim.py): 正解に無い記録 53 → 2、拾えた 218・連鎖数の一致 214 は同じ。
CONFIRM_SEC 0.7〜2.0 で結果は同じ。旗: PUYO_CHAIN_FORMULA_GATE=1 か PUYO_CHAIN_CONTINUITY=1 (どちらも既定 OFF)。
"""
from __future__ import annotations

import os
from collections import deque
from dataclasses import replace
from typing import Any

FLAG_ENV = "PUYO_CHAIN_FORMULA_GATE"
REQUIRE_FORMULA_ENV = "PUYO_CHAIN_FORMULA_GATE_REQUIRE_READ"
CONTINUITY_ENV = "PUYO_CHAIN_CONTINUITY"
SIDES = ("1P", "2P")
# 式を待つ最長の秒数 (実測: 正解にある記録の式は trigger から最大 0.67 秒。0.7〜2.0 秒で数えは同じ)。
CONFIRM_SEC = 1.0
# 式が trigger より少し前のコマで読めることがある分。前の連鎖の最後の式を拾わないよう短くする
# (本物の連鎖の直後の重複は前の記録から 0.1〜0.4 秒で出る)。
PRE_TRIGGER_SEC = 0.2
# 式の時刻を覚えておく秒数 (trigger は記録の出始めより最大 2.5 秒前に置かれることがある)。
FORMULA_MEMORY_SEC = 5.0
# 通した・落とした trigger を覚えておく数。1 試合で数十件で足りる。
VERDICT_MEMORY = 64
TIME_EPS = 1e-6

PASS, HOLD, DROP = "pass", "hold", "drop"


def enabled() -> bool:
    """旗が ON か。連鎖をつなぐ旗の候補の一部として、それが ON でも働く。"""
    return os.environ.get(FLAG_ENV, "0") == "1" or os.environ.get(CONTINUITY_ENV, "0") == "1"


def _contains(times: deque[float], value: float) -> bool:
    return any(abs(value - t) < TIME_EPS for t in times)


class ChainFormulaGate:
    """側ごとに、有効な式が読めた時刻と、通した・落とした記録の trigger を持つ。"""

    def __init__(self) -> None:
        self.require_formula = os.environ.get(REQUIRE_FORMULA_ENV, "0") == "1"
        self.reset()

    def reset(self) -> None:
        """試合の切り替わりで全部忘れる。"""
        self._read_after_alignment: set[str] = set()
        self._formulas: dict[str, deque[float]] = {side: deque() for side in SIDES}
        self._passed: dict[str, deque[float]] = {side: deque(maxlen=VERDICT_MEMORY) for side in SIDES}
        self._dropped: dict[str, deque[float]] = {side: deque(maxlen=VERDICT_MEMORY) for side in SIDES}

    def observe(self, side: str, formula_valid: bool, time_sec: float) -> None:
        """今のコマでその側の有効な式が読めたかを受け取る。古い時刻は捨てる。"""
        times = self._formulas[side]
        if formula_valid:
            times.append(time_sec)
        while times and times[0] < time_sec - FORMULA_MEMORY_SEC:
            times.popleft()

    def ready_for_side(self, side: str, alignment: Any, valid: bool) -> bool:
        """数字で枠が決まった側は、新しい旗ではその枠で初めて式が読めるまで通す。"""
        if alignment is None or not alignment.side_ready(side):
            return False
        if not self.require_formula:
            return True
        if valid:
            self._read_after_alignment.add(side)
        return side in self._read_after_alignment or alignment.side_formula_ready(side)

    def verdict(self, side: str, trigger_sec: float, ready: bool, time_sec: float) -> str:
        """この記録を今出すか (PASS)・待つか (HOLD)・出さないか (DROP)。一度決めた記録は変えない。"""
        if _contains(self._dropped[side], trigger_sec):
            return DROP
        if _contains(self._passed[side], trigger_sec):
            return PASS
        low, high = trigger_sec - PRE_TRIGGER_SEC, trigger_sec + CONFIRM_SEC
        if not ready or any(low <= t <= high for t in self._formulas[side]):
            self._passed[side].append(trigger_sec)
            return PASS
        if time_sec >= high:
            self._dropped[side].append(trigger_sec)
            return DROP
        return HOLD

    def apply(self, side: str, side_result: Any, ready: bool, time_sec: float) -> Any:
        """出さない・待つ記録なら chain_event を外した写しを返す。それ以外はそのまま返す。"""
        event = getattr(side_result, "chain_event", None)
        if event is None or self.verdict(side, float(event.trigger_sec), ready, time_sec) == PASS:
            return side_result
        return replace(side_result, chain_event=None)

"""負けが確定した側 (ばたんきゅーが見えている側) では、新しい連鎖の記録を作らない (W72 の残り、2026-11-23)。

ばたんきゅーが出た側の盤は崩れて背景が透けるので、ぷよの数の減りを連鎖と読み、
1 秒に何件も「1〜2 連鎖」の記録 (mechanism=baseline) が出る。負けた側はもう連鎖を撃てないので、
見え始めより後に始まった記録はすべて誤り。full 26 本の旗なしで 7 件、連鎖をつなぐ旗で 25 件
(video_c121_03 2P の 0.6〜7.7 秒など)。得点の跳ね上がりの正解と重なる記録は 0 件だった
(claude_jobs/recog_light_20261121/dead_rule_sim.py)。

見え始めより前に始まった記録 (負ける直前の本物の連鎖など) には触らない。
旗: PUYO_DEAD_SIDE_CHAIN_STOP=1 か PUYO_CHAIN_CONTINUITY=1 (どちらも既定 OFF)。
"""
from __future__ import annotations

import os
from collections import deque
from dataclasses import replace
from typing import Any

FLAG_ENV = "PUYO_DEAD_SIDE_CHAIN_STOP"
CONTINUITY_ENV = "PUYO_CHAIN_CONTINUITY"
SIDES = ("1P", "2P")
# 止めた記録を覚えておく数 (ばたんきゅーが消えた後に同じ記録が戻らないように)。1 試合で数十件で足りる。
BLOCKED_MEMORY = 64
TIME_EPS = 1e-6


def enabled() -> bool:
    """旗が ON か。連鎖をつなぐ旗の候補の一部として、それが ON でも働く。"""
    return os.environ.get(FLAG_ENV, "0") == "1" or os.environ.get(CONTINUITY_ENV, "0") == "1"


class DeadSideChainStop:
    """側ごとに「負けの見え始め」の時刻と、止めた記録の trigger_sec を持つ。"""

    def __init__(self) -> None:
        self._since: dict[str, float | None] = {side: None for side in SIDES}
        self._blocked: dict[str, deque[float]] = {side: deque(maxlen=BLOCKED_MEMORY) for side in SIDES}

    def observe(self, dead: tuple[str, ...], stamp: float) -> None:
        """今のコマの負けの確定を受け取る。見えなくなったら見え始めを忘れる。"""
        for side in SIDES:
            if side in dead:
                if self._since[side] is None:
                    self._since[side] = stamp
            else:
                self._since[side] = None

    def blocked(self, side: str, trigger_sec: float) -> bool:
        """この記録を出さないか。一度止めた記録は、負けが見えなくなっても止め続ける。"""
        if any(abs(trigger_sec - t) < TIME_EPS for t in self._blocked[side]):
            return True
        since = self._since[side]
        if since is None or trigger_sec < since - TIME_EPS:
            return False
        self._blocked[side].append(trigger_sec)
        return True

    def apply(self, side: str, side_result: Any) -> Any:
        """止める記録なら chain_event を外した写しを返す。それ以外はそのまま返す。"""
        event = getattr(side_result, "chain_event", None)
        if event is None or not self.blocked(side, float(event.trigger_sec)):
            return side_result
        return replace(side_result, chain_event=None)

"""連鎖をつなぐ旗 (PUYO_CHAIN_CONTINUITY) の時、段と段のあいだの「上端のおじゃま」で閉じた記録を、続きの段の式で戻す (W72 の残り、2026-11-23)。

連鎖をつなぐ旗は「おじゃまが上から降り始めた」(上端に新しいおじゃまの目) で記録を閉じる。ところが、盤の上に積もった
おじゃまが隠し段から、下が消えた後の落下で見える所まで下りてくる時も同じに見える。おじゃまが降るのは相手の連鎖が
終わり、かつ受け側の組が着地した時だけで (user 伝授)、自分の連鎖の段のあいだには降りない。
video_oiu_znpv2drJb48_01 2P 66.70 秒: 5 連鎖の 4 段目と 5 段目のあいだで閉じ、5 段目 (40×64、64 は 5 段目の連鎖ボーナス)
が新しい 1 連鎖の記録になった (26 本でおじゃまで閉じた 33 回のうち、2 秒以内に続きの段の式が出たのはこの 1 回)。

閉じた記録と数えた段を REOPEN_SEC だけ覚え、その間に同じ側で新しい段の式が出て、倍率が「次の段の連鎖ボーナス」以上なら
閉じた記録の続きに戻す。本物の連鎖の終わりの後は、組を置いて新しく撃つまで 1 秒より長くかかる。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.scoring import chain_power

SIDES = ("1P", "2P")
# おじゃまで閉じてから続きの段の式が確定するまでの最大の秒数。実測 0.30 秒 (段のあいだの幕間 0.43〜0.63 秒の途中で閉じる)。
# 本物の連鎖の終わりの後に新しい連鎖の式が出るのは、おじゃまの落下と組の操作の後で 1 秒より遅い。
REOPEN_SEC = 1.0


@dataclass(frozen=True)
class ClosedChain:
    """おじゃまで閉じた記録と、その時までに数えた段。"""

    time_sec: float
    event: Any
    steps: tuple


class OjamaCloseReopen:
    """側ごとに、おじゃまで閉じた直後の記録を 1 件だけ覚える。"""

    def __init__(self) -> None:
        self._closed: dict[str, ClosedChain | None] = {side: None for side in SIDES}

    def reset(self) -> None:
        self._closed = {side: None for side in SIDES}

    def remember(self, side: str, time_sec: float, event: Any, steps: tuple) -> None:
        self._closed[side] = ClosedChain(float(time_sec), event, tuple(steps))

    def take(self, side: str, time_sec: float, multiplier: int, new_steps: int) -> ClosedChain | None:
        """新しい段の式が確定した時に呼ぶ。続きの段なら覚えていた記録を返す (覚えは 1 回で消す)。"""
        closed, self._closed[side] = self._closed[side], None
        if closed is None or new_steps != 1 or not closed.steps:
            return None
        if time_sec - closed.time_sec > REOPEN_SEC:
            return None
        if multiplier < chain_power(len(closed.steps) + 1):
            return None
        return closed

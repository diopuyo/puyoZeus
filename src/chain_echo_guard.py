"""連鎖をつなぐ旗 (PUYO_CHAIN_CONTINUITY) の時、終わった連鎖を古い盤から計算し直した「こだま」の記録を作らない (W72 の残り、2026-11-23)。

盤の変化から連鎖を見つける仕組み (VideoChainTracker) は、ぷよの数が減ったら減る前の盤で連鎖を計算する。連鎖中は確定盤が
固まるので減りに気づかず、記録が閉じた後に確定盤が連鎖後の盤へ追いついた時に初めて減りを見て、固まっていた連鎖前の盤から
同じ連鎖をもう一度計算していた。26 本 (全部入れた物) で正解に無い記録 202 件のうち、前の記録が閉じて 1.5 秒以内の物が 103 件、
そのうち 81 件は「連鎖前の盤を最後まで連鎖させた盤」とその時の確定盤の違いが 2 マス以下 (前の連鎖そのもの)。

決まり: 同じ側で記録が ECHO_SEC 以内にあった時、減る前の盤を最後まで連鎖させた盤が、今の盤と ECHO_CELL_TOL マス以内で
同じなら、その減りは終わった連鎖の分なので新しい連鎖にしない。連鎖の後に降ったおじゃま (連鎖後は空・今はおじゃま) は違いに数えない。
前の連鎖のすぐ後に撃った本物の連鎖は、さらにぷよが消えているので合わない (そして式の読みで自分の記録を作る)。
"""
from __future__ import annotations

from typing import Any

from src.board import BOARD_COLS, BOARD_ROWS

SIDES = ("1P", "2P")
OJAMA = 9
EMPTY = 0
# 記録が閉じてから、確定盤が連鎖後の盤へ追いつくまでの最大の秒数 (実測: 違い 2 マス以下の記録 98 件のうち 92 件が閉じて 1.3 秒以内)。
ECHO_SEC = 2.0
# 盤の読みの揺れとして許すマス数 (実測: 閉じて 1.5 秒以内の正解に無い記録 103 件の違いは 0 マス 69・1 マス 7・2 マス 5・3 マス以上 22)。
ECHO_CELL_TOL = 2


def cells_unexplained(final: Any, board: Any) -> int:
    """連鎖後の盤と今の盤で違うマスの数。連鎖の後に降ったおじゃまは数えない。"""
    count = 0
    for row in range(BOARD_ROWS):
        for col in range(BOARD_COLS):
            after, now = int(final.get(row, col)), int(board.get(row, col))
            if after != now and not (after == EMPTY and now == OJAMA):
                count += 1
    return count


class ChainEchoGuard:
    """側ごとに、最後に連鎖の記録があった時刻を持つ。"""

    def __init__(self, simulator: Any) -> None:
        self._simulator = simulator
        self._last_active: dict[str, float] = {side: float("-inf") for side in SIDES}

    def reset(self) -> None:
        self._last_active = {side: float("-inf") for side in SIDES}

    def observe(self, side: str, has_record: bool, now: float) -> None:
        """毎コマ、盤の変化を見る前に呼ぶ。"""
        if has_record:
            self._last_active[side] = float(now)

    def is_echo(self, side: str, event: Any, board: Any, now: float) -> bool:
        """盤の変化から出た連鎖が、終わった連鎖の計算し直しなら True (記録にしない)。"""
        if now - self._last_active[side] > ECHO_SEC:
            return False
        before = getattr(event, "before_board", None)
        if before is None or board is None:
            return False
        final = self._simulator.simulate(before).final_board
        return cells_unexplained(final, board) <= ECHO_CELL_TOL

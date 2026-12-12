"""初期化用の試合キーを維持し、入力回復だけを公開番号から除く。"""
from __future__ import annotations

from bisect import bisect_right
from typing import Any

BEFORE_FIRST_BOUNDARY = -1


class PublicMatchNumber:
    """評価状態を持たず、境界の対応だけを記録する。古い行にも同じ番号を返す。"""

    def __init__(self, require_zero: bool = False, visual: bool = False) -> None:
        self.require_zero = require_zero
        self.visual = visual
        self.armed = False
        self.starts: list[float] = []
        self.recoveries: list[int] = []
        self.last_boundary = BEFORE_FIRST_BOUNDARY

    def boundary(self, game: int, forced: bool, scored: bool, recovery: bool,
                 scores: tuple[int | None, int | None] | None = None) -> None:
        if game <= self.last_boundary:
            raise ValueError('内部試合キーは境界ごとに増加する必要があります')
        self.last_boundary = game
        # 得点境界との同時発生は実試合の開始を優先。不明な機器変更も省かない。
        omit = scores != (0, 0) if self.require_zero else forced and recovery and not scored
        if omit:
            self.recoveries.append(game)

    def number(self, game: int) -> int:
        return game - bisect_right(self.recoveries, game)

    def observe_zero(self, t: float, visible: bool, scores: tuple[int | None, int | None]) -> None:
        if visible:
            if self.armed:
                self.starts.append(t)
            self.armed = False
        elif any(value is not None and value > 0 for value in scores):
            self.armed = True

    def decorate(self, row: dict[str, Any]) -> dict[str, Any]:
        """保存評価行は書き換えず、公開用コピーにだけ番号を付ける。"""
        number = (bisect_right(self.starts, row['t_sec']) if self.visual and 't_sec' in row
                  else self.number(row['game']))
        return dict(row, public_game=number)

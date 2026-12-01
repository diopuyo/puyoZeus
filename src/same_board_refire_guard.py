"""同じ確定盤から、盤の計算による連鎖の早出し (mechanism='formula') を二度出さない (旗 PUYO_CHAIN_CONTINUITY の時だけ)。

11/22 PC1 Claude (W72): 連鎖をつなぐ旗 (PUYO_CHAIN_CONTINUITY) で、得点の欄が読めないコマが 2 コマ続くと「式が出た」と
みなし、固まった確定盤を ChainSimulator で計算して 1 連鎖の記録を作る。旗なしでは 3 回目の後に STABLE へ戻って
確定盤が空になり止まるが、旗では CHAIN に戻って確定盤が固まったままなので、組を置くたび (約 0.7 秒おき) に
同じ盤から同じ空振りを繰り返した (video_oiu_4YqJFTdFhrE_02 2P 14.2〜36.1 秒に 30 件、2P は連鎖していない)。

決まり: 盤の計算による早出しは、前に同じ側で早出しした時と確定盤が同じなら出さない。同じ盤のままでは、
新しい連鎖を盤から計算することはできない (本物の連鎖なら消えて盤が変わる)。掛け算式が実読できた早出し
(formula_read) は盤を見ないので、この決まりの外。
"""
from __future__ import annotations

from typing import Any

from src.board import BOARD_COLS, BOARD_ROWS

BoardKey = tuple[tuple[int, ...], ...]


def board_key(board: Any) -> BoardKey:
    """確定盤の全マスの値の組 (比べる用)。"""
    return tuple(tuple(int(board.get(r, c)) for c in range(BOARD_COLS)) for r in range(BOARD_ROWS))


class SameBoardRefireGuard:
    """側ごとに、最後に盤の計算で早出しした時の確定盤を覚える。"""

    def __init__(self) -> None:
        self._last: dict[str, BoardKey] = {}

    def blocked(self, side: str, board: Any) -> bool:
        """前の早出しと同じ盤なら True (出さない)。"""
        return self._last.get(side) == board_key(board)

    def remember(self, side: str, board: Any) -> None:
        """盤の計算で早出しした時に呼ぶ。"""
        self._last[side] = board_key(board)

    def reset(self) -> None:
        self._last.clear()

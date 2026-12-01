"""NEXT が動いたコマで、3 列目の 12 段目 (窒息の升) とその上の隠し段の確定を空に戻す (旗 PUYO_SPAWN_SLIDE_CLEAR、既定 OFF)。

ぷよの決まり: 新しい組が出る瞬間に 3 列目の 12 段目が埋まっていれば負け。NEXT が動いた = 新しい組が出た = その瞬間
この升は空だった (埋まっていたなら試合が終わっている)。だから NEXT が動いた時に確定盤のこの升が埋まっていれば、
それは出たばかりの組 (落下中のぷよ) を確定に入れた誤り。

11/22 PC1 Claude の調べ (配信 11/20 の光の切り抜き): 3 列目が 11 段目まで積まれていると、出たばかりの組が
「支えのある所」に見え、STABLE の事後復旧 (NEXT が動いたコマは落下中のぷよの決まりを通る) や、TSUMO_FALL からの
着地の確定が、組をそのまま確定に入れる。第 25 試合 1P は旗なしでも 7.47 秒・10.0 秒に 0.6 秒ずつ、旗
PUYO_RECOVERY_PLACED_BUDGET では 23.9〜27.73 秒に 3.8 秒、この升が埋まった (画面は × が見えていて空)。
第 16 試合 2P・第 5 試合 1P も試合が続くのに 2〜4 秒埋まった。この升の占有は Board.is_dead() (指標の 19 か所) と
死亡確定 (12 段目 + NEXT 不動) の入口なので、誤って埋まっている間は負けとして計算されうる。

直し: NEXT の動き (slide_motion) のコマで、その升が埋まっていれば、その升と上の隠し段を空に戻し、事後復旧の
数え (stable_recovery_counters) も捨てる。連鎖中 (CHAIN・GRAVITY_SETTLE) は組が出ないので何もしない。
本当の窒息 (置いて埋まる・おじゃまで埋まる) の後は NEXT が動かないので、死亡確定は変えない。旗 OFF では何もしない。

足した決まり (11/22 PC1 Claude、10/2 c0BQoMJwwQU 第 58 試合 2P 35.3 秒): 着地の確定が 1 コマで 3 マスを書いた
(置いた組の (4,4)・(7,3) と、出たばかりの次の組の (1,2))。組は 2 マスなので、窒息の升が「ちょうど 1 組 (おじゃま以外の
2 マス) と同じコマ」で空 → 色になったら、その升は出たばかりの組とみなして空に戻す (apply_landing)。本当の窒息は
この形にならない (組を 3 列目の上に置けば増えるのは窒息の升を含めて 2 マス、おじゃまで埋まれば増えるのはおじゃま)。
"""
from __future__ import annotations

import os
from typing import Any

ENV = 'PUYO_SPAWN_SLIDE_CLEAR'
DEATH_ROW = 1          # 12 段目 (Board の DEATH_ROW と同じ)
DEATH_COL = 2          # 3 列目
HIDDEN_ROW = 0         # 13 段目 (隠し段)
EMPTY = 0
BUSY_STATES = frozenset({'CHAIN', 'GRAVITY_SETTLE'})
PAIR_CELLS = 2         # 1 組のマス数
OJAMA = 9
PREV_ATTR = 'spawn_clear_prev_board'   # 前のコマの終わりの確定盤 (ctx に持たせる)


def enabled() -> bool:
    return os.environ.get(ENV, '0') == '1'


def _busy_or_empty(ctx: Any) -> bool:
    board = ctx.confirmed_board
    state = getattr(ctx.state, 'name', str(ctx.state))
    return board is None or state in BUSY_STATES or int(board.get(DEATH_ROW, DEATH_COL)) == EMPTY


def _clear(ctx: Any) -> None:
    for r in (HIDDEN_ROW, DEATH_ROW):
        ctx.confirmed_board.set(r, DEATH_COL, EMPTY)
        ctx.stable_recovery_counters.pop((r, DEATH_COL), None)
        ctx.recovery_cells.discard((r, DEATH_COL))


def apply(ctx: Any) -> bool:
    """NEXT が動いたコマで呼ぶ。窒息の升を空に戻したら True。"""
    if _busy_or_empty(ctx):
        return False
    _clear(ctx)
    return True


def _added(before: Any, after: Any) -> list[tuple[int, int, int]]:
    from src.board import BOARD_COLS, BOARD_ROWS
    return [(r, c, int(after.get(r, c))) for r in range(BOARD_ROWS) for c in range(BOARD_COLS)
            if int(before.get(r, c)) == EMPTY and int(after.get(r, c)) != EMPTY]


def apply_landing(ctx: Any) -> bool:
    """毎コマの終わりに呼ぶ。窒息の升が、ちょうど 1 組 (おじゃま以外の 2 マス) と同じコマで埋まったら空に戻す。"""
    before = getattr(ctx, PREV_ATTR, None)
    if before is None or _busy_or_empty(ctx) or int(before.get(DEATH_ROW, DEATH_COL)) != EMPTY:
        return False
    others = [v for v in _added(before, ctx.confirmed_board) if v[1] != DEATH_COL or v[0] > DEATH_ROW]
    if len(others) != PAIR_CELLS or any(v[2] == OJAMA for v in others):
        return False
    _clear(ctx)
    return True


def remember(ctx: Any) -> None:
    """毎コマの終わりに呼ぶ。次のコマの apply_landing のために、今の確定盤を控える。"""
    board = ctx.confirmed_board
    setattr(ctx, PREV_ATTR, None if board is None else board.copy())

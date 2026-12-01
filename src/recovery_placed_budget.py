"""置き終わったツモの色の分だけ、STABLE の事後復旧で空 → 色を足してよいとする勘定 (旗 PUYO_RECOVERY_PLACED_BUDGET、既定 OFF)。

W70 (KNOWN_WEAKNESSES、11/21 PC1 Claude): 落下中のツモを確定に入れないための決まり (falling_puyo_integrity) は、
事後復旧の空 → 色を「NEXT が動き (slide_motion)、かつ置きの確かめ (placement_validated) が通ったコマ」に限る。
ところが placement_validated は TSUMO_FALL のコマでしか計算されず、事後復旧は STABLE のコマでしか動かないので、
事後復旧で色が足されることは事実上無い。着地の瞬間の遷移の 1 コマで読めなかったぷよは、次の着地まで入らない。
相手の連鎖の光が上の段に重なると、その 1 コマが崩れやすく、置いたぷよが数秒入らない (配信 11/20 第 25 試合で約 5 秒)。

直し: NEXT が動くたびに、置き終わった組 (追加の直後の next_queue[-3]。[-2] は落下中、[-1] は NEXT) の 2 色を
勘定に積む (TTL 秒で失効)。ただし直前 RECENT_SEC 秒に確定盤へ入った同じ色があれば、それと相殺して積まない
(着地の合流が NEXT の動きより先に起きた時に、盤に入った色を二重に数えない)。
事後復旧の空 → 色の候補は、勘定に同じ色が残っている分だけ (下の段から) 通す。確定盤に色が増えたら、勘定から
同じ色を 1 つ消す (無ければ「最近入った色」として控える)。連鎖が始まったら全部空にする。
落下中のツモの色は積まないので、決まりの元の目的 (操作中のぷよを入れない) は保つ。旗 OFF では何も変えない。

出てくる所の除外 (11/22 PC1 Claude): 落下中の組が置き終わった組と同じ色だと、色の勘定だけでは区別できない。
配信 11/20 第 25 試合 1P で、出たばかりの組 (3 列目の 12・13 段目) を 24〜27 秒に確定へ入れ、3 列目の最上段が
3.8 秒埋まった (画面は × が見えていて空)。第 16 試合 2P の 12.4 秒も同じ。3 列目が高く積まれていると重力の検査
(安全弁C) も通ってしまう。そこで、隠し段 (row 0) と、組が出てくる・回る 12 段目の 2〜4 列目 (row 1 の col 1〜3) は
勘定では通さない (いつもの着地の確定には任せる)。3 列目の 12 段目は置き終わって埋まれば負けなので、足す必要も無い。
"""
from __future__ import annotations

import os
from typing import Any, Iterable

ENV = 'PUYO_RECOVERY_PLACED_BUDGET'
TTL_SEC = 6.0              # 置き終わった組の色を使える秒数 (光の下の遅れ 5 秒前後 + 余裕)
RECENT_SEC = 1.0           # 着地の合流と NEXT の動きの前後のずれを相殺する秒数
MAX_ENTRIES = 8            # 勘定の上限 (4 組分。隠し段に置いた分などが溜まり続けないように)
PLACED_INDEX = -3          # 追加の直後の next_queue で、置き終わった組 ([-1] NEXT・[-2] 落下中)
MIN_QUEUE = 3
EMPTY = 0
COLORS = frozenset({1, 2, 3, 4, 5})
LEFT, RECENT = 'left', 'recent'
HIDDEN_ROW = 0                      # 隠し段 (画面に出ない。読めた色は落下中の組の見込み)
SPAWN_ROW = 1                       # 組が出てくる 12 段目
SPAWN_COLS = frozenset({1, 2, 3})   # 出てくる 3 列目と、回して横になった時の 2・4 列目


def enabled() -> bool:
    return os.environ.get(ENV, '0') == '1'


def _lists(ctx: Any) -> tuple[list, list]:
    book = ctx.placed_budget
    return book.setdefault(LEFT, []), book.setdefault(RECENT, [])


def _prune(ctx: Any, now: float) -> None:
    left, recent = _lists(ctx)
    left[:] = [e for e in left if e[1] >= now][-MAX_ENTRIES:]
    recent[:] = [e for e in recent if e[1] >= now-RECENT_SEC]


def _take(entries: list, color: int) -> bool:
    for i, entry in enumerate(entries):
        if entry[0] == color:
            del entries[i]
            return True
    return False


def on_next(ctx: Any, now: float) -> None:
    """next_queue に新しい NEXT が足された直後に呼ぶ。置き終わった組の 2 色を積む。"""
    if len(ctx.next_queue) < MIN_QUEUE:
        return
    _prune(ctx, now)
    left, recent = _lists(ctx)
    for color in ctx.next_queue[PLACED_INDEX]:
        color = int(color)
        if color in COLORS and not _take(recent, color):
            left.append([color, now+TTL_SEC])
    _prune(ctx, now)


def clear(ctx: Any) -> None:
    ctx.placed_budget = {}


def consume_added(ctx: Any, before: Any, after: Any, now: float) -> None:
    """確定盤で空 → 色になったマスの色を、勘定から 1 つずつ消す。勘定に無ければ最近入った色として控える。"""
    if before is None or after is None:
        return
    left, recent = _lists(ctx)
    for color in _added_colors(before, after):
        if not _take(left, color):
            recent.append([color, now])


def _added_colors(before: Any, after: Any) -> Iterable[int]:
    from src.board import BOARD_COLS, BOARD_ROWS
    for r in range(BOARD_ROWS):
        for c in range(BOARD_COLS):
            color = int(after.get(r, c))
            if int(before.get(r, c)) == EMPTY and color in COLORS:
                yield color


def _spawn_area(r: int, c: int) -> bool:
    """落下中の組が居うる所 (隠し段・12 段目の 2〜4 列目)。勘定では通さない。"""
    return r == HIDDEN_ROW or (r == SPAWN_ROW and c in SPAWN_COLS)


def allowed(ctx: Any, candidates: list[tuple[int, int, int]], now: float) -> set[tuple[int, int]]:
    """空 → 色の候補のうち、勘定で説明できる分のマス (下の段から色ごとに残りの数まで)。"""
    _prune(ctx, now)
    remaining: dict[int, int] = {}
    for color, _ in _lists(ctx)[0]:
        remaining[color] = remaining.get(color, 0)+1
    out: set[tuple[int, int]] = set()
    for r, c, target in sorted(candidates, key=lambda v: -v[0]):
        if _spawn_area(r, c):
            continue
        if remaining.get(target, 0) > 0:
            remaining[target] -= 1
            out.add((r, c))
    return out

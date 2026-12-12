"""掛け算式の倍率から、その段が連鎖の何段目かを出す (連鎖をつなぐ旗の時の連鎖数の下限、W72 の残り、2026-11-23)。

倍率 = max(1, 連鎖ボーナス + 連結ボーナス + 色数ボーナス)。4〜7 個消し (左辺 40〜70) は塊が 1 つしかありえない
(2 つの塊は 8 個から) ので、色数ボーナスは 0、連結ボーナスは個数で決まり、倍率から連鎖ボーナス = 段の番号が一意に決まる。
消去数の全組み合わせを調べる場合は、8 個以上でも配点表で段が一意に決まる式を使う。
表に合わない倍率 (読み違い) と、複数の段で成立する式は使わない。

数えた段の数だけでは、1 段目の式を読み落とすと 1 少なくなる (video_39_01 1P 46.4 秒の 4 連鎖: 1 段目の 40×1 が読めず、
50×10・40×16・40×32 の 3 段)。40×32 は 4 段目 (連鎖ボーナス 32) なので 4 連鎖と分かる。
"""
from __future__ import annotations

from typing import Iterable

from src.formula_plausibility import possible_stages
from src.scoring import chain_power, connection_bonus

LEFT_UNIT = 10          # 左辺 = 消した個数 × 10
SINGLE_GROUP_MIN = 4    # 1 つの塊の最小 (4 個)
SINGLE_GROUP_MAX = 7    # 2 つの塊は 8 個からなので、7 個までは塊が 1 つ
MIN_MULTIPLIER = 1
MAX_LINK = 19           # 連鎖ボーナスの表の長さ (19 連鎖)。それ以上は使わない
PLAYABLE_LINKS = frozenset(range(1, MAX_LINK + 1))


def implied_link(left: int, right: int, *, allow_multiple_groups: bool = False) -> int | None:
    """消去数と倍率から、成立する段が一つならその番号を返す。"""
    if allow_multiple_groups:
        links = possible_stages(left, right) & PLAYABLE_LINKS
        return next(iter(links)) if len(links) == 1 else None
    if left % LEFT_UNIT:
        return None
    count = left // LEFT_UNIT
    if not SINGLE_GROUP_MIN <= count <= SINGLE_GROUP_MAX:
        return None
    for link in range(1, MAX_LINK + 1):
        if max(MIN_MULTIPLIER, chain_power(link) + connection_bonus(count)) == right:
            return link
    return None


def link_count(steps: Iterable, *, allow_multiple_groups: bool = False) -> int:
    """数えた段の数と、各段の倍率から出る「その段の番号 + 後に数えた段の数」の大きい方。"""
    items = list(steps)
    best = len(items)
    for index, step in enumerate(items):
        left, right = getattr(step, 'left', None), getattr(step, 'right', None)
        link = (None if left is None or right is None else
                implied_link(int(left), int(right), allow_multiple_groups=allow_multiple_groups))
        if link is not None:
            best = max(best, link + len(items) - 1 - index)
    return best

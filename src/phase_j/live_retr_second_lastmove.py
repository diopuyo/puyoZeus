"""撃った側のセカンドの手数に「おじゃまを降らせる最後の 1 手」を足す (旗 PUYO_RETR_SECOND_LAST_MOVE、既定 OFF)。

user の決まり (7/29・10/14): おじゃまは連鎖が終わった後、受け側のツモが着地した時に降る。置ける手数は
「連鎖の間に置ける手数 + 1 (着地を起こす最後の 1 手)」で、その 1 手で連鎖を起こせば相殺できる。
受け側の h (締め切りの式) にはこの +1 が入っているが、凍結の dl1k_retr.second_of の撃った側の手数
N = hands_in(盤, T) には入っておらず、N = 0 (受け側の返しが撃った側の連鎖より先に終わる) ならセカンド 0 になる
(10/30 の PC1 の定めの誤り)。旗 ON では second_of の中の hands_in だけ + 1 する (T ≤ 0 でも N = 1)。
受け側の返しが無い ('none') 時と盤・ツモが欠測の時は、凍結の関数のまま (+1 の前に返る)。

凍結のファイルは触らない。実行時に second_of と hands_in を包むだけ (使う時点の列の hook と同じやり方)。
学習の側 (PC2 share/retr_second_lastmove_20261121) と同じ定め。採否は 60 本の CV で決める。
"""
from __future__ import annotations

import os
import threading
from typing import Any, Callable

from ._live_ex_frozen.src import dl1k_retr as retr

ENV = 'PUYO_RETR_SECOND_LAST_MOVE'
LAST_MOVE = 1                     # 着地を起こす最後の 1 手
INSTALLED_ATTR = '_retr_second_last_move_installed'
# second_of の中にいる間だけ hands_in に + 1 する。計算は 1 つのスレッドで閉じるので、スレッドごとに数える。
_DEPTH = threading.local()


def enabled() -> bool:
    return os.environ.get(ENV, '0') == '1'


def _inside() -> int:
    return getattr(_DEPTH, 'n', 0)


def _wrap_hands_in() -> None:
    original: Callable = retr.hands_in

    def hands_in(board: Any, budget: float) -> int:
        n = original(board, budget)
        return n+LAST_MOVE if _inside() > 0 else n
    retr.hands_in = hands_in


def _wrap_second() -> None:
    original: Callable = retr.second_of

    def second_of(*args: Any, **kwargs: Any) -> tuple:
        _DEPTH.n = _inside()+1
        try:
            return original(*args, **kwargs)
        finally:
            _DEPTH.n = _inside()-1
    retr.second_of = second_of


def install() -> bool:
    """1 回だけ差し込む。2 回目以降は何もしない (戻り値 False)。"""
    if getattr(retr, INSTALLED_ATTR, False):
        return False
    _wrap_hands_in()
    _wrap_second()
    setattr(retr, INSTALLED_ATTR, True)
    return True

"""受け側が自分の連鎖の最中の時、撃った側のセカンドの時間を「連鎖の後に組む返しの終わり」まで測る
(旗 PUYO_RETR_SECOND_OWN_AFTER、既定 OFF)。

凍結の dl1k_retr._RetrRun.side は、受け側 s が連鎖中で PUYO_RETR_OWN_CHAIN が ON の時、fix.apply_own で
C = 今の連鎖の分 (own) + 連鎖の後に h 手で組める分 (future、ama) を出すのに、セカンドには ret = 'busy' を渡す。
busy の返しの終わりは今の連鎖の終わり ends[s] なので、撃った側の連鎖の方が長いと T ≤ 0 → N = 0 → セカンド 0。
C の大半は連鎖の後に組む分なのに、その返しが終わるまでに撃った側が置ける手を数えていない (11/21 PC1 の発見)。
  11/20 の配信の第 4 試合 t=349: 1P は小連鎖 (346.9〜351.2) の最中に 2P が 83 個を撃った。C 333・セカンド 0・
  net2 +245 と出たが、実際は 1P の返し (354.8〜364.5) の間に 2P が 11 手ほど置いて 569 個を撃ち返した。
  1P の小連鎖が終わった 352.3 からは通常の経路でセカンド 678・net2 −352 になる。第 17 試合 t=1010 も同じ形。
盤の小連鎖の経路 (dl1k_retr_continue.store) は同じ形を 'after_small' で渡しているので、それにそろえる:
  future > 0 の時 ret = after_small(start = max(連鎖の終わり end_s, 今), end = 同じ, after = ama(cummax, h))。
  返しの終わり = start + (k+1)·SPH + duration(段数) (k は cummax が h 手の値に最初に届いた手。通常の ama と同じ)。
  future = 0 (h = 0・探索の欠測・cummax の h 手の値が 1 個に満たない) と end_s が無い時は busy のまま。
旗 OFF では何も差し込まない。凍結のファイルは触らない (実行時に包むだけ)。採否は 60 本の CV で決める。
"""
from __future__ import annotations

import os
import threading
from typing import Any, Callable

from ._live_ex_frozen.src import dl1k_retr as retr
from ._live_ex_frozen.src import dl1k_retr_fix as fix

ENV = 'PUYO_RETR_SECOND_OWN_AFTER'
INSTALLED_ATTR = '_retr_second_own_after_installed'
OWN_WHY = 'own_chain'
# apply_own → second は 1 つのスレッドで続けて呼ばれる。連鎖の後の探索の cummax をスレッドごとに持つ。
_LAST = threading.local()


def enabled() -> bool:
    return os.environ.get(ENV, '0') == '1'


def after_ret(diag: dict, profile: list[int] | None, now: float) -> dict | None:
    """連鎖の後に組む返しの ret。使えない時は None (busy のまま)。"""
    end_s, h = diag.get('end_s'), int(diag.get('h') or 0)
    if diag.get('own_after_why') != 'ama' or not diag.get('own_after') or h <= 0:
        return None
    if end_s is None or profile is None:
        return None
    start = max(float(end_s), float(now))
    return dict(kind='after_small', start=start, end=start, after=dict(kind='ama', cummax=list(profile), h=h))


def _wrap_profile() -> None:
    original: Callable = retr.Ama.profile

    def profile(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = original(self, *args, **kwargs)
        if getattr(_LAST, 'capture', False):
            _LAST.profile = [int(v) for v in out]
        return out
    retr.Ama.profile = profile


def _wrap_after_chain() -> None:
    original: Callable = fix.after_chain

    def after_chain(engine: Any, side: int, board: Any, h: int, rate: int, pending: int) -> tuple:
        _LAST.profile, _LAST.capture = None, True
        try:
            out = original(engine, side, board, h, rate, pending)
        finally:
            _LAST.capture = False
        _LAST.own = (side, _LAST.profile if out[2] == 'ama' else None)
        return out
    fix.after_chain = after_chain


def _wrap_second() -> None:
    original: Callable = retr._RetrRun.second

    def second(self: Any, s: int, ret: dict, remainder: float) -> None:
        own = getattr(_LAST, 'own', None)
        _LAST.own = None
        if ret.get('kind') == 'busy' and self.why[s] == OWN_WHY and own is not None and own[0] == s:
            ret = after_ret(self.diag[s], own[1], self.now) or ret
        return original(self, s, ret, remainder)
    retr._RetrRun.second = second


def install() -> bool:
    """1 回だけ差し込む。2 回目以降は何もしない (戻り値 False)。"""
    if getattr(retr, INSTALLED_ATTR, False):
        return False
    _wrap_profile()
    _wrap_after_chain()
    _wrap_second()
    setattr(retr, INSTALLED_ATTR, True)
    return True

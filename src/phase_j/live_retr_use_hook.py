"""返しの見積もりの「使う時点」の列の材料を、作業側の計算ごとに diag[s]['use'] へ残す (既定 OFF)。

学習の行 (PC2 retr_usetime_cv_20261121 の usetime_hook.py 49a35cc93d39) と同じ記録を、配信の凍結の関数に
実行時だけ差し込む (凍結のファイルは触らない)。列の値 (extra) と engine の状態は変えない。記録だけ。

記録 (受け側 s ごと):
  cat   : 'basic' (hands() を通る通常の経路) / 'own' (受け側が連鎖中) / 'small' (盤の小連鎖)
  hmode : h の決め方 'deadline' / 'fixed1' / 'refire' / 'zero'
  D, S  : 攻め側の連鎖の終わりと受け側の打ち始め (秒)。Dnow は ends[o] が無い時の now
  h, I  : その計算の h と I
  kind  : C の出どころ 'ama' / 'board_chain' / 'h0' / 'own' / 'small' / None (探索が欠測)
  fixed : C のうち探索に依らない分
  cm    : C の探索の cummax (得点、16 要素)。探索しなかった時は None
  h2    : 致死の式に使う盤の 3 列目の高さ
  sec   : セカンドの材料 (back・攻め側の盤の埋まり数 lvl・攻め側の cummax cmo・返しの終わり ret_end 等)
"""
from __future__ import annotations

import threading
from typing import Any, Callable

import numpy as np

from ._live_ex_frozen.src import dl1k_retr as retr
from ._live_ex_frozen.src import dl1k_retr_continue as cont
from ._live_ex_frozen.src import dl1k_retr_deadline as refire
from ._live_ex_frozen.src import dl1k_retr_fix as fix

INSTALLED_ATTR = '_retr_use_hook_installed'
# 1 回の計算は 1 つのスレッドで閉じる (ex_speed の受け側スレッド)。直前の探索の結果をスレッドごとに持つ。
_LAST = threading.local()


def _last(name: str) -> Any:
    return getattr(_LAST, name, None)


def _set_last(**values: Any) -> None:
    for name, value in values.items():
        setattr(_LAST, name, value)


def _h2(board: Any) -> int | None:
    if board is None:
        return None
    b = np.asarray(board, dtype=np.int64).reshape(retr.ROWS, retr.COLS)
    return int(retr.heights(b)[retr.DEATH_COL])


def _ints(values: Any) -> list[int] | None:
    return None if values is None else [int(v) for v in values]


def _wrap_profile() -> None:
    original = retr.Ama.profile

    def profile(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = original(self, *args, **kwargs)
        _set_last(profile=_ints(out))
        return out
    retr.Ama.profile = profile


def _wrap_hands_in() -> None:
    original = retr.hands_in

    def hands_in(board: Any, budget: float) -> int:
        _set_last(lvl=int(np.count_nonzero(np.asarray(board) != 0)))
        return original(board, budget)
    retr.hands_in = hands_in


def _basic_record(run: Any, s: int, h: int, incoming: int) -> dict:
    o = 1-s
    if run.resolving[o] and run.ends[o] is not None:
        start = run.ends[s] if run.resolving[s] and run.ends[s] is not None else run.now
        u = dict(cat='basic', hmode='deadline', D=run.ends[o], S=start)
    else:
        u = dict(cat='basic', hmode='fixed1', D=None, S=run.now)
    u.update(h=int(h), I=int(incoming), rate=run.rate, kind=None, fixed=None, cm=None, h2=None, now=run.now)
    return u


def _wrap_run() -> None:
    run_cls = retr._RetrRun
    orig_hands, orig_capacity = run_cls.hands, run_cls.capacity

    def hands(self: Any, s: int, incoming: int) -> int | None:
        h = orig_hands(self, s, incoming)
        if h is not None:
            self.diag[s]['use'] = _basic_record(self, s, h, incoming)
        return h

    def capacity(self: Any, s: int, board: Any, h: int, pending: int) -> tuple:
        _set_last(profile=None)
        cap, ret, cm = orig_capacity(self, s, board, h, pending)
        u = self.diag[s].get('use')
        if u is not None and u.get('cat') == 'basic':
            u['h2'] = _h2(board)
            if cap is not None:
                kind = self.why[s]
                fixed = int(cap) if kind == 'board_chain' else 0
                u.update(kind=kind, fixed=fixed, cm=_ints(cm), steps=(ret or {}).get('steps'))
        return cap, ret, cm
    run_cls.hands, run_cls.capacity = hands, capacity


def _own_hmode(engine: Any, attacker: int, diag: dict, d_in: Any) -> str:
    att_res = bool(engine._resolving(attacker))
    own, incoming, s_end = int(diag['own_chain']), int(diag['I']), diag['end_s']
    if refire.enabled() and s_end is not None and incoming > own:
        return 'refire'
    if s_end is not None and d_in is not None and att_res:
        return 'deadline'
    if not att_res and incoming > own:
        return 'fixed1'
    return 'zero'


def _wrap_own() -> None:
    orig_wov, orig_own = fix.write_own_values, fix.apply_own

    def write_own_values(extra: dict, side: int, incoming: int, own: int, future: int,
                         visible: int, h: int, board: Any) -> Any:
        _set_last(h2=_h2(board))
        return orig_wov(extra, side, incoming, own, future, visible, h, board)

    def apply_own(engine: Any, value: dict, side: int, ends: list, extra: dict,
                  diag: dict, rate: int) -> tuple:
        _set_last(profile=None, h2=None)
        d_in, now = ends[1-side], engine.state.t
        why, rem = orig_own(engine, value, side, ends, extra, diag, rate)
        if why == 'own_chain':
            diag['use'] = dict(cat='own', hmode=_own_hmode(engine, 1-side, diag, d_in), D=d_in, Dnow=now,
                               S=diag['end_s'], h=int(diag['h']), I=int(diag['I']), fixed=int(diag['own_chain']),
                               cm=_last('profile') if diag['own_after_why'] == 'ama' else None,
                               rate=rate, h2=_last('h2'), kind='own', now=now)
        return why, rem
    fix.write_own_values, fix.apply_own = write_own_values, apply_own


def _wrap_small() -> None:
    orig_store = cont.store

    def store(run: Any, side: int, incoming: int, small: int, final: Any, hands_: int,
              future: int, visible: int, profile_: Any, detail: dict) -> None:
        prev = run.diag[side].get('use') or {}
        run.diag[side]['use'] = dict(cat='small', hmode='small', D=run.ends[1-side], Dnow=run.now, S=None,
                                     h=int(hands_), h_basic=prev.get('h'), I=int(incoming), fixed=int(small),
                                     cm=_ints(profile_) if detail.get('after_why') == 'ama' else None,
                                     rate=run.rate, h2=_h2(final), kind='small', small_end=float(detail['end']),
                                     now=run.now)
        return orig_store(run, side, incoming, small, final, hands_, future, visible, profile_, detail)
    cont.store = store


def _second_record(w: str, d: dict, ret: dict, resolving: list, ends: list, s: int) -> dict:
    rec = dict(why=w, back=d.get('back'), ret_end=d.get('ret_end'), ret_kind=ret['kind'],
               res_o=bool(resolving[1-s]), end_o=ends[1-s], lvl=_last('lvl'),
               cmo=_last('profile') if w == 'ama' else None, N=d.get('N'), T=d.get('T'))
    if ret['kind'] == 'after_small':
        rec.update(after_kind=ret['after']['kind'], small_end=ret['end'])
    return rec


def _wrap_second() -> None:
    original: Callable = retr.second_of

    def second_of(engine: Any, value: dict, s: int, now: float, ends: list, resolving: list,
                  ret: dict, rate: int, tracker: Any) -> tuple:
        _set_last(profile=None, lvl=None)
        sec, d, w = original(engine, value, s, now, ends, resolving, ret, rate, tracker)
        diags = getattr(engine, 'retr_diag', None)
        diag = diags[s] if diags is not None else None
        if diag is not None and diag.get('use') is not None:
            diag['use']['sec'] = _second_record(w, d, ret, resolving, ends, s)
        return sec, d, w
    retr.second_of = second_of


def install() -> bool:
    """1 回だけ差し込む。2 回目以降は何もしない (戻り値 False)。"""
    if getattr(retr, INSTALLED_ATTR, False):
        return False
    _wrap_profile()
    _wrap_hands_in()
    _wrap_run()
    _wrap_own()
    _wrap_small()
    _wrap_second()
    setattr(retr, INSTALLED_ATTR, True)
    return True

"""連鎖をつなぐ旗 (PUYO_CHAIN_CONTINUITY) の時、閉じる合図を取りこぼした連鎖の記録を閉じる (2026-11-25 の公開前の見直しの 1)。

連鎖をつなぐ旗は、記録を閉じる合図を「NEXT の動きを 2 コマの画像で確かめた時」「上端におじゃまが入った時」
「連鎖らしい状態が途切れた後の TSUMO_FALL」だけにしていて、時間の上限が無い。配信でコマが 2〜3 コマおきにしか
来ないと NEXT の動きを取りこぼし、記録が 4〜14 秒開いたままになる (その側は CHAIN のまま確定盤が凍る・
次の連鎖の段が同じ記録につながる・試合の境目をまたぐ)。

(a) PUYO_CHAIN_IDLE_CLOSE=1: 最後の動き (記録の出始め・連鎖数の変化・その側の式の値の変化) から IDLE_CLOSE_SEC の間
    何も無ければ閉じる。本物の連鎖は段が続く限り動きが更新されるので割れない。
    同じ式が出続けているだけでは延ばさない (最後の段の式は消えるまで 0.7 秒ほど残り、その分だけ閉じるのが遅れて
    次の連鎖につながるため)。
(b) PUYO_CHAIN_MATCH_END_CLOSE=1: 試合中でないコマ (is_match_active が偽) で、開いている記録を閉じる。

(c) PUYO_CHAIN_IDLE_CLOSE_ON_DROP=1: (a) の時間条件を、同じ側・同じ連鎖の観測中に
    入力番号が予定の間隔を超えた場合だけ使う。(a) も指定した場合は (c) を優先する。
いずれも既定 OFF・連鎖をつなぐ旗が ON の時だけ働く。
"""
from __future__ import annotations

import os
from typing import Any

SIDES = ("1P", "2P")
IDLE_ENV = "PUYO_CHAIN_IDLE_CLOSE"
DROP_ENV = "PUYO_CHAIN_IDLE_CLOSE_ON_DROP"
IDLE_SEC_ENV = "PUYO_CHAIN_IDLE_CLOSE_SEC"
MATCH_END_ENV = "PUYO_CHAIN_MATCH_END_CLOSE"
FLAG_ON = "1"
# 最後の動きから閉じるまでの秒数。評価セット 26 区間 (30Hz・旗 ON の 322 記録) で、連鎖数が増える間隔の最大は 2.27 秒
# (2 秒を超えるのは 1 件)、最後の段から閉じるまでが 2.5 秒を超える試合中の記録は 6 件 (2.0 秒だと 14 件)。
# 本物の連鎖を割らず、30Hz の出力をなるべく変えない短さとして 2.5 秒。次の連鎖が同じ記録につながる前に閉じる
# (video_oiu_znpv2drJb48_03 1P: 40.97 秒の 1 連鎖と 43.8 秒の 4 連鎖の間は 2.8 秒)。
IDLE_CLOSE_SEC = 2.5
REASON_IDLE = "idle"
REASON_MATCH_END = "match_end"


def idle_close_sec(environ: Any = None) -> float | None:
    """(a) の秒数。旗 OFF は None。PUYO_CHAIN_IDLE_CLOSE_SEC は確かめ用の上書き。"""
    env = os.environ if environ is None else environ
    if env.get(IDLE_ENV, "0") != FLAG_ON and env.get(DROP_ENV) != FLAG_ON:
        return None
    raw = env.get(IDLE_SEC_ENV)
    return float(raw) if raw else IDLE_CLOSE_SEC


def match_end_close_enabled(environ: Any = None) -> bool:
    """(b) の旗。"""
    env = os.environ if environ is None else environ
    return env.get(MATCH_END_ENV, "0") == FLAG_ON


def configure_chain_input_stride(pipe: Any, stride: int) -> None:
    """入力側の予定間隔を渡す。録画は元映像の間引き幅、装置の番号は 30 Hz 刻み。"""
    owner = getattr(pipe, "pipe", pipe)
    closer = getattr(owner, "_chain_idle_close", None)
    if closer is not None and closer.only_on_drop:
        closer.set_input_stride(stride)
    next_close = getattr(owner, "_chain_queue_close", None)
    if next_close is not None:
        next_close.set_input_stride(stride)


class ChainIdleClose:
    """側ごとに、開いている記録の最後の動きの時刻を持ち、閉じる理由を返す。"""

    def __init__(self, idle_sec: float | None, match_end: bool, only_on_drop: bool = False) -> None:
        self._idle_sec = idle_sec
        self._match_end = match_end
        self.only_on_drop = only_on_drop
        self._stride: int | None = None
        self._previous: dict[str, tuple[float, int]] = {}
        self._dropped: set[str] = set()
        self._last_move: dict[str, float | None] = {side: None for side in SIDES}
        self._count: dict[str, int | None] = {side: None for side in SIDES}
        self._formula: dict[str, Any] = {side: None for side in SIDES}
        self.closed: dict[str, int] = {REASON_IDLE: 0, REASON_MATCH_END: 0}

    @property
    def enabled(self) -> bool:
        """どちらかの決まりが ON か。"""
        return self._idle_sec is not None or self._match_end

    def reset(self) -> None:
        """試合の境目・入力の切り替えで忘れる (閉じた数は診断用なので残す)。"""
        for side in SIDES:
            self._forget(side)

    def _forget(self, side: str) -> None:
        self._previous.pop(side, None)
        self._dropped.discard(side)
        self._last_move[side] = None
        self._count[side] = None
        self._formula[side] = None

    def set_input_stride(self, stride: int) -> None:
        if stride < 1:
            raise ValueError("入力番号の間隔は 1 以上")
        if stride != self._stride:
            self.reset()
            self._stride = stride

    def _observe_index(self, side: str, trigger: float, index: int | None) -> None:
        previous = self._previous.get(side)
        if index is None or self._stride is None:
            self._forget(side)
            return
        if previous is not None:
            old_trigger, old_index = previous
            if old_trigger != trigger or index < old_index:
                self._forget(side)
            elif index - old_index > self._stride:
                self._dropped.add(side)
        self._previous[side] = (trigger, index)

    def close_reason(self, side: str, now: float, event: Any, formula: Any,
                     match_active: bool, frame_idx: int | None = None) -> str | None:
        """毎コマ両側について呼ぶ。formula はその側の有効な式の値 (無ければ None)。閉じるべき時だけ理由を返し、数える。"""
        if event is None:
            self._forget(side)
            return None
        if self.only_on_drop:
            self._observe_index(side, event.trigger_sec, frame_idx)
        reason = self._reason(side, now, event, formula, match_active)
        if reason is not None:
            self.closed[reason] += 1
            self._forget(side)
        return reason

    def _reason(self, side: str, now: float, event: Any, formula: Any,
                match_active: bool) -> str | None:
        if self._match_end and not match_active:
            return REASON_MATCH_END
        count = int(getattr(event, "chain_count", 0) or 0)
        last = self._last_move[side]
        new_formula = formula is not None and formula != self._formula[side]
        if formula is not None:
            self._formula[side] = formula
        if last is None or new_formula or count != self._count[side]:
            self._last_move[side] = now
            self._count[side] = count
            return None
        if (self._idle_sec is not None and now - last >= self._idle_sec
                and (not self.only_on_drop or side in self._dropped)):
            return REASON_IDLE
        return None

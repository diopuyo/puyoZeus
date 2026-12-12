"""コマ落ち後に絶対ツモ数が欠けた側だけ、返し量のツモを履歴から探す。"""
from __future__ import annotations

import os
from typing import Any

ENV = 'PUYO_RETR_TSUMO_FALLBACK_ON_DROP'


def enabled() -> bool:
    return os.environ.get(ENV) == '1'


def install() -> bool:
    """通常 EX と retD が使う同じツモ位置の取得処理に一度だけ差し込む。"""
    from ._live_ex_frozen.src import dl1k_retr

    original = dl1k_retr.seed_pairs
    if getattr(original, '_live_position_fallback', False):
        return False

    def seed_pairs(engine: Any, side: int, busy: bool, matcher: Any = None) -> tuple[list | None, str]:
        result = original(engine, side, busy, matcher)
        if result[1] != 'pos_unknown' or not enabled():
            return result
        counts = getattr(engine, 'absolute_tsumo_counts', None)
        drop_game = getattr(engine, '_retr_position_drop_game', None)
        if counts is None or counts[side] is not None or drop_game is None or drop_game != engine.state.game_idx:
            return result
        # 既存の履歴照合をこの側の計算でだけ使う。反対側の確定数は計算後も使う。
        engine.absolute_tsumo_counts = None
        try:
            pairs, reason = original(engine, side, busy, matcher)
        finally:
            engine.absolute_tsumo_counts = counts
        return (pairs, reason) if pairs is not None else result

    seed_pairs._live_position_fallback = True
    dl1k_retr.seed_pairs = seed_pairs
    return True

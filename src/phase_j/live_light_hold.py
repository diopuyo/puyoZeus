"""候補ごとに従来の保持規則を適用し、異なる候補のEXを混ぜない。"""
from __future__ import annotations
from typing import Any
import math


def kept_result(result: Any) -> dict:
    """旗 OFF では結果に触らず {} (今と同じ)。ON では返しの使う時点の列の材料だけを残す。"""
    from .live_retr_use_cols import RESULT_KEY, enabled
    if not enabled() or not isinstance(result, dict):
        return {}
    uses = result.get(RESULT_KEY)
    return {} if uses is None else {RESULT_KEY: uses}


def identity(row: dict) -> tuple:
    return tuple(None if side is None else (side['chain_id'], side['total'],
                 tuple(side.get('steps', ())), tuple(tuple(r) for r in side.get('final', ())))
                 for side in row['sides'])


def available(owner: Any, base: tuple, now: float, input_t: float, cutoff: float,
              key: dict, source: dict | None, reason: str, epoch: Any) -> tuple:
    from .live_ex_hold import LiveExHold
    if source is not None:
        # 行時刻ごとの保持を複製するとき、使わない探索木まで複製しない。
        # 候補・重み・EX列は残し、元の計算結果には手を加えない。
        # 返しの使う時点の列の材料 (小さい) だけは残す。旗 OFF では結果に無いので今と同じ {}
        owner._light_choices = [dict(row, result=kept_result(row.get('result')))
                                for row in source.get('light_scenarios', [])]
    choices = getattr(owner, '_light_choices', [])
    if not choices:
        owner._light_holds = {}
        return base
    holds = getattr(owner, '_light_holds', {})
    owner._light_holds = {identity(row): holds.get(identity(row)) for row in choices}
    results = []
    for row in choices:
        token = identity(row)
        child = owner._light_holds[token]
        if child is None:
            child = LiveExHold(owner.media_fresh, owner.fresh_sec)
            child._light_child = True
            owner._light_holds[token] = child
        selected = None if source is None else dict(source, extra=row['extra'], result=row['result'])
        value, why = child.available(now, input_t, cutoff, key, selected, reason, epoch)
        extra = value['extra'] if value is not None else dict.fromkeys(owner.learning, math.nan)
        results.append(dict(row, extra=extra, hold_audit={} if value is None else value.get('hold_audit', {})))
    value, why = base
    if value is not None:
        value = dict(value, light_scenarios=results)
    return value, why

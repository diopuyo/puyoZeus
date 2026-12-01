"""同じ側の式の継続と発火境界を使う記録の試作。既定では使わない。"""
from __future__ import annotations

from typing import Any

from src.formula_plausibility import possible_stages
from src.record_redesign_observer import CHAIN_STATES

FORMULA_SILENCE_SEC = 0.5
ORIGIN_REUSE_SEC = 1.2


def detach_inactive_origins(owner: Any, sides: list[dict]) -> list[dict]:
    """試合外で持ち越された発火には式を結ばず、原通知を診断用に残す。"""
    if not hasattr(owner, '_inactive_fire_origins'):
        owner._inactive_fire_origins = {}
    blocked = owner._inactive_fire_origins
    result = []
    for side in sides:
        chain, name = side.get('chain'), side['side']
        if chain is not None and side['state'] == 'MENU':
            blocked[name] = chain['trigger_sec']
        if chain is not None and blocked.get(name) == chain['trigger_sec']:
            side = dict(side, chain=None, unassociated_chain=chain,
                        chain_unassociated_reason='origin_carried_through_menu')
        elif chain is not None:
            blocked.pop(name, None)
        result.append(side)
    return result


def stage(formula: dict | None) -> int | None:
    """一つの段に決まらない式を境界の根拠にしない。"""
    if not formula:
        return None
    left, right = formula.get('left'), formula.get('right')
    if not isinstance(left, int) or not isinstance(right, int):
        return None
    stages = possible_stages(left, right)
    return next(iter(stages)) if len(stages) == 1 else None


def continues(history: Any, side: dict, now: float) -> bool:
    """新しい検出通知でも、直前から続く後段の式なら同じ発火を保つ。"""
    steps = history.active['steps'] if history.active else []
    previous = stage(steps[-1]) if steps else None
    current = stage(side.get('formula_step') or side.get('formula'))
    return (previous is not None and current is not None and current >= previous
            and current > 1 and now - history.last_formula_sec <= FORMULA_SILENCE_SEC)


def start(observer: Any, row: dict, side: dict, history: Any, fresh: bool) -> dict:
    """既に閉じた通知を新しい起点として再利用しない。"""
    chain = side.get('chain')
    recent = chain is not None and 0 <= row['t_sec']-chain['trigger_sec'] <= ORIGIN_REUSE_SEC
    selected = side if fresh or recent else dict(side, chain=None)
    event = observer._start(row, selected, history)
    if not fresh and not recent:
        event['origin_reason'] = 'formula_without_new_trigger'
    return event


def observe(observer: Any, row: dict, side: dict) -> list[dict]:
    """通知の取り違えを避け、式が表示中の一時的STABLEでは閉じない。"""
    history, now = observer.sides[side['side']], row['t_sec']
    events, chain, step = [], side['chain'], side['formula_step']
    if side['state'] == 'MENU' and history.last_state != 'MENU' and history.active is not None:
        events.append(observer._event(row, side['side'], 'fire_censored',
            reason='menu_boundary', **history.active))
        history.active = None
    causal = chain is not None and chain['trigger_sec'] <= now
    fresh = causal and chain['trigger_sec'] != history.last_trigger
    entering = side['state'] in CHAIN_STATES and history.last_state not in CHAIN_STATES
    continuation = fresh and continues(history, side, now)
    if fresh and history.active is not None and not continuation:
        events.append(observer._event(row, side['side'], 'fire_censored',
            reason='new_trigger', **history.active))
        history.active = None
    if history.active is None and (fresh or entering or step is not None):
        events.append(start(observer, row, side, history, fresh))
    if causal:
        history.last_trigger = chain['trigger_sec']
    if (side.get('formula') or {}).get('valid', False) or step is not None:
        history.last_formula_sec = now
    if step is not None:
        history.active['steps'].append(step)
        events.append(observer._event(row, side['side'], 'formula_step', **step))
    if side['state'] == 'OJAMA_FALL' and history.ojama_entry is None:
        history.ojama_entry = history.stable
    if side['state'] == 'STABLE' and side['confirmed_board'] is not None:
        if history.active is not None and now - history.last_formula_sec > FORMULA_SILENCE_SEC:
            events.append(observer._finish(row, side, history))
        events.extend(observer._settled(row, side, history))
    history.last_state = side['state']
    return events

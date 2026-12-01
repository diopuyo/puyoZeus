"""発火後の式を使う訂正を、元の発火通知とは別の時刻の記録として残す。"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import replace
from typing import Any

from src.prefire_stage_select import select, WINDOW_AFTER_SEC, WINDOW_BEFORE_SEC

HISTORY_FRAMES = 48


class PrefireSelection:
    """短い画像観測窓だけを保持する。式の値から盤のセルを作らない。"""

    def __init__(self, temporal: bool = False, fall: bool = False) -> None:
        self.temporal, self.fall = temporal, fall
        self.buffers: dict[str, deque] = {}
        self.fires: dict[str, dict] = {}
        self.game: int | None = None

    def observe(self, row: dict, side: dict, events: list[dict]) -> list[dict]:
        if self.game != row['game_idx']:
            self.buffers.clear()
            self.fires.clear()
            self.game = row['game_idx']
        name, now = side['side'], row['t_sec']
        buffer = self.buffers.setdefault(name, deque(maxlen=HISTORY_FRAMES))
        sample = dict(t=now, state=side['state'], board=deepcopy(side['raw_cnn_board']))
        samples = [sample, dict(sample, board=deepcopy(side['confirmed_board']))]
        buffer.append(samples)
        for event in events:
            if event['kind'] == 'fire_start':
                self.fires[name] = dict(id=event['fire_id'], trigger=event['trigger_sec'],
                    before=event['chain_before'], candidates=[v for group in buffer for v in group], steps=[], last=None)
            elif event['kind'] == 'formula_step' and name in self.fires:
                self.fires[name]['steps'].append(event)
        fire = self.fires.get(name)
        if fire is None:
            return events
        if fire['trigger']-WINDOW_BEFORE_SEC <= now <= fire['trigger']+WINDOW_AFTER_SEC:
            if not fire['candidates'] or fire['candidates'][-1]['t'] != now:
                fire['candidates'].extend(samples)
        if not fire['steps']:
            return events
        if not any(e['kind'] == 'formula_step' for e in events) and now > fire['trigger']+WINDOW_AFTER_SEC:
            return events
        selected = select(fire['before'], fire['candidates'], fire['steps'], fire['trigger'],
                          reject_unstable=self.temporal, reject_fall=self.fall)
        if selected != fire['last']:
            events.append(dict(kind='fire_board_selected', side=name, frame=row['frame'],
                game_idx=row['game_idx'], observed_at_sec=now, fire_id=fire['id'],
                trigger_sec=fire['trigger'], **selected))
            fire['last'] = selected
        return events


def publication(pipe: Any, result: Any, now: float) -> Any:
    """認識通知の発火原票へ選択結果を公開する。通常の確定盤は変えない。"""
    capture = getattr(pipe, '_b3_capture', None)
    selector = getattr(getattr(capture, 'observer', None), 'prefire_selector', None)
    if selector is None:
        return result
    sides = []
    for name, side in (('1P', result.p1), ('2P', result.p2)):
        fire = selector.fires.get(name)
        event = side.chain_event
        if event is None:
            sides.append(side)
            continue
        value = dict(board=None, reason='unmatched_fire_origin')
        if fire is not None and abs(fire['trigger']-event.trigger_sec) < 1e-6:
            value = deepcopy(fire['last']) if fire['last'] else dict(board=None, reason='awaiting_formula')
        value.update(trigger_sec=event.trigger_sec, available_at_sec=now, method='observed_stage_match')
        sides.append(replace(side, prefire_snapshot=value))
    return replace(result, p1=sides[0], p2=sides[1])

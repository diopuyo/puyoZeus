"""位置を確認できた側の得点・式を、両盤が必要な評価から独立して公開する。"""
from __future__ import annotations

from copy import copy
from dataclasses import asdict
import pickle
import time
from typing import Any

from src.board_state_machine import BoardState
from src.recognition_pipeline import PipelineResult, SideResult

HIDDEN = 'scene_side_unconfirmed'
SIDES = ('1P', '2P')


def observations(reader: Any, image: Any, visible: tuple[bool, bool], offsets: dict) -> tuple[dict, ...]:
    rows = []
    for name, present in zip(SIDES, visible):
        value = None
        formula = dict(valid=False,left=None,right=None,product=None,mult_ncc=None,reject_reason=HIDDEN)
        if present:
            dx, dy = offsets[name]
            value, _, digits, confidences = reader.read_side_detail_at_offset(image, name, dx, dy)
            fixed_reader = copy(reader)
            fixed_reader._region_offsets = {**reader._region_offsets, name:(dx,dy)}
            fixed_reader._auto_align = None
            formula = asdict(fixed_reader.read_formula_side(image, name, digits, confidences))
            if formula['valid']:
                value = None
        rows.append(dict(side=name, score=value, formula=formula,
                         hold_reason=None if present else HIDDEN))
    return tuple(rows)


def partial_notice(pipe: Any, frame: Any) -> Any:
    from .live_bridge import PipelineView, RecognitionNotice

    owner = getattr(pipe, 'pipe', pipe)
    tracking = pipe.source.active_source._scene_alignment
    waiting = getattr(pipe, 'waiting_after_finish', False)
    visible = (False, False) if waiting else frame.visible_sides
    sides = observations(owner._score_ocr, frame.image, visible, tracking.ocr_offsets)
    state = BoardState.MENU if waiting else BoardState.EFFECT
    players = [SideResult(side=r['side'], state=state, cnn_board=None, inferred_board=None,
                          confirmed_board=None, drift=None, score=r['score'], score_delta=0, chain_event=None,
                          board_none_reason=r['hold_reason']) for r in sides]
    result = PipelineResult(frame.index, frame.media_sec, not waiting, *players)
    scores = tuple(r['score'] for r in sides)
    formulas = tuple(bool(r['formula'] and r['formula']['valid']) for r in sides)
    view = PipelineView((0, 0), (None, None), scores, formulas)
    if waiting:
        pipe.hold_finished_match()
        return RecognitionNotice(frame.index, frame.media_sec, frame.captured_at, time.perf_counter(),
                                 pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL), view, frame.dropped_before)
    row = dict(kind='frame', frame=frame.index, t_sec=frame.media_sec, available_at_sec=frame.media_sec,
               game_idx=getattr(getattr(owner,'_b3_capture',None),'game',0),
               adopted_game=getattr(getattr(owner,'_b3_queues',None),'current_game',None), sides=list(sides),
               partial_scene=True, match_active=True, match_end_locked=False)
    return RecognitionNotice(frame.index, frame.media_sec, frame.captured_at, time.perf_counter(),
                             pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL), view,
                             frame.dropped_before, (row, [], [], getattr(pipe, 'epoch', 0)), sides)


def public_sides(sides: tuple[dict, ...]) -> dict:
    """配信先へは得点・式の値と側別保留理由を残す。"""
    out = {}
    for side in sides:
        formula = side['formula']
        value = {k:formula[k] for k in ('left','right','product')} if formula and formula['valid'] else None
        out[side['side']] = dict(score=side['score'], formula=value, hold_reason=side['hold_reason'])
    return out


def message(sides: tuple[dict, ...]) -> str:
    parts = []
    for r in sides:
        formula = r['formula']
        if r['hold_reason']:
            text = '保留（枠を確認できず）'
        elif formula and formula['valid']:
            text = f"{formula['left']}×{formula['right']}"
        else:
            text = '読取中' if r['score'] is None else f"{r['score']:,}点"
        parts.append(f"{r['side']} {text}")
    return ' ／ '.join(parts)

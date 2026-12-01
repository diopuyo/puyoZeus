"""画像上の小さい落下先表示と、接地前の組・おじゃまを公開盤へ混ぜない試作。"""
from __future__ import annotations
from dataclasses import replace
from typing import Any
import os
import cv2
import numpy as np
from src.board import BOARD_ROWS, BOARD_COLS, HIDDEN_ROWS, VISIBLE_ROWS
from src.board_state_machine import BoardState

HUES = {1: ((0,13),(166,179)), 2: ((100,130),), 3: ((50,85),),
        4: ((14,38),), 5: ((130,165),)}
GHOST_AREA_MIN, GHOST_AREA_MAX = 0.07, 0.18
GHOST_DIMENSION_MAX, GHOST_WHITE_MAX = 0.55, 0.10
SATURATION_MIN, VALUE_MIN = 130, 100
WHITE_VALUE_MIN, WHITE_SATURATION_MAX = 200, 80
HSV_MAX, HUE_MAX = 255, 179
INNER_MARGIN = 4
CONFIRM_FRAMES, TOP_CELLS = 2, 2
PAIR_CELLS, MIN_FALLING_GARBAGE = 2, 2
COLOURED_MIN, COLOURED_MAX = 1, 5
MOTION_MIN = 1.0
BOARD_FIELDS = ('raw_cnn_board','cnn_board','inferred_board','confirmed_board','evaluation_confirmed_board')


def floating(grid: np.ndarray) -> np.ndarray:
    mask = np.zeros(grid.shape, dtype=bool)
    for col in range(BOARD_COLS):
        gap = False
        for row in range(BOARD_ROWS-1,HIDDEN_ROWS-1,-1):
            if grid[row,col] == 0:
                gap = True
            elif gap:
                mask[row,col] = True
    return mask


def small_display(patch: np.ndarray, colour: int) -> bool:
    mask = np.zeros(patch.shape[:2],dtype=np.uint8)
    for low,high in HUES[colour]:
        mask |= cv2.inRange(patch,(low,SATURATION_MIN,VALUE_MIN),(high,HSV_MAX,HSV_MAX))
    area = cv2.countNonZero(mask)/mask.size
    if not GHOST_AREA_MIN <= area <= GHOST_AREA_MAX:
        return False
    count,_,stats,_ = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return False
    largest = stats[1+np.argmax(stats[1:,cv2.CC_STAT_AREA])]
    if largest[cv2.CC_STAT_WIDTH] > patch.shape[1]*GHOST_DIMENSION_MAX or largest[cv2.CC_STAT_HEIGHT] > patch.shape[0]*GHOST_DIMENSION_MAX:
        return False
    inner = patch[INNER_MARGIN:-INNER_MARGIN,INNER_MARGIN:-INNER_MARGIN]
    white = cv2.inRange(inner,(0,0,WHITE_VALUE_MIN),(HUE_MAX,WHITE_SATURATION_MAX,HSV_MAX))
    return cv2.countNonZero(white)/white.size < GHOST_WHITE_MAX


def display_mask(hsv: np.ndarray, grids: list[np.ndarray], bgr: bool = False) -> np.ndarray:
    result = np.zeros((BOARD_ROWS,BOARD_COLS),dtype=bool)
    wanted = set()
    for grid in grids:
        for col in range(BOARD_COLS):
            for row in (np.flatnonzero(grid[HIDDEN_ROWS:,col])+HIDDEN_ROWS)[:TOP_CELLS]:
                if int(grid[row,col]) in HUES:
                    wanted.add((int(row),col,int(grid[row,col])))
    height,width = hsv.shape[:2]
    for row,col,colour in wanted:
        patch = hsv[round((row-HIDDEN_ROWS)*height/VISIBLE_ROWS):round((row-HIDDEN_ROWS+1)*height/VISIBLE_ROWS),
                    round(col*width/BOARD_COLS):round((col+1)*width/BOARD_COLS)]
        if bgr:
            patch = cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
        if small_display(patch,colour):
            result[row,col] = True
    return result


def remove_cells(side: Any, mask: np.ndarray, falling: bool) -> Any:
    if not falling and not np.any(mask):
        return side
    values = {}
    for name in BOARD_FIELDS:
        board = getattr(side,name,None)
        if board is None:
            continue
        erased = mask & (board._grid>=COLOURED_MIN) & (board._grid<=COLOURED_MAX)
        if np.any(erased):
            copied = board.copy()
            copied._grid[erased] = 0
            values[name] = copied
    if falling:
        values.update(state=BoardState.OJAMA_FALL,confirmed_board=None,evaluation_confirmed_board=None)
    if values and hasattr(side,'prob_board'):
        values['prob_board'] = None
    return replace(side,**values) if values else side


class VisibleBoardGuard:
    def __init__(self, ghost: bool = False, fall: bool = False) -> None:
        self.ghost,self.fall = ghost,fall
        self.previous: dict[int,np.ndarray] = {}
        self.support: dict[int,np.ndarray] = {}
        self.diagnostics: dict[int,dict] = {}

    def side(self, frame: np.ndarray, region: Any, side: Any, index: int) -> Any:
        crop = frame[region.y:region.y+region.height,region.x:region.x+region.width]
        gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        previous,self.previous[index] = self.previous.get(index),gray
        raw = side.raw_cnn_board if side.raw_cnn_board is not None else side.cnn_board
        mask = np.zeros((BOARD_ROWS,BOARD_COLS),dtype=bool)
        if raw is None or side.state in (BoardState.MENU,BoardState.CHAIN,BoardState.GRAVITY_SETTLE):
            self.support[index] = mask.astype(np.uint8)
            if side.state == BoardState.MENU:
                self.previous.pop(index,None)
            return side
        airborne = floating(raw._grid)
        if self.ghost:
            grids = [raw._grid]+([side.confirmed_board._grid] if side.confirmed_board is not None else [])
            small = display_mask(crop,grids,bgr=True)
            counts = np.where(small,np.minimum(self.support.get(index,mask)+1,CONFIRM_FRAMES),0)
            self.support[index] = counts
            mask |= counts >= CONFIRM_FRAMES
            pair = airborne & (raw._grid>=COLOURED_MIN) & (raw._grid<=COLOURED_MAX)
            if 0 < np.count_nonzero(pair) <= PAIR_CELLS and np.count_nonzero(airborne)==np.count_nonzero(pair):
                mask |= pair
        garbage = int(np.count_nonzero(airborne & (raw._grid==9)))
        motion = cv2.norm(previous,gray,cv2.NORM_L1)/gray.size if previous is not None and previous.shape==gray.shape else 0.
        falling = self.fall and side.state==BoardState.STABLE and garbage>=MIN_FALLING_GARBAGE and motion>MOTION_MIN
        self.diagnostics[index] = dict(removed=np.argwhere(mask).tolist(),falling=falling,
                                       floating_garbage=garbage,motion=motion)
        return remove_cells(side,mask,falling)

    def update(self, pipe: Any, frame: np.ndarray, result: Any) -> Any:
        reader = getattr(getattr(pipe,'pipe',pipe),'_reader',None)
        if reader is None:
            return result
        sides = [self.side(frame,region,side,i) for i,(region,side) in enumerate(
            ((reader._p1_region,result.p1),(reader._p2_region,result.p2)))]
        return replace(result,p1=sides[0],p2=sides[1])


def enrich(pipe: Any, frame: np.ndarray, result: Any) -> Any:
    """旗が有効な認識通知だけに適用し、入力の切替では窓を引き継がない。"""
    owner = getattr(pipe,'pipe',pipe)
    epoch = getattr(pipe,'epoch',None)
    if not hasattr(owner,'_visible_board_guard') or getattr(owner,'_visible_board_guard_epoch',None)!=epoch:
        owner._visible_board_guard = VisibleBoardGuard(
            ghost=os.environ.get('PUYO_BOARD_GHOST_GUARD','0')=='1',
            fall=os.environ.get('PUYO_BOARD_FALL_GUARD','0')=='1')
        owner._visible_board_guard_epoch = epoch
    return owner._visible_board_guard.update(pipe,frame,result)

from dataclasses import make_dataclass
import cv2
import numpy as np
from src.board import Board
from src.board_state_machine import BoardState
from src.board_visible_guard import VisibleBoardGuard,small_display,floating
from src.image_reader import BoardRegion

Side=make_dataclass('GuardSide',['state','raw_cnn_board','cnn_board','inferred_board',
                               'confirmed_board','evaluation_confirmed_board','prob_board'])


def side(grid: np.ndarray, state: BoardState = BoardState.STABLE) -> object:
    value=Board.from_list(grid.tolist())
    return Side(state,value,value,value,value,value,None)


def test_small_drop_display_without_eyes_and_full_puyo_with_eyes() -> None:
    ghost=np.zeros((60,64,3),dtype=np.uint8)
    cv2.circle(ghost,(32,30),12,(115,220,220),-1)
    assert small_display(ghost,2)
    actual=np.zeros_like(ghost)
    cv2.circle(actual,(32,30),26,(115,220,220),-1)
    cv2.circle(actual,(24,25),7,(0,0,255),-1)
    cv2.circle(actual,(40,25),7,(0,0,255),-1)
    assert not small_display(actual,2)


def test_operator_pair_removed_but_hidden_row_preserved() -> None:
    grid=np.zeros((13,6),dtype=int)
    grid[0,3]=10
    grid[4,2],grid[5,2]=1,2
    original=side(grid)
    guard=VisibleBoardGuard(ghost=True)
    result=guard.side(np.zeros((720,384,3),dtype=np.uint8),BoardRegion(0,0,384,720),original,0)
    assert result.confirmed_board._grid[4,2]==0
    assert result.confirmed_board._grid[5,2]==0
    assert result.confirmed_board._grid[0,3]==10
    assert original.confirmed_board._grid[4,2]==1


def test_chain_animation_not_mistaken_for_operator_pair() -> None:
    grid=np.zeros((13,6),dtype=int)
    grid[4,2],grid[5,2]=1,2
    original=side(grid,BoardState.CHAIN)
    result=VisibleBoardGuard(True,True).side(np.zeros((720,384,3),dtype=np.uint8),BoardRegion(0,0,384,720),original,0)
    assert result is original


def test_floating_garbage_requires_motion_and_does_not_publish_stable_board() -> None:
    grid=np.zeros((13,6),dtype=int)
    grid[4,2]=grid[4,3]=9
    guard=VisibleBoardGuard(fall=True)
    region=BoardRegion(0,0,384,720)
    blank=np.zeros((720,384,3),dtype=np.uint8)
    assert guard.side(blank,region,side(grid),0).state==BoardState.STABLE
    assert guard.side(blank,region,side(grid),0).state==BoardState.STABLE
    result=guard.side(np.full_like(blank,255),region,side(grid),0)
    assert result.state==BoardState.OJAMA_FALL
    assert result.confirmed_board is None


def test_grounded_garbage_is_not_falling() -> None:
    grid=np.zeros((13,6),dtype=int)
    grid[-1,2]=grid[-1,3]=9
    assert not floating(grid).any()

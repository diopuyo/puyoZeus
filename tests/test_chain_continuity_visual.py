"""光を移動と区別し、30Hzで大きく動いた本当のNEXTも拾う。"""
from pathlib import Path

import numpy as np
import pytest

from src.chain_boundary_visual import incoming_ojama, verified_next_motion
from src.next_slide_detector import NextSlideDetector

FIXTURE = Path(__file__).parent / 'fixtures/chain_continuity_20261120.npz'
ROIS = dict(next1=(100, 430, 680, 855), next2=(100, 430, 1065, 1240),
            top1=(150, 230, 272, 656), top2=(150, 230, 1252, 1636))


def frame(index: int, version: str) -> np.ndarray:
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    with np.load(FIXTURE) as data:
        for name, (y0, y1, x0, x1) in ROIS.items():
            key = f'c{index}_{version}_{name}'
            if key in data:
                image[y0:y1, x0:x1] = data[key]
    return image


@pytest.mark.parametrize('index,side', [(0, '2P'), (5, '1P'), (6, '1P'), (7, '1P'), (8, '2P')])
def test_occluded_or_fast_next_does_not_delay_real_end(index: int, side: str) -> None:
    previous, current = frame(index, 'prev'), frame(index, 'curr')
    assert not verified_next_motion(previous, current, side)
    assert verified_next_motion(previous, current, side, include_upper=True)
    assert NextSlideDetector(side=side).update(previous, current, verify_motion=True, verify_upper=True).slide_motion


@pytest.mark.parametrize('index', [1, 2, 3])
def test_lighting_of_existing_garbage_is_not_new_garbage(index: int) -> None:
    previous, current = frame(index, 'prev'), frame(index, 'curr')
    assert incoming_ojama(previous, current, '2P')
    assert not incoming_ojama(previous, current, '2P', reject_static=True)


def test_flash_is_not_upper_or_lower_next_motion() -> None:
    assert not verified_next_motion(frame(4, 'prev'), frame(4, 'curr'), '1P', include_upper=True)

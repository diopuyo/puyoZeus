"""両方のNEXT欄を必要とする位置合わせを、作図した枠だけで検査する。"""
import cv2
import numpy as np
import pytest

from src.phase_j.live_scene_alignment import MIRROR_X, SIZE, SceneAlignment

FPS = 30
TRAY = np.array(((704, 142), (715, 142), (784, 159), (795, 169),
                 (795, 256), (834, 275), (837, 285), (837, 418),
                 (832, 429), (772, 413), (754, 405), (754, 330),
                 (704, 308)), np.int32)


def screen() -> np.ndarray:
    image = np.full((SIZE[1], SIZE[0], 3), 25, np.uint8)
    for side in (0, 1):
        tray = TRAY.copy()
        if side:
            tray[:, 0] = MIRROR_X - tray[:, 0]
        cv2.polylines(image, [tray], True, (247, 247, 247), 11)
        cv2.fillPoly(image, [tray], (172, 88, 29) if not side else (52, 61, 161))
    return image


@pytest.mark.parametrize("s,x,y", [(1., 36, -20), (1., 1, 2), (.94, 58, 33), (1.08, -78, -42)])
def test_camera_move_and_return(s: float, x: int, y: int) -> None:
    guard = SceneAlignment()
    native = screen()
    assert guard.normalize(native, 0.) is native
    warped = cv2.warpAffine(native, np.array(((s, 0, x), (0, s, y))), SIZE)
    assert guard.normalize(warped, 1.) is not None
    landmarks = np.array(((355, 890), (1573, 955)))
    expected = landmarks * s + (x, y)
    actual = landmarks * guard.transform[0] + guard.transform[1:]
    assert np.max(abs(actual - expected)) < 1.
    assert guard.normalize(native, 2.) is native


@pytest.mark.parametrize("side", [0, 1, None])
def test_loss_blocks_first_frame_and_recovers(side: int | None) -> None:
    guard = SceneAlignment()
    native = screen()
    assert guard.normalize(native, 0.) is native
    hidden = native.copy()
    if side is None:
        hidden[:] = 0
    else:
        half = SIZE[0] // 2
        hidden[:, side * half:(side + 1) * half] = 0
    assert guard.normalize(hidden, 1 / FPS) is None
    if side is not None:
        assert guard.visible[1 - side] and not guard.visible[side]
    assert guard.normalize(hidden, 2 / FPS) is None
    assert guard.normalize(native, 3 / FPS) is native


def test_halves_must_share_geometry() -> None:
    guard = SceneAlignment()
    native = screen()
    assert guard.normalize(native, 0.) is native
    mixed = native.copy()
    half = SIZE[0] // 2
    mixed[:, :half] = np.roll(mixed[:, :half], 36, axis=1)
    assert guard.normalize(mixed, 1.) is None


def test_lazy_device_pixels() -> None:
    from src.phase_j.live_color_roi import RegionCorrectedImage

    native = screen()
    guard = SceneAlignment()
    first = RegionCorrectedImage(native)
    assert guard.normalize(first, 0.) is first
    moved = RegionCorrectedImage(np.roll(native, 24, axis=1))
    assert guard.normalize(moved, 1.) is not None

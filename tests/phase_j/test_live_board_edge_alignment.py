"""上辺を使わず、両盤の連続した左右縁と底辺で位置を再取得する。"""
import cv2
import numpy as np
import pytest

from src.phase_j.live_board_edge_alignment import BoardEdgeAlignment, SEED_FRAMES, SIZE


def screen() -> np.ndarray:
    image = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    for left in (258, 1234):
        cv2.rectangle(image, (left, 160), (left + 424, 883), (225, 225, 225), -1)
        cv2.rectangle(image, (left + 12, 160), (left + 412, 877), (30, 80, 55), -1)
        tint = (184, 151, 50) if left < 960 else (56, 84, 177)
        cv2.rectangle(image, (left + 12, 883), (left + 412, 920), tint, -1)
    return image


def establish(guard: BoardEdgeAlignment, original: np.ndarray) -> None:
    for tick in range(SEED_FRAMES-1):
        assert guard.normalize(original, tick/30) is None
    assert guard.normalize(original, (SEED_FRAMES-1)/30) is original


@pytest.mark.parametrize("scale,x,y", [(1., -32, 20), (1., 1, 2), (.94, 58, 32), (1.1, -96, -54)])
def test_recover_without_top(scale: float, x: int, y: int) -> None:
    guard = BoardEdgeAlignment()
    original = screen()
    establish(guard, original)
    image = cv2.warpAffine(original, np.array(((scale, 0, x), (0, scale, y))), SIZE)
    image[:280] = 0
    assert guard.normalize(image, 1.) is not None
    xy = np.array(((355, 890), (1573, 955)))
    estimated = guard.transform[0] * xy + guard.transform[1:]
    assert np.max(abs(estimated - (scale * xy + (x, y)))) < 1.


@pytest.mark.parametrize("missing", ["left", "right", "floor", "screen"])
def test_missing_border_holds(missing: str) -> None:
    guard = BoardEdgeAlignment()
    original = screen()
    establish(guard, original)
    changed = original.copy()
    if missing == "left":
        changed[:, :960] = 0
    elif missing == "right":
        changed[:, 960:] = 0
    elif missing == "floor":
        changed[850:] = changed[849]
    else:
        changed[:] = 0
    assert guard.normalize(changed, 1.) is None
    assert guard.normalize(original, 2.) is original


@pytest.mark.parametrize("flag,expected", [(None,None), ("PUYO_LIVE_SCENE_ALIGNMENT","SceneAlignment"),
                                           ("PUYO_LIVE_BOARD_EDGE_ALIGNMENT","BoardEdgeAlignment")])
def test_device_selects_only_requested_detector(monkeypatch: pytest.MonkeyPatch, flag: str | None,
                                                expected: str | None) -> None:
    from src.phase_j.live_device import DeviceConfig, DirectShowSource

    monkeypatch.delenv("PUYO_LIVE_SCENE_ALIGNMENT", raising=False)
    monkeypatch.delenv("PUYO_LIVE_BOARD_EDGE_ALIGNMENT", raising=False)
    if flag:
        monkeypatch.setenv(flag, "1")
    source = DirectShowSource(DeviceConfig("test", 0), 1., lambda: None)
    detector = source._scene_alignment
    detector = (detector.next or detector.edge) if detector is not None else None
    assert (type(detector).__name__ if detector is not None else None) == expected


def test_lazy_device_pixels() -> None:
    from src.phase_j.live_color_roi import RegionCorrectedImage

    native = screen()
    guard = BoardEdgeAlignment()
    first = RegionCorrectedImage(native)
    establish(guard, first)
    moved = RegionCorrectedImage(np.roll(native, 24, axis=1))
    assert guard.normalize(moved, 1.) is not None


def test_unstable_first_board_is_not_the_reference() -> None:
    guard = BoardEdgeAlignment()
    native = screen()
    shake = native.copy()
    shake[:, :960] = np.roll(shake[:, :960], 5, axis=1)
    assert guard.normalize(shake, -1.) is None
    establish(guard, native)


def test_next_uses_board_when_both_next_trays_are_hidden() -> None:
    from src.phase_j.live_scene_tracking import SceneTracking

    native = screen()
    moved = np.roll(native, 24, axis=1)
    for use_edge in (False, True):
        guard = SceneTracking(True, use_edge)
        guard.establish(native)
        for tick in range(SEED_FRAMES):
            assert guard.normalize(native, tick / 30) is native
        for tick in range(3):
            result = guard.normalize(moved, 1.+tick/30)
        assert (result is not None) == use_edge
        if use_edge:
            assert abs(guard.transform[1] - 24) < 0.5

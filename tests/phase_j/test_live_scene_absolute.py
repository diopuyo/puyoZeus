"""入力開始時の位置確認と、その後の相対追跡のつなぎ目を確かめる。"""
import cv2
import numpy as np
import pytest

from src.phase_j import live_scene_absolute as absolute
from src.phase_j import live_scene_profile
from src.phase_j.live_color_roi import RegionCorrectedImage
from src.phase_j.live_device import DirectShowSource
from src.phase_j.live_scene_alignment import IDENTITY, SIZE
from src.phase_j.live_scene_tracking import SceneTracking
from tests.phase_j.test_live_scene_alignment import screen


_DX = 5
_DY = -2
_POSE = np.array((1., _DX, _DY))
_NEXT_POSE = np.array((1., _DX + 2, _DY))
_SCALED_POSE = np.array((1.005, -4.8, -2.7))
_REFINED_POSE = np.array((1.005, -4.7, -2.7))
_STEP = 1 / 30
_FRAME = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
_FRAME[253:258, 300:320] = (23, 87, 105)
_CORNERS = np.array(((282, 160), (1642, 160), (282, 880), (1642, 880)))
_MAX_ERROR_PX = .5
_TRANSLATIONS = ((2, 0), (0, 2), (5, 0), (0, 5), (-5, -5), (10, 0), (0, 10), (-16, 0), (-16, -17))
_SCALES = (.990, .995, .998, 1.002, 1.005, 1.0085, 1.010)
_OBS = ((1.0085, -16, 1), (1.0085, -15, -17))
_OUTSIDE = [(scale, dx, dy) for scale in (.95, 1.05) for dx in (-40, 40) for dy in (-40, 40)]
_CASES = [(1., x, y) for x, y in _TRANSLATIONS] + [(s, 0, 0) for s in _SCALES] + list(_OBS) + _OUTSIDE


def _no_probe(_: np.ndarray) -> bool:
    pytest.fail('元の座標のままなので補正画像の検証は不要')


def _passes(_: np.ndarray) -> bool:
    return True


def test_identity_preserves_object_and_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(absolute, 'measure', lambda _: IDENTITY)
    tracker = absolute.SceneAbsolute()
    actual, adopted = tracker.observe(_FRAME, 0., True, True, _no_probe)
    assert actual is _FRAME
    assert not adopted
    assert tracker.settled
    assert tracker.confirmed_at is None
    assert absolute.rewind(_FRAME, tracker.transform) is _FRAME


def test_integer_translation_needs_two_verified_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(absolute, 'measure', lambda _: _POSE + (0., .06, -.05))
    matrix = np.array(((1, 0, _DX), (0, 1, _DY)), np.float64)
    shifted = cv2.warpAffine(_FRAME, matrix, SIZE)
    tracker = absolute.SceneAbsolute()
    actual, adopted = tracker.observe(shifted, 0., True, False, _passes)
    assert actual is shifted
    assert not adopted
    np.testing.assert_array_equal(tracker.preview, _FRAME)
    actual, adopted = tracker.observe(shifted, _STEP, True, False, _passes)
    assert adopted
    assert tracker.confirmed_at == _STEP
    assert tracker.preview is None
    np.testing.assert_array_equal(tracker.transform, _POSE)
    np.testing.assert_array_equal(actual, _FRAME)


def test_screen_failure_clears_votes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(absolute, 'measure', lambda _: _POSE)
    tracker = absolute.SceneAbsolute()
    for index, verify in enumerate((_passes, lambda _: False, _passes)):
        image, adopted = tracker.observe(_FRAME, index * _STEP, True, False, verify)
        assert image is _FRAME
        assert not adopted
    assert tracker.confirmed_at is None
    assert tracker.observe(_FRAME, 3 * _STEP, True, False, _passes)[1]


def test_candidate_change_and_capture_loss_clear_votes(monkeypatch: pytest.MonkeyPatch) -> None:
    poses = iter((_POSE, _NEXT_POSE, _NEXT_POSE, _NEXT_POSE))
    monkeypatch.setattr(absolute, 'measure', lambda _: next(poses))
    tracker = absolute.SceneAbsolute()
    for index, ready in enumerate((True, True, False, True)):
        assert not tracker.observe(_FRAME, index * _STEP, ready, False, _passes)[1]
    assert tracker.observe(_FRAME, 4 * _STEP, True, False, _passes)[1]


@pytest.mark.parametrize('color', [0, 95, 255])
def test_flat_non_game_images_do_not_produce_pose(color: int) -> None:
    image = np.full_like(_FRAME, color)
    assert absolute.measure(image) is None
    original, adopted = absolute.SceneAbsolute().observe(image, 0., True, False, _no_probe)
    assert original is image
    assert not adopted


def test_borderless_image_with_stationary_overlay_does_not_produce_pose() -> None:
    image = np.zeros_like(_FRAME)
    cv2.rectangle(image, (664, 106), (968, 201), (255, 255, 255), 10)
    cv2.rectangle(image, (18, 827), (297, 989), (255, 255, 255), 6)
    assert absolute.measure(image) is None


def test_format_change_resets_absolute_and_relative_tracking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(absolute, 'measure', lambda _: _POSE)
    tracking = SceneTracking(True, False, use_absolute=True)
    assert tracking.absolute is not None
    tracking.absolute.observe(_FRAME, 0., True, False, _passes)
    tracking.absolute.observe(_FRAME, _STEP, True, False, _passes)
    restarted = tracking.for_new_format()
    assert restarted.next is not None and restarted.edge is None
    assert restarted.absolute is not None and restarted.absolute.confirmed_at is None
    np.testing.assert_array_equal(restarted.absolute.transform, IDENTITY)


def test_restored_pixels_go_through_color_correction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(absolute, 'measure', lambda _: _POSE)
    source = DirectShowSource.__new__(DirectShowSource)
    source._scene_alignment = SceneTracking(True, False, use_absolute=True)
    source._absolute_verifier = _passes
    source._correct_frame = RegionCorrectedImage
    matrix = np.array(((1, 0, _DX), (0, 1, _DY)), np.float64)
    shifted = cv2.warpAffine(_FRAME, matrix, SIZE)
    source._absolute_raw = shifted
    entrance = RegionCorrectedImage(shifted)
    restored, preview, _ = source._absolute_image(entrance, 0., SIZE, True, False)
    assert restored is entrance
    np.testing.assert_array_equal(preview.raw, _FRAME)
    restored, preview, _ = source._absolute_image(entrance, _STEP, SIZE, True, False)
    assert preview is None
    np.testing.assert_array_equal(restored.raw, _FRAME)
    np.testing.assert_array_equal(np.asarray(restored), np.asarray(RegionCorrectedImage(_FRAME)))


@pytest.mark.parametrize('allow_refinement,accept_refinement', ((True, True), (True, False), (False, True)))
def test_scaled_pose_is_refined_once_before_reference(monkeypatch: pytest.MonkeyPatch,
                                                      allow_refinement: bool, accept_refinement: bool) -> None:
    estimates = iter((_SCALED_POSE, _SCALED_POSE, *([_REFINED_POSE] * 11)))
    decisions = iter((True, True, accept_refinement))
    monkeypatch.setattr(absolute, 'measure', lambda _: _SCALED_POSE)
    monkeypatch.setattr(absolute, '_precise_pose', lambda *_: next(estimates))
    scene = absolute.SceneAbsolute()
    refinements = []
    last = absolute._REFINEMENT_LAST_FRAME
    for index in range(last + 2):
        _, applied = scene.observe(_FRAME, index * _STEP, True, False, lambda _: next(decisions),
                                   before_reference=allow_refinement or index < 2)
        if applied:
            refinements.append(index)
    should_update = allow_refinement and accept_refinement
    assert refinements == ([1, last] if should_update else [1])
    np.testing.assert_array_equal(scene.transform, _REFINED_POSE if should_update else _SCALED_POSE)


def test_scaled_screen_check_uses_the_recognition_pixels() -> None:
    source = DirectShowSource.__new__(DirectShowSource)
    source._scene_unconfirmed = False
    corrected = absolute.rewind(_FRAME, _SCALED_POSE)
    verification = source._screen_check_image(None, corrected, corrected, (True, True), True)
    assert verification is corrected


def test_settled_identity_skips_observation_and_releases_raw_input(monkeypatch: pytest.MonkeyPatch) -> None:
    source = DirectShowSource.__new__(DirectShowSource)
    source._scene_alignment = SceneTracking(True, False, use_absolute=True)
    source._absolute_raw = _FRAME
    scene = source._scene_alignment.absolute
    scene.settled = True
    monkeypatch.setattr(scene, 'observe', lambda *args, **kwargs: pytest.fail('恒等確認後の位置推定'))
    corrected = RegionCorrectedImage(_FRAME)
    accepted, preview, recheck = source._absolute_image(corrected, 0., SIZE, True, True)
    assert accepted is corrected
    assert preview is None and not recheck and source._absolute_raw is None


def test_centered_zoom_requires_center_and_profile_agreement() -> None:
    scale = .99732
    anchor = (scale - 1.) * live_scene_profile._SCALE_UNITS
    shift = live_scene_profile._CENTER_SHIFT_LIMIT / 2
    evaluation_error = .002

    def cost(values: np.ndarray) -> float:
        return evaluation_error + (values[0] - anchor) ** 2

    centered = live_scene_profile._centered_pose(np.array((anchor, shift, -shift)), evaluation_error, cost)
    np.testing.assert_array_equal(centered, np.r_[scale, (1. - scale) * live_scene_profile._CENTER])
    moved = np.array((anchor, 4 * shift, -shift))
    assert live_scene_profile._centered_pose(moved, evaluation_error, cost) is None
    nearby = np.array((anchor, -shift, shift))
    high_error = live_scene_profile._ACCEPTABLE_ERROR * 2
    assert live_scene_profile._centered_pose(nearby, evaluation_error, lambda _: high_error) is None


def test_integer_shift_keeps_a_scale_supported_by_the_profile() -> None:
    scale, estimate = 1.01, 1.009992
    anchor = (estimate - 1.) * live_scene_profile._SCALE_UNITS
    shift = np.array((-15., -17.))
    error = .002

    def cost(params: np.ndarray) -> float:
        np.testing.assert_array_equal(params[1:], shift)
        return error + (params[0] - anchor) ** 2

    offset = live_scene_profile._CENTER_SHIFT_LIMIT * .75
    params = np.r_[anchor, shift + np.array((offset, -offset))]
    fixed = live_scene_profile._centered_pose(params, error, cost)
    np.testing.assert_array_equal(fixed, np.r_[scale, (1. - scale) * live_scene_profile._CENTER + shift])


@pytest.mark.parametrize('scale, x, y', _CASES)
def test_drawn_scene_recovers_known_transform(scale: float, x: int, y: int) -> None:
    original = screen()
    native = absolute.measure(original)
    assert native is not None and not absolute.needs_correction(native)
    forward = cv2.getRotationMatrix2D(tuple(side / 2 for side in SIZE), 0., scale)
    forward[:, 2] += (x, y)
    pose = absolute.measure(cv2.warpAffine(original, forward, SIZE))
    assert pose is not None
    # 作図の縁と実画面の縁の差を除いたうえで、加えた変換の誤差を測る。
    estimated_scale = pose[0] / native[0]
    estimated_shift = pose[1:] - estimated_scale * native[1:]
    error = _CORNERS * (estimated_scale - scale) + estimated_shift - forward[:, 2]
    assert np.linalg.norm(error, axis=1).max() <= _MAX_ERROR_PX

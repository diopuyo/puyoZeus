import cv2
import numpy as np
import pytest
from types import SimpleNamespace
from unittest.mock import Mock

from src.phase_j.live_scene_tracking import IDENTITY, NEAR_POSE_CONFIRM_FRAMES, SceneTracking, SIZE

def _screen() -> np.ndarray:
    image = np.full((SIZE[1], SIZE[0], 3), 40, np.uint8)
    for x in (271,671,1247,1647):
        cv2.line(image,(x,200),(x,900),(230,230,230),4)
    return image

@pytest.mark.parametrize("flags", [(True,False),(False,True),(True,True)])
def test_wait_for_device_and_preserve_native(flags: tuple[bool,bool]) -> None:
    guard = SceneTracking(*flags)
    native = _screen()
    blank = np.zeros_like(native)
    assert guard.normalize(blank,0) is blank
    assert not guard.reference
    guard.establish(native)
    assert guard.normalize(native,1) is native
    assert guard.normalize(blank,2) is None
    assert guard.normalize(native,3) is native

def test_native_requires_both_boards() -> None:
    guard = SceneTracking(True,True)
    native = _screen()
    guard.establish(native)
    half = native.copy()
    half[:,:960] = 0
    assert guard.normalize(half,1) is None


@pytest.mark.parametrize('hidden',[0,1])
def test_confirmed_side_survives_other_half_disappearing(monkeypatch,hidden: int) -> None:
    monkeypatch.setenv('PUYO_LIVE_SCENE_SIDE_PUBLICATION','1')
    tracking=SceneTracking(True,True)
    native=_screen()
    tracking.establish(native)
    tracking.ocr_offsets={'1P':(-1,-1),'2P':(-1,-1)}
    half=native.copy()
    half[:,hidden*960:(hidden+1)*960]=0
    assert tracking.normalize(half,1.) is half
    assert tracking.visible==(hidden!=0,hidden!=1)
    assert not tracking.native_screen_fallback
    assert tracking.normalize(np.zeros_like(native),2.) is None
    assert tracking.visible==(False,False)
    assert tracking.normalize(native,3.) is native
    assert tracking.visible==(True,True)


def test_pose_with_disagreeing_corners_keeps_original() -> None:
    tracking=SceneTracking(True,True)
    uncertain=np.array((.99924,.79,.19))
    for _ in range(NEAR_POSE_CONFIRM_FRAMES):
        assert np.array_equal(tracking._confirmed_fit(uncertain), IDENTITY)
    translated=np.array((1.,1.,2.))
    for _ in range(NEAR_POSE_CONFIRM_FRAMES):
        fit=tracking._confirmed_fit(translated)
    assert np.array_equal(fit, translated)


def test_near_pose_uses_original_until_estimates_agree_consecutively(monkeypatch: pytest.MonkeyPatch) -> None:
    tracking = SceneTracking(True, False)
    detector = tracking.next
    assert detector is not None
    image = _screen()
    tracking.establish(image)
    first = np.array((.99389, 4.729, 2.353))
    second = np.array((.99527, 3.665, 1.834))
    drift = np.array((1., 0., 1.))
    stable = [drift] * NEAR_POSE_CONFIRM_FRAMES
    estimates = iter([first, second] * NEAR_POSE_CONFIRM_FRAMES + stable + [first])
    detector.visible = (True, True)
    monkeypatch.setattr(tracking, '_native_sides', lambda raw: (False, False))
    monkeypatch.setattr(tracking, '_stationary_side', lambda raw, side: False)
    monkeypatch.setattr(detector, 'normalize', lambda raw, now: raw)
    monkeypatch.setattr(tracking, '_refine', lambda raw, pose: next(estimates))

    confirmation_tick = 3 * NEAR_POSE_CONFIRM_FRAMES - 1
    for tick in range(confirmation_tick):
        assert tracking.normalize(image, tick / 30) is image
        assert np.array_equal(tracking.transform, IDENTITY)
        assert not tracking.changed
    assert tracking.normalize(image, confirmation_tick / 30) is not image
    assert np.array_equal(tracking.transform, drift)
    assert tracking.normalize(image, (confirmation_tick + 1) / 30) is image
    assert np.array_equal(tracking.transform, IDENTITY)


def test_near_confirmation_restarts_after_unavailable_input(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.phase_j.live_device import DirectShowSource

    tracking = SceneTracking(True, False)
    detector = tracking.next
    assert detector is not None
    image = _screen()
    tracking.establish(image)
    monkeypatch.setattr(tracking, '_native_sides', lambda raw: (False, False))
    monkeypatch.setattr(tracking, '_stationary_side', lambda raw, side: False)
    monkeypatch.setattr(detector, 'normalize', lambda raw, now: raw)
    monkeypatch.setattr(tracking, '_refine', lambda raw, pose: np.array((1., 0., 1.)))
    source = DirectShowSource.__new__(DirectShowSource)
    source._scene_alignment = tracking

    for tick in range(NEAR_POSE_CONFIRM_FRAMES - 1):
        assert source._align_input(image, tick / 30, True)[0] is image
    source._align_input(None, (NEAR_POSE_CONFIRM_FRAMES - 1) / 30, False)
    assert source._align_input(image, NEAR_POSE_CONFIRM_FRAMES / 30, True)[0] is image
    assert np.array_equal(tracking.transform, IDENTITY)

def test_brightness_change_keeps_native_coordinates() -> None:
    rng = np.random.default_rng(10)
    image = rng.integers(40, 170, (SIZE[1], SIZE[0], 3), dtype=np.uint8)
    guard = SceneTracking(True, True)
    guard.establish(image)
    brighter = image + 35
    assert guard.normalize(brighter, 1.) is brighter
    assert guard.visible == (True, True)
    assert not guard.changed


@pytest.mark.parametrize(('matched', 'verified', 'current_ok', 'expected'), [
    ((False, False), True, True, (True, True)),
    ((True, False), True, False, (True, True)),
    ((False, True), True, False, (True, True)),
    ((True, False), False, False, (True, False)),
    ((False, True), False, False, (False, True)),
    ((False, False), True, False, (False, False)),
])
def test_native_unmatched_side_uses_screen_verification(
    monkeypatch: pytest.MonkeyPatch, matched: tuple[bool, bool], verified: bool,
    current_ok: bool, expected: tuple[bool, bool],
) -> None:
    from src.phase_j.live_device import DirectShowSource
    from src.phase_j.live_scene_alignment import IDENTITY

    monkeypatch.setenv('PUYO_LIVE_SCENE_SIDE_PUBLICATION', '1')
    source = DirectShowSource.__new__(DirectShowSource)
    tracking = SceneTracking(False, False)
    source._scene_alignment = tracking
    image = _screen()
    tracking.establish(image)
    tracking.ocr_offsets = {'1P': (0, 0), '2P': (0, 0)}
    monkeypatch.setattr(tracking, '_native_sides', lambda raw: matched)
    monkeypatch.setattr(tracking, '_stationary_side', lambda raw, side: False)

    aligned, visible, fallback = source._align_input(image, 1., True)
    assert aligned is image and fallback
    assert visible == matched
    assert np.array_equal(tracking.transform, IDENTITY)
    screen = SimpleNamespace(check_current=lambda frame, captured, size: current_ok)
    publish, sides = source._publication_sides(
        visible, any(visible), fallback, verified, screen, aligned, 1., SIZE)
    assert (publish, sides) == (any(expected), expected)
    if publish:
        assert not source._scene_unconfirmed


def test_motion_pending_does_not_use_native_screen(monkeypatch: pytest.MonkeyPatch) -> None:
    tracking = SceneTracking(True, False)
    assert tracking.next is not None
    image = _screen()
    tracking.establish(image)
    monkeypatch.setattr(tracking, '_native_sides', lambda raw: (False, False))
    monkeypatch.setattr(tracking, '_stationary_side', lambda raw, side: False)
    monkeypatch.setattr(tracking.next, 'normalize', lambda raw, now: raw)
    monkeypatch.setattr(tracking, '_refine', lambda raw, fit: np.array((1., 24., 18.)))
    assert tracking.normalize(image, 1.) is None
    assert not tracking.native_screen_fallback


def test_scene_wait_preserves_epoch_and_recognition_state() -> None:
    from types import SimpleNamespace
    from src.phase_j.live_device_session import DeviceSession

    session = DeviceSession.__new__(DeviceSession)
    session.source = SimpleNamespace(active_source=SimpleNamespace(_scene_unconfirmed=True))
    session.epoch = 7
    session.publishing_ready = True
    session.warmup = None
    states = []
    session.emit = states.append
    session.hold('verifying')
    assert session.epoch == 7
    assert not session.publishing_ready
    assert states == [dict(phase='verifying', progress=0)]

def test_only_verified_geometry_can_preserve_game_on_screen_hold() -> None:
    from types import SimpleNamespace
    from src.phase_j.live_device_session import DeviceSession

    session = DeviceSession.__new__(DeviceSession)
    tracking = SimpleNamespace(reference=[True], visible=(True, True))
    session.source = SimpleNamespace(active_source=SimpleNamespace(_scene_alignment=tracking))
    session._input_diagnostics = {'transport_ready': True}
    assert session._same_scene_hold('no_puyo_screen')
    assert not session._same_scene_hold('frozen')
    tracking.visible = (True, False)
    assert not session._same_scene_hold('no_puyo_screen')
    tracking.visible = (True, True)
    session._input_diagnostics['transport_ready'] = False
    assert not session._same_scene_hold('no_puyo_screen')

@pytest.mark.parametrize(('enabled', 'source_key', 'ready', 'kept'), [
    (True, 'match', True, True),
    (False, 'match', True, False),
    (True, 'other', True, False),
    (True, 'match', False, False),
])
def test_active_match_survives_screen_recheck_in_same_scene(
        enabled: bool, source_key: str, ready: bool, kept: bool) -> None:
    from src.phase_j.live_device_session import DeviceSession
    from src.phase_j.live_verify_split import SoftHoldTimer

    session = DeviceSession.__new__(DeviceSession)
    session.pipe = SimpleNamespace(reset=Mock())
    tracking = SimpleNamespace(reference=(True,), visible=(True, True))
    verifier = SimpleNamespace(_scene_guard=enabled, source_key=source_key)
    session.source = SimpleNamespace(active_source=SimpleNamespace(
        _scene_alignment=tracking, screen_verifier=verifier,
        input_diagnostics=dict(transport_ready=ready, failure_kind='input')))
    session._match_scene_key = 'match'
    session._soft_enabled = session._in_match = session.publishing_ready = True
    session._held = session._calibration_invalid = False
    session._result_animation = session.file_score_continuity = None
    session._input_diagnostics = {}
    session._soft_hold = SoftHoldTimer(clock=lambda: 64.233333)
    session.warmup = SimpleNamespace(
        ready=True, progress=1, device=SimpleNamespace(fast_first_judgment=True),
        status=lambda phase: dict(phase=phase))
    session.emit = Mock()
    session.epoch = 1

    session.hold('no_puyo_screen')

    assert not session.publishing_ready
    assert session.epoch == (1 if kept else 2)
    assert session.pipe.reset.call_count == (0 if kept else 1)
    if kept:
        session._soft_hold.since = 0.
        session.hold('no_puyo_screen')
        assert session.epoch == 2
        session.pipe.reset.assert_called_once()


@pytest.mark.parametrize(('visible', 'unconfirmed', 'in_match', 'kept'), [
    ((False, False), True, True, True),     # カットインで両盤の位置が未確定のコマ → 保つ
    ((True, False), True, True, True),
    ((False, False), False, True, False),   # 未確定でもなく両盤も見えない → 従来どおり捨てる
    ((True, False), False, True, False),
    ((False, False), True, False, False),   # 試合の外 (終了後の暗転など) → 従来どおり捨てる
])
def test_active_match_survives_cut_in_frame_with_unconfirmed_scene(
        visible: tuple[bool, bool], unconfirmed: bool, in_match: bool, kept: bool) -> None:
    from src.phase_j.live_device_session import DeviceSession
    from src.phase_j.live_verify_split import SoftHoldTimer

    session = DeviceSession.__new__(DeviceSession)
    session.pipe = SimpleNamespace(reset=Mock())
    tracking = SimpleNamespace(reference=(True,), visible=visible)
    verifier = SimpleNamespace(_scene_guard=True, source_key='match')
    session.source = SimpleNamespace(active_source=SimpleNamespace(
        _scene_alignment=tracking, screen_verifier=verifier, _scene_unconfirmed=unconfirmed,
        input_diagnostics=dict(transport_ready=True, failure_kind='input')))
    session._match_scene_key = 'match'
    session._soft_enabled = session.publishing_ready = True
    session._in_match = in_match
    session._held = session._calibration_invalid = False
    session._result_animation = session.file_score_continuity = None
    session._input_diagnostics = {}
    session._soft_hold = SoftHoldTimer(clock=lambda: 60.767)
    session.warmup = SimpleNamespace(
        ready=True, progress=1, device=SimpleNamespace(fast_first_judgment=True),
        status=lambda phase: dict(phase=phase))
    session.emit = Mock()
    session.epoch = 1

    session.hold('no_puyo_screen')

    assert not session.publishing_ready
    assert session.epoch == (1 if kept else 2)
    assert session.pipe.reset.call_count == (0 if kept else 1)


def test_failed_native_verification_reaches_end_animation_during_scene_wait() -> None:
    from types import SimpleNamespace
    from src.phase_j.live_device import DirectShowSource

    calls = []
    source = DirectShowSource.__new__(DirectShowSource)
    source._scene_unconfirmed = True
    source._feedback_result = lambda stamp: True
    source._feedback_hold = lambda: False
    source._input_guard = SimpleNamespace(display=False)
    source._result_animation_enabled = True
    source.on_match_end_hold = lambda *args: None
    source._feed_match_end_hold = lambda *args: calls.append('end')
    source._screen_hold = lambda *args: calls.append('screen')
    assert source._hold_input(False, True, object(), 1., None, 0, None)
    assert calls == ['end', 'screen']
    assert source.result_animation_sample is None


@pytest.mark.parametrize('enabled', [False, True])
def test_long_scene_loss_releases_old_geometry(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    from src.phase_j.live_device import DeviceConfig, DirectShowSource, VERIFY_PERIOD_SEC
    from src.phase_j.live_input_guard import FrameContinuity
    from src.phase_j.live_verify_split import SOFT_HOLD_MAX_SEC

    flag = 'PUYO_LIVE_REBASE_SCENE_AFTER_LOSS'
    monkeypatch.setenv(flag, str(int(enabled)))
    monkeypatch.setenv('PUYO_LIVE_SCENE_ALIGNMENT', '1')
    monkeypatch.setenv('PUYO_LIVE_BOARD_EDGE_ALIGNMENT', '1')
    source = DirectShowSource(DeviceConfig('test capture', 0), SOFT_HOLD_MAX_SEC, lambda: None)
    continuity = FrameContinuity(VERIFY_PERIOD_SEC)
    monkeypatch.setattr(source, '_screen_hold', lambda *_: None)
    tracker = source._scene_alignment
    assert tracker is not None
    tracker.establish(_screen())
    tracker.ocr_offsets = {'1P': (1, 0), '2P': (0, 1)}

    def observe(now: float, publishable: bool = False, transport_ready: bool = True) -> None:
        source._hold_input(publishable, transport_ready, None, now, continuity, 0, None)

    limit = SOFT_HOLD_MAX_SEC
    observe(0.)
    observe(limit - .1)
    observe(limit, transport_ready=False)
    observe(2 * limit)
    observe(3 * limit - .1)
    observe(3 * limit, publishable=True)
    assert source._scene_alignment is tracker

    observe(4 * limit)
    observe(5 * limit)
    rearmed = source._scene_alignment
    if enabled:
        assert rearmed is not tracker
        assert rearmed is not None and rearmed.next is not None and rearmed.edge is not None
        assert not rearmed.reference and not rearmed.ocr_offsets
    else:
        assert rearmed is tracker

from types import SimpleNamespace

import numpy as np
import pytest

from src.b3_realtime import StreamingGameState
from src.phase_j.live_b3 import _restore_game_boundary
from src.phase_j.live_hold_continuity import GRACE_SEC, HoldScreenVerifier

SCENE_FLAG = 'PUYO_LIVE_CONFIRM_CONTINUITY_CHANGE'
ONE_SIDE_FLAG = 'PUYO_LIVE_CONFIRM_CONTINUITY_ONE_SIDE'
CORNER_CROP = 230
TOP_CROP = 150
PATTERN_WIDTH = 16
PLAY_BRIGHTNESS = 70
EFFECT_BRIGHTNESS = 125
CORNER_DARK, CORNER_LIGHT = 32, 200


def test_score_flags_do_not_enable_continuity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('PUYO_LIVE_HOLD_CONTINUITY', raising=False)
    source = SimpleNamespace(entry_score_alignment=object())
    owner = SimpleNamespace(_match_score_alignment=object(), _b3_capture=SimpleNamespace(live_boundary=False))
    _restore_game_boundary(SimpleNamespace(source=SimpleNamespace(active_source=source)), owner, None)
    assert not owner._b3_capture.live_boundary


def test_only_confirmed_same_layout_can_continue() -> None:
    from src.image_reader import DEFAULT_P1_REGION, DEFAULT_P2_REGION

    class Gate:
        regions = (DEFAULT_P1_REGION, DEFAULT_P2_REGION)
        passed = False

        def __call__(self, image: np.ndarray) -> bool:
            return self.passed

    gate = Gate()
    check = HoldScreenVerifier(gate, False)
    screen = np.full((1080, 1920, 3), 150, dtype=np.uint8)
    assert not check.verify(screen, 0, screen.shape, 0)
    gate.passed = True
    assert check.verify(screen, 1, screen.shape, 0)
    gate.passed = False
    assert check.verify(screen, 2, screen.shape, 0)
    key = check.source_key
    assert not check.verify(np.zeros_like(screen), 3, screen.shape, 0)
    assert key == check.source_key
    assert not check.verify(np.zeros_like(screen), 7, screen.shape, 0)
    assert key != check.source_key
    assert not check.verify(screen, 8, screen.shape, 0)


def _corner_pattern(inverted: bool) -> np.ndarray:
    phase = np.arange(CORNER_CROP) // PATTERN_WIDTH % 2
    if inverted:
        phase = 1 - phase
    return np.where(phase, CORNER_LIGHT, CORNER_DARK)


def _scene_with_board_effect(brightness: int, *, textured: bool, inverted: bool = False,
                             lower_inverted: bool | None = None) -> np.ndarray:
    screen = np.full((1080, 1920, 3), brightness, dtype=np.uint8)
    corner = _corner_pattern(inverted) if textured else np.zeros(CORNER_CROP)
    screen[:TOP_CROP, :CORNER_CROP] = corner[:, None]
    screen[:TOP_CROP, -CORNER_CROP:] = corner[:, None]
    if lower_inverted is not None:
        lower = _corner_pattern(lower_inverted)
        screen[-TOP_CROP:, :CORNER_CROP] = lower[:, None]
        screen[-TOP_CROP:, -CORNER_CROP:] = lower[:, None]
    return screen


@pytest.mark.parametrize(('confirm', 'one_side', 'visible', 'same_center', 'generation', 'changes'), [
    ('1', '1', (0,), True, 0, False),
    ('1', '1', (1,), True, 0, False),
    ('1', '0', (0,), True, 0, True),
    ('0', '1', (0,), True, 0, True),
    ('1', '1', (0,), False, 0, True),
    ('1', '1', (0,), True, 1, True),
    ('1', '1', (0, 1), False, 0, False),
])
def test_one_side_guard_requires_the_center_to_match(
        monkeypatch: pytest.MonkeyPatch, confirm: str, one_side: str, visible: tuple[int, ...],
        same_center: bool, generation: int, changes: bool) -> None:
    from src.image_reader import DEFAULT_P1_REGION, DEFAULT_P2_REGION

    class Gate:
        regions = (DEFAULT_P1_REGION, DEFAULT_P2_REGION)

        def __call__(self, _: np.ndarray) -> bool:
            return True

    monkeypatch.setenv(SCENE_FLAG, confirm)
    monkeypatch.setenv(ONE_SIDE_FLAG, one_side)
    first = _scene_with_board_effect(PLAY_BRIGHTNESS, textured=True, lower_inverted=False)
    second = _scene_with_board_effect(EFFECT_BRIGHTNESS, textured=True, inverted=True, lower_inverted=True)
    left, right = Gate.regions
    bottom = max(r.y + r.height for r in Gate.regions)
    between = slice(left.x + left.width, right.x)
    width = between.stop - between.start
    first[bottom:, between] = np.resize(_corner_pattern(False), width)[:, None]
    second[bottom:, between] = np.resize(_corner_pattern(not same_center), width)[:, None]
    outside = (slice(None, left.x), slice(right.x + right.width, None))
    for side in visible:
        second[bottom:, outside[side]] = first[bottom:, outside[side]]
    verifier = HoldScreenVerifier(Gate(), False)
    assert verifier.verify(first, 0., first.shape, 0)
    key = verifier.source_key
    assert verifier.verify(second, 1., second.shape, generation)
    assert (verifier.source_key != key) == changes


@pytest.mark.parametrize(('flag', 'textured', 'inverted', 'lower_inverted', 'generation', 'changes'), [
    ('0', True, False, None, 0, True),
    ('1', True, False, None, 0, False),
    ('1', True, True, None, 0, True),
    ('1', False, False, None, 0, True),
    ('1', True, False, None, 1, True),
    ('1', True, True, False, 0, False),
    ('1', True, False, True, 0, True),
])
def test_scene_guard_retains_only_a_matching_broadcast(monkeypatch: pytest.MonkeyPatch, flag: str,
                                                       textured: bool, inverted: bool,
                                                       lower_inverted: bool | None, generation: int,
                                                       changes: bool) -> None:
    from src.image_reader import DEFAULT_P1_REGION, DEFAULT_P2_REGION

    class Gate:
        regions = DEFAULT_P1_REGION, DEFAULT_P2_REGION

        def __call__(self, _: np.ndarray) -> bool:
            return True

    monkeypatch.setenv(SCENE_FLAG, flag)
    verifier = HoldScreenVerifier(Gate(), False)
    first_lower = False if lower_inverted is not None else None
    first = _scene_with_board_effect(PLAY_BRIGHTNESS, textured=textured, lower_inverted=first_lower)
    second = _scene_with_board_effect(EFFECT_BRIGHTNESS, textured=textured, inverted=inverted,
                                      lower_inverted=lower_inverted)
    assert verifier.verify(first, 0., first.shape, 0)
    before = verifier.source_key
    assert verifier.verify(second, 1., second.shape, generation)
    assert (before != verifier.source_key) == changes


@pytest.mark.parametrize(('lower_inverted', 'changes'), [(False, False), (True, True), (None, True)])
def test_held_screen_needs_lower_corners_to_keep_identity(
        monkeypatch: pytest.MonkeyPatch, lower_inverted: bool | None, changes: bool) -> None:
    from src.image_reader import DEFAULT_P1_REGION, DEFAULT_P2_REGION

    class Gate:
        regions = DEFAULT_P1_REGION, DEFAULT_P2_REGION
        passed = True

        def __call__(self, _: np.ndarray) -> bool:
            return self.passed

    monkeypatch.setenv(SCENE_FLAG, '1')
    gate = Gate()
    verifier = HoldScreenVerifier(gate, False)
    first_lower = False if lower_inverted is not None else None
    first = _scene_with_board_effect(PLAY_BRIGHTNESS, textured=True, lower_inverted=first_lower)
    second = _scene_with_board_effect(EFFECT_BRIGHTNESS, textured=True, lower_inverted=lower_inverted)
    assert verifier.verify(first, 0., first.shape, 0)
    key = verifier.source_key
    gate.passed = False
    assert not verifier.verify(second, 1., second.shape, 0)
    assert not verifier.verify(second, 1. + GRACE_SEC, second.shape, 0)
    assert (key != verifier.source_key) == changes


@pytest.mark.parametrize('different', [False, True])
def test_async_verification_compares_pre_alignment_lower_corners(
        monkeypatch: pytest.MonkeyPatch, different: bool) -> None:
    from src.image_reader import DEFAULT_P1_REGION, DEFAULT_P2_REGION
    from src.phase_j.live_screen_worker import ScreenWorker

    class Gate:
        regions = DEFAULT_P1_REGION, DEFAULT_P2_REGION

        def __call__(self, _: np.ndarray) -> bool:
            return True

    monkeypatch.setenv(SCENE_FLAG, '1')
    verifier = HoldScreenVerifier(Gate(), False)
    first = _scene_with_board_effect(PLAY_BRIGHTNESS, textured=True, lower_inverted=False)
    original = _scene_with_board_effect(EFFECT_BRIGHTNESS, textured=True, lower_inverted=different)
    aligned = _scene_with_board_effect(EFFECT_BRIGHTNESS, textured=True, lower_inverted=not different)
    assert verifier.verify(first, 0., first.shape, 0)
    key = verifier.source_key
    worker = ScreenWorker(verifier)
    try:
        assert worker.submit(verifier.with_scene_corners(aligned, original), 1., first.shape)
        assert worker.future is not None and worker.future.result(timeout=5).passed
        assert (verifier.source_key != key) == different
    finally:
        worker.close()


def test_ledger_kept_on_late_evaluation_but_reset_at_new_game() -> None:
    state = StreamingGameState()
    state.continuous_ledger = True
    state.reset_game(4)
    first = state.sl
    state.reset_game(4)
    assert state.sl is first
    next_state = StreamingGameState()
    next_state.continuous_ledger = True
    next_state.inherit_ledger(state)
    next_state.reset_game(4)
    assert next_state.sl is first
    next_state.reset_game(5)
    assert next_state.sl is not first

def test_stable_numeric_plates_survive_occluded_edges_but_new_scores_do_not() -> None:
    from src.image_reader import DEFAULT_P1_REGION, DEFAULT_P2_REGION

    class Gate:
        regions = (DEFAULT_P1_REGION, DEFAULT_P2_REGION)
        passed = True
        values = {'1P': 110, '2P': 250}

        def __init__(self) -> None:
            self.score = SimpleNamespace(read_side=lambda img, side: (self.values[side],))

        def __call__(self, image: np.ndarray) -> bool:
            return self.passed

    gate = Gate()
    check = HoldScreenVerifier(gate, False)
    image = np.full((1080, 1920, 3), 140, dtype=np.uint8)
    assert check.verify(image, 0, image.shape, 0)
    gate.passed = False
    region = DEFAULT_P1_REGION
    image[region.y:region.y+region.height, region.x-10:region.x+region.width+10] = 0
    gate.values['1P'] += 5
    assert check.verify(image, 1, image.shape, 0)
    gate.values['2P'] = 1
    assert not check.verify(image, 2, image.shape, 0)

@pytest.mark.parametrize('initial_active', [False, True])
def test_confirmed_zero_seeds_first_score_without_publishing(initial_active: bool) -> None:
    from src.b3_score_ledger import ScoreLedger

    ledger = ScoreLedger(adaptive_score_cadence=True)
    def update(t: float, score: int | None, active: bool, opening: bool = False) -> dict | None:
        frame = dict(game_idx=2, t_sec=t, frame=round(t*30), match_active=active,
                     live_opening_zero=opening, sides=[dict(score=score), dict(score=score)])
        return ledger.update(frame)

    assert update(0.0, None, initial_active, True) is None
    update(3.0, 2162, True)
    result = update(3.05, 2162, True)
    assert result is not None and result['generated_p2'] == 30

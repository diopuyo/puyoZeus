from types import SimpleNamespace

import numpy as np
import pytest

from src.b3_realtime import StreamingGameState
from src.phase_j.live_b3 import _restore_game_boundary
from src.phase_j.live_hold_continuity import HoldScreenVerifier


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

from types import SimpleNamespace

import pytest

from src.b3_observation import ObservationCapture, ZERO_CONFIRM
from src.phase_j.live_b3 import _ensure_observation, _restore_game_boundary
from src.score_roi_alignment import ScoreRoiAlignment


def test_old_region_requires_three_samples_at_the_new_position() -> None:
    ocr = SimpleNamespace(_region_offsets={'2P': (4, 1)}, read_side_detail_at_offset=lambda f, s, x, y:
                          (42 if (x, y) == (0, 0) else None, 1, (), (1,) * 8))
    alignment = ScoreRoiAlignment(ocr)
    alignment.offsets['2P'] = (4, 1)
    alignment.counts['2P'] = 12
    for t in (0, .25, .5, .75):
        alignment.recheck_input(None, t, {})
        assert alignment.offsets['2P'] == (4, 1)
    alignment.recheck_input(None, 1, {})
    assert alignment.offsets['2P'] == ocr._region_offsets['2P'] == (0, 0)
    assert alignment.counts['2P'] == 0


def capture() -> ObservationCapture:
    obs = object.__new__(ObservationCapture)
    obs.accum = {}
    obs.warning = None
    obs.game = obs.zero_run = obs.opening_run = 0
    obs.end_pending = obs.end_was_locked = obs.zero_latched = obs.seen_positive = False
    return obs


def test_game_continues_across_publish_reset_and_counts_one_new_match(monkeypatch) -> None:
    monkeypatch.setenv('PUYO_LIVE_HOLD_CONTINUITY', '1')
    source = SimpleNamespace(entry_score_alignment=None)
    pipe = SimpleNamespace(source=SimpleNamespace(active_source=source))
    old = capture()
    old.game, old.end_pending, old.seen_positive = 5, True, True
    current = capture()
    owner = SimpleNamespace(_b3_capture=current, _b3_game_source=source)
    _restore_game_boundary(pipe, owner, old)
    scores = SimpleNamespace(score_1p=0, score_2p=0)
    for _ in range(ZERO_CONFIRM):
        current.boundary(scores)
    current.observe_live_boundary(SimpleNamespace(match_end_locked=False, is_match_active=True), scores)
    assert current.game == 6
    pipe.source.active_source = SimpleNamespace(entry_score_alignment=object())
    owner._b3_capture = capture()
    _restore_game_boundary(pipe, owner, current)
    assert owner._b3_capture.game == 0


def feed_boundary(obs: ObservationCapture, points: tuple[int, int], cells: tuple[int, int]) -> None:
    first, second = (SimpleNamespace(cnn_board=SimpleNamespace(count_puyos=lambda n=n: n)) for n in cells)
    result = SimpleNamespace(p1=first, p2=second, match_end_locked=False, is_match_active=True)
    scores = SimpleNamespace(score_1p=points[0], score_2p=points[1])
    obs.observe_live_boundary(result, scores)
    obs.boundary(scores)


@pytest.mark.parametrize(('flag', 'epoch', 'same_device', 'want'), [
    ('1', 0, True, 1),
    ('0', 0, True, 0),
    ('1', 1, True, 0),
    ('1', 0, False, 0),
])
def test_c109_source_key_change(monkeypatch: pytest.MonkeyPatch, flag: str,
                               epoch: int, same_device: bool, want: int) -> None:
    monkeypatch.setenv('PUYO_LIVE_HOLD_CONTINUITY', '1')
    monkeypatch.setenv('PUYO_LIVE_B3_KEEP_GAME_IDX', flag)
    old, new = capture(), capture()
    old.game = 1
    first = SimpleNamespace(screen_verifier=SimpleNamespace(source_key='99645870'))
    owner = SimpleNamespace(_b3_capture=old, _b3_prepared_capture=new,
                            _b3_game_source=first, _b3_source_key='99645870', _b3_epoch=(0, True))
    # c109 の 31,151 → 31,152 コマ。両方とも連鎖中で得点は据え置き。
    feed_boundary(old, (399, 493), (62, 71))
    active = first if same_device else SimpleNamespace(screen_verifier=SimpleNamespace())
    active.screen_verifier.source_key = '907b25b5'
    pipe = SimpleNamespace(pipe=owner, source=SimpleNamespace(active_source=active), epoch=epoch)
    _ensure_observation(pipe, owner, (epoch, True))
    assert owner._b3_capture is new
    feed_boundary(new, (399, 493), (69, 71))
    assert new.game == want
    assert owner._b3_source_key == '907b25b5'


def test_c109_zero_latch_survives_source_key_change(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('PUYO_LIVE_HOLD_CONTINUITY', '1')
    monkeypatch.setenv('PUYO_LIVE_B3_KEEP_GAME_IDX', '1')
    old, new = capture(), capture()
    old.game, old.zero_latched = 1, True
    source = SimpleNamespace(screen_verifier=SimpleNamespace(source_key='83a13ef4'))
    owner = SimpleNamespace(_b3_capture=old, _b3_prepared_capture=new,
                            _b3_game_source=source, _b3_source_key='5164e0f2', _b3_epoch=(0, True))
    pipe = SimpleNamespace(pipe=owner, source=SimpleNamespace(active_source=source), epoch=0)
    _ensure_observation(pipe, owner, (0, True))
    # c109 の 32,399 → 32,400 コマ。0 点が続く間に識別子が変わる。
    assert new.zero_latched
    for _ in range(ZERO_CONFIRM):
        feed_boundary(new, (0, 0), (0, 0))
    assert new.game == 1
    feed_boundary(new, (10, 11), (30, 31))
    for _ in range(ZERO_CONFIRM):
        feed_boundary(new, (0, 0), (0, 0))
    assert new.game == 2


def test_victory_image_after_hold_keeps_the_finished_game_number() -> None:
    obs = capture()
    obs.game, obs.end_pending, obs.end_was_locked = 7, True, True
    board = SimpleNamespace(count_puyos=lambda: 2)
    side = SimpleNamespace(cnn_board=board)
    result = SimpleNamespace(is_match_active=True, match_end_locked=False, p1=side, p2=side)
    scores = SimpleNamespace(score_1p=106883, score_2p=75879)
    obs.observe_live_boundary(result, scores)
    assert obs.game == 7 and obs.end_pending
    scores.score_1p = scores.score_2p = None
    for _ in range(ZERO_CONFIRM):
        obs.observe_live_boundary(result, scores)
    assert obs.game == 8 and not obs.end_pending


def test_empty_board_under_end_lock_uses_confirmed_entry_position() -> None:
    obs = capture()
    obs.seen_positive = True
    obs.live_entry_offsets = {'2P': (4, 2)}
    obs.ocr = SimpleNamespace(read_side_detail_at_offset=lambda img, side, x, y:
                              (0 if (x, y) == (4, 2) else None, 1, (), ()))
    side = SimpleNamespace(cnn_board=SimpleNamespace(count_puyos=lambda: 0))
    result = SimpleNamespace(is_match_active=False, match_end_locked=True, p1=side, p2=side)
    scores = SimpleNamespace(score_1p=0, score_2p=None)
    for _ in range(ZERO_CONFIRM + 2):
        obs.observe_live_boundary(result, scores)
        obs.boundary(scores)
    assert obs.game == 1 and scores.score_2p is None


def test_first_empty_zero_board_counts_once_without_prior_match_history() -> None:
    obs = capture()
    side = SimpleNamespace(cnn_board=SimpleNamespace(count_puyos=lambda: 0))
    frame = SimpleNamespace(is_match_active=False, match_end_locked=False, p1=side, p2=side)
    scores = SimpleNamespace(score_1p=0, score_2p=0)
    for _ in range(ZERO_CONFIRM + 3):
        obs.observe_live_boundary(frame, scores)
        obs.boundary(scores)
    assert obs.game == 1

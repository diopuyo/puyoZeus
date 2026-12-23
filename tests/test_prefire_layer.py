"""L2H_live の数値分岐・欠測・ライブ入力の規則を確認する。"""

from __future__ import annotations

from dataclasses import replace
from math import nan
from pathlib import Path

import numpy as np
import pytest

from src.b3_realtime import QueueObservation, StreamingGameState
from src.prefire_hand import HandInput, hand_features_at
from src.prefire_layer import PrefireLayer, pressured_sides
from src.prefire_tree import LightGBMTextModel
from src.production_config import PREFIRE_LAYER_ENV, RELEASE_LIVE_ENV_DEFAULTS, prefire_layer_enabled


@pytest.mark.parametrize(
    ('decision', 'value', 'expected'),
    [
        (0, nan, 1.0), (2, 1.0, 2.0), (0, 0.5, 1.0),
        (4, nan, 2.0), (6, 0.0, 1.0), (4, 1e-36, 2.0), (4, 1e-34, 1.0),
        (8, nan, 2.0), (10, nan, 1.0), (8, 0.0, 1.0),
    ],
)
def test_numeric_missing_types(tmp_path: Path, decision: int, value: float, expected: float) -> None:
    path = write_tree(tmp_path, decision)
    assert LightGBMTextModel.load(path).raw_score([value]) == expected


def write_tree(tmp_path: Path, decision: int) -> Path:
    path = tmp_path / 'model.txt'
    path.write_text('\n'.join((
        'tree', 'version=v4', 'num_class=1', 'num_tree_per_iteration=1',
        'max_feature_idx=0', 'feature_names=x', 'tree_sizes=1', 'Tree=0',
        'num_leaves=2', 'num_cat=0', 'split_feature=0', 'threshold=0.5',
        f'decision_type={decision}', 'left_child=-1', 'right_child=-2',
        'leaf_value=1 2', '', 'end of trees',
    )), encoding='utf-8')
    return path


def test_categorical_split_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='カテゴリ'):
        LightGBMTextModel.load(write_tree(tmp_path, 1))


@pytest.mark.parametrize(
    ('pending1', 'pending2', 'chain1', 'chain2', 'expected'),
    [
        (6, 0, 0, 0, (True, False)),
        (0, 0, 1, 0, (False, True)),
        (0, 0, 0, 1, (True, False)),
        (6, 6, nan, None, (True, True)),
        (6, 6, 1, 1, (False, False)),
        (5, nan, nan, None, (False, False)),
    ],
)
def test_pressured_sides(pending1: float, pending2: float, chain1: float | None,
                         chain2: float | None, expected: tuple[bool, bool]) -> None:
    row = dict(sl_pending_p1=pending1, sl_pending_p2=pending2,
               chain_active_p1=chain1, chain_active_p2=chain2)
    assert pressured_sides(row) == expected


@pytest.fixture
def hand() -> HandInput:
    return HandInput(np.zeros((13, 6), np.int8), 3, (1, 2, 3, 4), 3, 10.0)


@pytest.mark.parametrize(
    'override',
    [dict(queue_t=nan), dict(queue_game=2), dict(queue_t=9.99),
     dict(queue=(1, 2, 3, 0)), dict(board=None), dict(board_game=2)],
    ids=['leanなし', 'lean別試合', 'lean15秒超', '組の色が範囲外', '確定盤なし', '確定盤別試合'],
)
def test_unavailable_hand_has_thirteen_nan(hand: HandInput, override: dict) -> None:
    result = hand_features_at(replace(hand, **override), 25.0, 3, 0.0, 0.0)
    assert len(result.columns) == 13 and np.isnan(result.columns).all()
    assert result.scores is result.chains is None


@pytest.mark.parametrize(
    ('queue', 'screen', 'expected'),
    [
        ((1, 2, 3, 4), (4, 3, 2, 1), (1, 2, 3, 4, 2, 1)),
        ((1, 2, 2, 1), (2, 1, 3, 4), (1, 2, 2, 1, 3, 4)),
        ((1, 2, 2, 1), (2, 1, 1, 2), (1, 2, 2, 1)),
        ((1, 2, 3, 4), (2, 1, 3, 4), (1, 2, 3, 4)),
        ((1, 2, 3, 4), (), (1, 2, 3, 4)),
    ],
)
def test_when_next2_is_used(hand: HandInput, monkeypatch: pytest.MonkeyPatch, queue: tuple[int, ...],
                            screen: tuple[int, ...], expected: tuple[int, ...]) -> None:
    def search(board: tuple[int, ...], used: tuple[int, ...],
               hands: int) -> tuple[tuple[float, ...], tuple[int, ...]]:
        assert used == expected
        return (70.0,) * hands, (2,) * hands

    monkeypatch.setattr('src.prefire_hand._search', search)
    result = hand_features_at(replace(hand, queue=queue, screen=screen), 25.0, 3, None, 1.0)
    assert result.rate == 70
    assert result.columns[9:] == (len(expected) // 2, 1, 1, 15.0)
    np.testing.assert_equal(result.columns[2:9:3],
                            (nan, nan, nan) if len(expected) == 4 else (1, 2, 0))


def test_five_colors_only_keep_known_and_age(hand: HandInput) -> None:
    assert hand.board is not None
    hand.board[-1, 0] = 5
    result = hand_features_at(hand, 13.0, 3, 0.0, 0.0)
    assert result.scores is result.chains is None
    np.testing.assert_equal(result.columns, (nan,) * 9 + (2, nan, nan, 3))


def test_unreadable_screen_clears_next2(hand: HandInput, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PREFIRE_LAYER_ENV, '1')
    monkeypatch.setattr('src.prefire_hand._search',
                        lambda board, queue, hands: ((70.,) * hands, (2,) * hands))
    state = StreamingGameState()
    state.reset_game(3)
    state.t = 10.0
    state.sides[0].board = hand.board
    frame = dict(frame=20, t_sec=10.0, game_idx=3,
                 _prefire_next=(((4, 3), (2, 1)), ((2, 3), (1, 4))))
    state.accept(frame, (QueueObservation(0, '1P', 20, 10.0, hand.queue, 3),))
    state.observe_prefire_lean()
    state.observe_prefire_next(frame)
    assert hand_features_at(state.prefire_inputs()[0], state.t, 3, 0.0, 0.0).columns[9] == 3
    state.observe_prefire_next(dict(frame, _prefire_next=((None, (2, 1)), ((2, 3), (1, 4)))))
    assert hand_features_at(state.prefire_inputs()[0], state.t, 3, 0.0, 0.0).columns[9] == 2
    assert state.prefire_next == [(), (2, 3, 1, 4)]
    state.reset_game(4)
    assert state.prefire_next == [(), ()]


def test_lean_observation_inside_tolerance_keeps_negative_age(
    hand: HandInput, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(PREFIRE_LAYER_ENV, '1')
    monkeypatch.setattr('src.prefire_hand._search',
                        lambda board, queue, hands: ((70.,) * hands, (2,) * hands))
    state = StreamingGameState()
    state.reset_game(3)
    state.t = 10.0
    state.sides[0].board = hand.board
    frame = dict(frame=20, t_sec=state.t, game_idx=3)
    state.accept(frame, (QueueObservation(0, '1P', 20, 10.0003, hand.queue, 3),))
    state._advance_lean()
    state.observe_prefire_lean()
    result = hand_features_at(state.prefire_inputs()[0], state.t, 3, 0.0, 0.0)
    assert state.sides[0].queue_t == 10.0
    assert result.columns[9] == 2
    assert result.columns[12] == pytest.approx(-0.0003)


def test_lean_observation_outside_tolerance_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PREFIRE_LAYER_ENV, '1')
    state = StreamingGameState()
    state.reset_game(3)
    state.t = 10.0
    frame = dict(frame=20, t_sec=state.t, game_idx=3)
    earlier = QueueObservation(0, '1P', 19, 9.0, (1, 2, 3, 4), 3)
    later = QueueObservation(1, '1P', 20, 10.0011, (3, 4, 2, 1), 3)
    state.accept(frame, (earlier, later))
    state.observe_prefire_lean()
    assert state.prefire_inputs()[0].queue == earlier.queue
    state.t = 10.1
    state.accept(dict(frame, frame=21, t_sec=state.t), ())
    state.observe_prefire_lean()
    assert state.prefire_inputs()[0].queue == later.queue


def test_unpressured_row_keeps_q_exactly() -> None:
    layer = PrefireLayer()
    for q in (0.0, 0.416, 1.0):
        result, audit = layer.predict(q, {}, {})
        assert result == audit['q_layer'] == audit['q'] == q
        assert audit['tree_raw'] is None
        assert len([name for name in audit if name.startswith('h_')]) == 26


def test_prefire_flag_defaults_on_and_accepts_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PREFIRE_LAYER_ENV, raising=False)
    assert RELEASE_LIVE_ENV_DEFAULTS[PREFIRE_LAYER_ENV] == '1'
    assert prefire_layer_enabled() and StreamingGameState().prefire_next is not None
    monkeypatch.setenv(PREFIRE_LAYER_ENV, '0')
    assert not prefire_layer_enabled() and StreamingGameState().prefire_next is None

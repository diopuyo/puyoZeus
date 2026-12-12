"""表示だけを確定する二つの候補の境界、短い式、同一表示内の票を検査する。"""
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.phase_j import live_score_share
from src.phase_j.live_score_readings import Confirmation, DigitVote, update


def test_confirm_reads_drop_without_postponing_each_increment() -> None:
    check = Confirmation()
    assert [check.update(v, False) for v in [10, 11, 12, 14]] == [None, 11, 12, 14]


def test_reconfirm_isolated_read_and_decrease() -> None:
    check = Confirmation()
    values = [0, 1, None, 80, None, 30, 30, 25, 25]
    assert [check.update(v, v==0) for v in values] == [0, 1, None, None, None, None, 30, None, 25]


def test_no_score_during_formula() -> None:
    check = Confirmation()
    check.update(0, True)
    assert check.update(None, False) is None


def test_vote_uses_digit_confidence_in_matching_image() -> None:
    cell = np.zeros((14, 10), np.uint8)
    vote = DigitVote()
    assert vote.read(cell, 3, .98) == 3
    assert vote.read(cell, 8, .56) == 3
    assert vote.read(cell, 8, .70) == 8
    assert vote.read(np.full_like(cell, 180), 5, .60) == 5


def test_missing_inputs_and_epoch_clear_confirmation() -> None:
    pipe = SimpleNamespace(publishing_ready=True, epoch=0)
    def call(index: int, scores: tuple) -> tuple:
        return update(pipe, SimpleNamespace(index=index), scores, True, False)
    assert call(0,(0,0)) == (0,0)
    assert call(1,(8,13)) == (8,13)
    assert call(3,(8,13)) == (None,None)
    assert call(4,(8,13)) == (8,13)
    pipe.epoch += 1
    assert call(5,(8,13)) == (None,None)


def test_off_preserves_raw_public_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PUYO_SCORE_FIELD_CONFIRM", raising=False)
    monkeypatch.delenv("PUYO_SCORE_DIGIT_VOTE", raising=False)
    monkeypatch.setattr(live_score_share, "_displayed_scores", lambda *args: (None, 80))
    assert live_score_share.displayed_scores(None, None) == (None, 80)

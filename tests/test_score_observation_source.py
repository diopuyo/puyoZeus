import pytest

from src.score_observation_source import from_frame, score_observation


def test_unread_score_keeps_its_display_value_separate() -> None:
    assert score_observation(None, 80, 80) == {"score_observed": None, "score_origin": "held"}
    assert score_observation(None, 80, 30)['score_origin'] == 'unconfirmed'
    assert score_observation(None, None)["score_origin"] == "missing"


def test_same_zero_and_different_readings() -> None:
    assert score_observation(0, 0)["score_origin"] == "observed"
    assert score_observation(3, 8) == {"score_observed": 3, "score_origin": "disagrees"}


def test_old_frame_and_unobserved_are_distinct() -> None:
    raw = (4, 0.2, 9, None)
    assert from_frame(raw, 5, 0.2, 0, 9)["score_origin"] == "unavailable"
    assert from_frame(raw, 4, 0.3, 1, 0)["score_origin"] == "unavailable"
    assert from_frame(raw, 4, 0.2, 1, 9, 9)["score_origin"] == "held"
    assert from_frame(raw, 4, 0.2, 0, 9)["score_observed"] == 9

def test_capture_persists_same_frame_score_origin(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from src.phase_j import live_b3

    def capture_row(*args: object, **kwargs: object) -> tuple:
        return {"sides": [{"score": 16}, {"score": 0}]}, ()

    owner = SimpleNamespace(
        _b3_capture=SimpleNamespace(update=capture_row, ocr=None),
        _b3_queues=SimpleNamespace(update=lambda *args: (), current_game=1),
        _live_raw_scores=(1, 0.1, None, 0),
        _score_tracker_1p=SimpleNamespace(last_score=16))
    frame = SimpleNamespace(index=1, media_sec=0.1, image=None)
    monkeypatch.setattr(live_b3, "_ensure_observation", lambda *args: None)
    monkeypatch.setenv(live_b3.ENV_ENABLED, "1")
    for flag in ("PUYO_LIVE_24H", "PUYO_LIVE_V49F", "PUYO_LIVE_AMA_PLAIN"):
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.delenv("PUYO_RECORD_SCORE_SOURCE", raising=False)
    assert live_b3.capture(owner, None, frame, (0, 0))[0]["sides"] == [{"score": 16}, {"score": 0}]
    monkeypatch.setenv("PUYO_RECORD_SCORE_SOURCE", "1")
    sides = live_b3.capture(owner, None, frame, (0, 0))[0]["sides"]
    assert sides == [{"score": 16, "score_observed": None, "score_origin": "held"},
                     {"score": 0, "score_observed": 0, "score_origin": "observed"}]

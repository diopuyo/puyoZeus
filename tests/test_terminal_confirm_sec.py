"""ばたんきゅーが続いた秒数も確定の条件にする旗 (W74、2026-11-24) の試験。"""
import numpy as np
import pytest

from src.exchange_event_terminal import CONFIRM_FRAMES, CONFIRM_SEC_ENV, ObservedDeathDetector, confirm_sec

FRAME = 1 / 30
HIT, MISS = 0.9, 0.1


def detector(monkeypatch: pytest.MonkeyPatch, sec: str | None) -> ObservedDeathDetector:
    monkeypatch.setenv('PUYO_IMAGE_FREE_ALL', '1')   # 見本の画像を読まない
    if sec is None:
        monkeypatch.delenv(CONFIRM_SEC_ENV, raising=False)
    else:
        monkeypatch.setenv(CONFIRM_SEC_ENV, sec)
    found = ObservedDeathDetector(fast=True)
    found.feed = [MISS, MISS]
    found._score = lambda frame, gray, idx: found.feed[idx]
    return found


def run(found: ObservedDeathDetector, pattern: list[float], side: int = 1, stamps: bool = True) -> list[tuple]:
    out = []
    for i, score in enumerate(pattern):
        found.feed = [MISS, MISS]
        found.feed[side] = score
        out.append(found.update(np.zeros((4, 4, 3), np.uint8), round(i * FRAME, 6) if stamps else None))
    return out


def test_flag_off_confirms_after_two_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    found = detector(monkeypatch, None)
    assert found.confirm_sec == 0
    out = run(found, [HIT] * 3)
    assert out == [(), ('2P',), ('2P',)] and CONFIRM_FRAMES == 2


def test_flag_waits_until_run_lasts_long_enough(monkeypatch: pytest.MonkeyPatch) -> None:
    out = run(detector(monkeypatch, '0.2'), [HIT] * 10)
    first = next(i for i, v in enumerate(out) if v)
    assert first == 6 and all(out[first:])        # 0.2 秒 = 30Hz で 7 コマ目 (時刻 0.2)


def test_flag_ignores_short_spike_and_restarts(monkeypatch: pytest.MonkeyPatch) -> None:
    out = run(detector(monkeypatch, '0.2'), [HIT] * 3 + [MISS] + [HIT] * 6)
    assert not any(out)                           # カットインの 3 コマ、切れた後の 6 コマ (0.17 秒) では出さない


def test_flag_without_stamps_keeps_frame_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    out = run(detector(monkeypatch, '0.2'), [HIT] * 3, stamps=False)
    assert out == [(), ('2P',), ('2P',)]


def test_sides_are_independent(monkeypatch: pytest.MonkeyPatch) -> None:
    found = detector(monkeypatch, '0.2')
    run(found, [HIT] * 4, side=0)
    assert found.since[1] is None and found.since[0] == 0.0


@pytest.mark.parametrize('value, expected', [('0.25', 0.25), ('-1', 0.0), ('x', 0.0)])
def test_confirm_sec_parsing(monkeypatch: pytest.MonkeyPatch, value: str, expected: float) -> None:
    monkeypatch.setenv(CONFIRM_SEC_ENV, value)
    assert confirm_sec() == expected

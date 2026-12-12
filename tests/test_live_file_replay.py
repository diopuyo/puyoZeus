from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator
import shutil
import subprocess

import pytest

from src.phase_j.live_file_decode import FileDecoder
from src.phase_j.live_file_replay import EndOfWindow, FileCapture


@pytest.mark.parametrize("start,end,expected", [(0, 2, [256, 768]), (1, 3, [768, 1536]), (3, 3, [])])
def test_pts_window(start: int, end: int, expected: list[int]) -> None:
    headers, rows = [], []
    capture = FileCapture(iter((p, p) for p in [256, 768, 1536]), Fraction(1, 512),
                          Fraction(194), Fraction(start), Fraction(end), headers.append)
    with pytest.raises(EndOfWindow):
        while True:
            capture.prepare()
            rows.append((capture.input_id, capture.pts, capture.clock(), capture.read()[1]))
    assert headers[0].first_pts == 256 and headers[0].clip_zero == 194
    assert rows == [(i, p, (p - 256) / 512, p) for i, p in enumerate(expected)]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpegなし")
def test_decode_even_phase_nonzero_pts(tmp_path: Path) -> None:
    clip = tmp_path / "test.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:size=32x18:rate=60",
                    "-vf", "setpts=PTS+6", "-frames:v", "5", "-fps_mode", "passthrough",
                    "-video_track_timescale", "600", str(clip)], check=True)
    decoder = FileDecoder(clip)
    try:
        frames = [(p, image.shape) for p, image in decoder.frames()]
        assert decoder.unit == Fraction(1, 600)
        assert frames == [(p, (1080, 1920, 3)) for p in (60, 80, 100)]
    finally:
        decoder.close()


def test_every_input_has_one_disposition(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.phase_j import live_file_replay as replay
    from src.phase_j.live_source import CapturedFrame
    capture = FileCapture(iter((i, None) for i in range(3)), Fraction(1,30), None, 0, None, lambda _: None)
    session = SimpleNamespace(epoch=0, publishing_ready=False, source=SimpleNamespace(on_match_end_hold=None),
                              last_status={"phase":"calibrating"}, remember_input_diagnostics=lambda _: None,
                              hold=lambda _: None)
    class Device:
        input_diagnostics = {}

        def __init__(self, config: Any, cap: Any, hold: Any, pixels: Any) -> None:
            self.hold = hold

        def __iter__(self) -> Iterator:
            capture.prepare()
            self.hold("verifying")
            for _ in range(2):
                capture.prepare()
                yield CapturedFrame(99, 10., 0., 0., None)
    def recognize(pipe: Any, frame: CapturedFrame) -> Any:
        pipe.publishing_ready = frame.index == 2
        return SimpleNamespace(b3=({"game_idx":4},))
    monkeypatch.setattr(replay, "FileDevice", Device)
    monkeypatch.setattr(replay, "recognize", recognize)
    rows = []
    replay._recognize_inputs(capture, SimpleNamespace(fast_first_judgment=False), session,
                             lambda row,frame,notice: rows.append(row), None)
    assert [r.input_id for r in rows] == [0,1,2]
    assert [r.hold_reason for r in rows] == ["verifying","calibrating",None]
    assert [r.published for r in rows] == [False,False,True]
    assert [r.media_sec for r in rows] == [0.,1/30,2/30]
    assert all(r.time_base == Fraction(1,30) for r in rows)
    assert [r.epoch for r in rows] == [0,0,0]


def test_exact_verify_period_at_frame_146() -> None:
    capture = FileCapture(iter(()), Fraction(1,15360), None, 0, None, lambda _: None)
    assert 146/30 - 116/30 < 1
    assert capture.period_elapsed(146/30,116/30,1)
    assert not capture.period_elapsed(145/30,116/30,1)


def test_media_pair_uses_next_input_and_discards_released_result() -> None:
    from src.phase_j.live_file_workers import MediaPair
    import numpy as np
    observed = []
    def evaluate(crops: dict, stamp: float) -> Any:
        observed.append(stamp)
        return SimpleNamespace(detected=True)
    detector = SimpleNamespace(lock_started_t=None, _evaluate=evaluate, release=lambda: None,
                               is_locked=lambda _: detector.lock_started_t is not None)
    capture = FileCapture(iter(()), Fraction(1,100), None, 0, None, lambda _: None)
    pair = MediaPair(detector, capture.period_elapsed)
    image = np.zeros((1,1,3), np.uint8)
    assert not pair.update(image, 0.)
    pair.release()
    assert not pair.update(image, 0.25)
    assert not pair.update(image, 0.5)
    assert pair.update(image, 0.6)
    assert detector.lock_started_t == 0.5
    assert observed == [0.,0.5]

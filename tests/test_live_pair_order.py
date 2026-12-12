from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.phase_j.live_file_pair_order import OrderedPair
from src.phase_j.live_pair_order import AdoptionLog, read_order, attach_live


class Detector:
    _generation = 4
    on_adopt = None

    def __init__(self) -> None:
        self.applied = []

    def _evaluate(self, crops: dict, stamp: float) -> float:
        return stamp

    def adopt(self, result: float, source: float) -> None:
        self.applied.append((result, source))

    def is_locked(self, stamp: float) -> bool:
        return False


def run(worker: OrderedPair) -> list:
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    for index in range(5):
        worker.begin(index)
        if index in (0, 1, 4):
            worker.update(image, index/30)
    worker.finish()
    return worker.detector.applied


@pytest.mark.parametrize('fixed, due', [(True, 2), (False, 1)])
def test_replay_including_hold(tmp_path: Path, fixed: bool, due: int) -> None:
    path = tmp_path/'order.jsonl'
    elapsed = lambda now, last, period: now-last >= period
    a = OrderedPair(Detector(), elapsed, AdoptionLog(path), fixed, None)
    b = run(a)
    assert read_order(path)[0]['adopted'] == due
    replay = OrderedPair(Detector(), elapsed, None, False, path)
    assert b == run(replay) == [(0., 0.)]


def test_real_worker_records_accepted_input(tmp_path: Path) -> None:
    from src.async_match_end_pair import AsyncMatchEndPairDetector
    from tests.test_async_match_end_pair import FRAME, _completed
    detector = AsyncMatchEndPairDetector({})
    path = tmp_path/'live.jsonl'
    session = SimpleNamespace(pipe=SimpleNamespace(_match_end_detector=detector),
                              _pair_log=None, _pair_log_path=path)
    try:
        attach_live(session)
        detector.update(FRAME, 1.)
        _completed(detector, 1.)
        detector.update(FRAME, 1.+2/30)
        assert read_order(path)[30] == dict(source=30, adopted=32, generation=0, stage='update')
    finally:
        detector.close()


@pytest.mark.parametrize('active, locked, score, accept', [
    (False, False, 0, False), (True, True, 0, False),
    (True, False, None, False), (True, False, 0, True)])
def test_precalibration_needs_two_visible_scores(active: bool, locked: bool,
                                                 score: int | None, accept: bool) -> None:
    from src.phase_j.live_file_precalibration import start_when_playing
    ocr = SimpleNamespace(read_side=lambda image, side: (0 if side=='1P' else score, None))
    device = SimpleNamespace(screen_verifier=SimpleNamespace(score=ocr))
    warm = SimpleNamespace(verification_only=True)
    session = SimpleNamespace(source=SimpleNamespace(active_source=device), warmup=None,
                              file_calibration=(warm, {}))
    result = SimpleNamespace(is_match_active=active, match_end_locked=locked)
    start_when_playing(session, result, None)
    assert (session.warmup is warm) == accept
    assert (session.file_calibration is None) == accept


def test_prepared_colors_available_before_publication() -> None:
    from src.phase_j.live_device_session import DeviceSession
    warm = SimpleNamespace(ready=True, calibrator=SimpleNamespace(is_ready=lambda color: color<=4))
    session = SimpleNamespace(file_calibration=(warm, {}), warmup=SimpleNamespace(ready=False),
                              pipe=SimpleNamespace(), publishing_ready=False)
    DeviceSession.restore_calibration_metadata(session)
    assert session.pipe._online_hsv_injected_colors == {1,2,3,4}
    assert not session.publishing_ready


def test_saver_enables_live_order(tmp_path: Path) -> None:
    detector = Detector()
    saver = SimpleNamespace(journal=SimpleNamespace(root=tmp_path))
    session = SimpleNamespace(pipe=SimpleNamespace(_match_end_detector=detector),
                              training_saver=saver, _pair_log=None, _pair_log_path=None)
    attach_live(session)
    detector.on_adopt(1., 1.1, 2)
    assert read_order(session._pair_log.path)[30] == dict(source=30, adopted=33,
                                                         stage='update', generation=2)


@pytest.mark.parametrize("raw, public, accepted", [
    ((0, 0), (0, 0), True), ((0, 0), (0, None), False),
    ((1, 0), (0, 0), False), ((10, 20), (10, 20), False)])
def test_guarded_precalibration_requires_both_zero_readings(
        raw: tuple, public: tuple, accepted: bool) -> None:
    from src.phase_j.live_file_precalibration import start_when_playing
    reader = SimpleNamespace(read_side=lambda _, side: (raw[side == "2P"], None))
    device = SimpleNamespace(screen_verifier=SimpleNamespace(score=reader))
    warm = SimpleNamespace()
    session = SimpleNamespace(source=SimpleNamespace(active_source=device), warmup=None,
                              file_calibration=(warm, {}), file_guard_resume=True)
    current = SimpleNamespace(is_match_active=True, match_end_locked=False,
                              p1=SimpleNamespace(score=public[0]), p2=SimpleNamespace(score=public[1]))
    start_when_playing(session, current, None)
    assert (session.warmup is warm) == accepted
    assert (session.file_calibration is None) == accepted


@pytest.mark.parametrize('enabled', [False, True])
def test_precalibration_guards_existing_replay_entry(monkeypatch: pytest.MonkeyPatch,
                                                     tmp_path: Path, enabled: bool) -> None:
    from src.phase_j import live_file_precalibration, live_file_replay
    calls = []
    monkeypatch.setattr(live_file_replay.DeviceConfig, 'load', lambda _: object())
    monkeypatch.setattr(live_file_precalibration, 'prepare', lambda *args: calls.append('probe'))
    monkeypatch.setattr(live_file_replay, '_play', lambda *args, **kw: calls.append(kw['guard_resume']))
    live_file_replay.replay_file(tmp_path, object(), tmp_path, lambda _: None, lambda *_: None,
                                 precalibrate=enabled, calibration_factory=object)
    assert calls == (['probe', True] if enabled else [False])

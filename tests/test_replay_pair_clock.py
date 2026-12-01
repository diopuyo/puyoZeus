"""旧壁時計workerとの出力一致と、再生速度からの独立性を確認する。"""
from __future__ import annotations

from dataclasses import asdict
import inspect
import json
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pytest

import src.async_match_end_pair as module
from src.async_match_end_pair import AsyncMatchEndPairDetector, LazyCrops
from src.match_end_pair import PAIR_ROIS
from tools.recog_eval.video_clock import install

FRAME = np.zeros((1080,1920,3),dtype=np.uint8)
WAIT_SECONDS = 3
SAMPLES = 40


class LegacyDetector(AsyncMatchEndPairDetector):
    """cbcb3244のworkerを保持した比較用。既定の壁時計処理そのもの。"""

    def _run(self) -> None:
        next_start = float('-inf')
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                remaining = next_start - monotonic()
                if remaining > 0:
                    self._condition.wait(timeout=remaining)
                    continue
                generation, t_sec, crops = self._pending
                self._pending = None
                next_start = monotonic() + module.PAIR_SCAN_INTERVAL_SEC
            if type(crops) is LazyCrops:
                crops = {key: view.copy() for key, view in crops.items()}
            try:
                result = self._evaluate(crops, t_sec)
            except Exception as error:
                with self._condition:
                    self._error = error
                    self._condition.notify_all()
                return
            with self._condition:
                if generation == self._generation and not self._closed:
                    self._completed = (t_sec, result)
                self._condition.notify_all()


def snapshot(detector: AsyncMatchEndPairDetector, locked: bool) -> bytes:
    value = dict(locked=locked, result=asdict(detector.last_detection) if detector.last_detection else None,
                 observed=detector.last_detection_t, lock_start=detector.lock_started_t,
                 last_detected=detector.last_detected_t, generation=detector._generation)
    return json.dumps(value,sort_keys=True,separators=(',',':')).encode()


def set_scores(detector: AsyncMatchEndPairDetector, sample: int) -> None:
    keys = (('yatta_1p','batan_2p'),('yatta_2p','batan_1p'),(),tuple(PAIR_ROIS))[sample%4]
    detector._score_crop = lambda crop,key: .9 if key in keys else .1


def test_default_clock_and_legacy_outputs_are_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    assert inspect.signature(AsyncMatchEndPairDetector).parameters['clock'].default is monotonic
    monkeypatch.setattr(module,'PAIR_SCAN_INTERVAL_SEC',0.)
    old,new = LegacyDetector({}),AsyncMatchEndPairDetector({})
    assert new._clock is monotonic
    try:
        for index in range(12):
            output = []
            for detector in (old,new):
                if index in (4,8):
                    detector.release()
                set_scores(detector,index)
                locked = detector.update(FRAME,float(index))
                output.append(snapshot(detector,locked))
                with detector._condition:
                    assert detector._condition.wait_for(lambda: detector._completed is not None,WAIT_SECONDS)
            assert output[0] == output[1]
    finally:
        old.close()
        new.close()


def replay(delay: float) -> tuple[list[bytes], list[dict]]:
    owner = SimpleNamespace(_match_end_detector=AsyncMatchEndPairDetector({}))
    clock = install(owner)
    detector = owner._match_end_detector
    original = detector._evaluate
    def evaluate(crops: dict, stamp: float) -> object:
        sleep(delay)
        return original(crops,stamp)
    detector._evaluate = evaluate
    output = []
    try:
        for index in range(SAMPLES):
            set_scores(detector,index//15)
            with clock.frame(index/30):
                if index==20:
                    detector.release()
                locked = detector.update(FRAME,index/30)
                output.append(snapshot(detector,locked))
        return output,clock.scans
    finally:
        detector.close()


def test_video_clock_same_states_despite_worker_delay() -> None:
    fast,slow = replay(0.),replay(.005)
    assert fast == slow
    assert [r['source'] for r in fast[1]] == [0.,.5,1.]
    assert len(fast[0]) == SAMPLES


def test_clock_rejects_repeated_time() -> None:
    owner = SimpleNamespace(_match_end_detector=AsyncMatchEndPairDetector({}))
    clock = install(owner)
    try:
        with clock.frame(0):
            pass
        with pytest.raises(ValueError,match='単調'):
            with clock.frame(0):
                pass
    finally:
        owner._match_end_detector.close()


def test_install_without_pair_detector_is_noop() -> None:
    owner = SimpleNamespace(_match_end_detector=object())
    original = owner._match_end_detector
    assert install(owner) is None
    assert owner._match_end_detector is original

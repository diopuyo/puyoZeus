"""実機の代わりに同じ画像を60秒返し、公開状態・再接続・状態記録を検査する。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.phase_j import live_capture_reconnect as rc, live_device, live_frozen_input as frozen
from src.phase_j.live_input_guard import FrameContinuity
from src.phase_j import live_speed
from src.phase_j.launcher import build_pipeline_config, parse_user_config
from src.phase_j.live_publish import input_hold
from tests.test_live_capture_reconnect import Clock, FakeCamera

SIZE = (32, 18)
FLAGS = ('live_frozen_display', 'live_frozen_reconnect', 'live_input_state_log')
FREEZE_SEC = 60


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


@pytest.mark.parametrize('enabled', [False, True])
def test_frozen_source(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enabled: bool) -> None:
    for key in FLAGS:
        monkeypatch.setenv('PUYO_' + key.upper(), str(int(enabled)))
    monkeypatch.setenv(rc.FLAG_ENV, '1')
    monkeypatch.setenv(rc.OUTPUT_ENV, str(tmp_path))
    monkeypatch.setattr(live_device, 'NATIVE_SIZE', SIZE)
    clock = Clock()
    image = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    statuses: list[tuple[float, str]] = []
    cameras: list[FakeCamera] = []

    def read() -> tuple[bool, np.ndarray]:
        if clock.now >= FREEZE_SEC:
            image[0, 0, 0] ^= 1
        return True, image

    def open_camera(*args: Any) -> FakeCamera:
        camera = FakeCamera()
        monkeypatch.setattr(camera, 'read', read)
        cameras.append(camera)
        return camera

    source = live_device.DirectShowSource(live_device.DeviceConfig('fake', 0), FREEZE_SEC + 2,
        lambda: None, open_camera, lambda frame: True, clock, clock.sleep,
        lambda phase: statuses.append((clock.now, phase)))
    stamps = [frame.captured_at for frame in source]
    assert stamps[-1] >= FREEZE_SEC + 1
    phase = 'frozen' if enabled else 'verifying'
    assert all(value == phase for stamp, value in statuses if stamp < FREEZE_SEC)
    assert statuses[0][0] == pytest.approx(1, abs=live_device.READ_RETRY_SEC)
    attempts = [row for row in rows(tmp_path / rc.LOG_FILE) if row['event'] == rc.EVENT_ATTEMPT]
    assert len(attempts) == (4 if enabled else 0)
    assert len(cameras) == len(attempts) + 1 and all(c.released for c in cameras)
    assert (tmp_path / frozen.STATE_LOG).exists() == enabled
    if enabled:
        assert all(row['reason'] == 'frozen' for row in attempts)
        times = [row['at_mono'] for row in attempts]
        assert times[0] == pytest.approx(10, abs=live_device.READ_RETRY_SEC)
        assert all(b - a >= rc.OPEN_RETRY_INTERVAL_SEC for a, b in zip(times, times[1:]))
        assert [r['reason'] for r in rows(tmp_path / frozen.STATE_LOG)] == [
            'ready', 'repeated', 'recovery_wait', 'ready']


def test_read_failure_size_and_gap(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in FLAGS:
        monkeypatch.setenv('PUYO_' + key.upper(), '1')
    monkeypatch.setenv(rc.OUTPUT_ENV, str(tmp_path))
    guard, continuity = frozen.FrozenInput(), FrameContinuity(1.)
    image = np.zeros((18, 32, 3), np.uint8)
    for stamp, size, ok in [(0, SIZE, True), (1, (64, 36), True), (2, None, False),
                             (11, None, False), (12, SIZE, True), (13, SIZE, True)]:
        ready = ok and continuity.ready(image, size, stamp)
        assert not guard.observe(continuity, ready, ok, ok, stamp)
        assert (guard.reason == 'repeated') == (stamp == 13)
    events = rows(tmp_path / frozen.STATE_LOG)
    assert [r['reason'] for r in events] == ['ready', 'wrong_size', 'read_failed', 'recovery_wait', 'repeated']
    assert events[2]['read_ok'] is False and events[2]['repeated_sec'] == 0
    assert events[-1]['repeated_sec'] == 1


def test_public_hold() -> None:
    payload = {'display': {}}
    input_hold(payload, dict(t_sec=1., input_calibration=dict(phase='frozen', progress=0)), 1., None)
    assert payload['display']['input_status'] == 'frozen'
    assert payload['display']['message'] == '映像が止まっています（ゲーム機・キャプチャの画面を確認してください）'

@pytest.mark.parametrize('key', FLAGS)
def test_launcher_delivery(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, key: str) -> None:
    monkeypatch.setattr(live_speed.os, 'environ', {})
    settings = dict(source='dshow', device_name='OBS Virtual Camera', device_index=3)
    for enabled in (True, False):
        settings[key] = enabled
        config = build_pipeline_config(parse_user_config(settings, tmp_path))
        assert (key in config) == enabled
        opts = argparse.Namespace(source='dshow', cpu_threads=1, output=tmp_path, **{key: enabled})
        live_speed.configure(opts, argparse.ArgumentParser())
        receipt = json.loads((tmp_path / live_speed.TRIAL_FLAGS_FILE).read_text(encoding='utf-8'))
        guard = frozen.FrozenInput()
        assert (guard.display, guard.reconnector is not None, guard.path is not None) == tuple(
            enabled and flag == key for flag in FLAGS)
        if enabled:
            assert receipt['input_guard'][key] == dict(enabled=True, env='1')
        else:
            assert 'input_guard' not in receipt


def test_log_size_and_archive(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from src.phase_j.distribution_output import prepare_output
    output = tmp_path / 'output'
    output.mkdir()
    monkeypatch.setenv(rc.OUTPUT_ENV, str(output))
    monkeypatch.setenv('PUYO_LIVE_INPUT_STATE_LOG', '1')
    monkeypatch.setattr(frozen, 'MAX_LOG_BYTES', 300)
    guard, continuity = frozen.FrozenInput(), FrameContinuity(1.)
    for stamp in range(30):
        guard.observe(continuity, False, False, bool(stamp % 2), float(stamp))
    files = list(output.glob('*.jsonl'))
    assert len(files) == 2 and all(path.stat().st_size <= 300 for path in files)
    assert rows(output / frozen.STATE_LOG)[-1]['at_mono'] == 29.
    prepare_output(tmp_path)
    assert not list(output.iterdir())
    assert len(list((tmp_path / 'output_history').glob('run-*/*.jsonl'))) == 2


def test_read_outage_keeps_old_reconnect(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in FLAGS:
        monkeypatch.setenv('PUYO_' + key.upper(), '1')
    monkeypatch.setenv(rc.FLAG_ENV, '1')
    monkeypatch.setenv(rc.OUTPUT_ENV, str(tmp_path))
    monkeypatch.setattr(live_device, 'NATIVE_SIZE', SIZE)
    clock, statuses = Clock(), []
    cameras = [FakeCamera(outage=(1, 999)), FakeCamera()]
    for camera in cameras:
        camera.image = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    source = live_device.DirectShowSource(live_device.DeviceConfig('fake', 0), 11, lambda: None,
        lambda *args: cameras.pop(0), lambda image: True, clock, clock.sleep, statuses.append)
    assert list(source)
    assert statuses and set(statuses) == {'verifying'}
    attempts = [r for r in rows(tmp_path / rc.LOG_FILE) if r['event'] == rc.EVENT_ATTEMPT]
    assert len(attempts) == 1 and 'reason' not in attempts[0]
    assert [r['reason'] for r in rows(tmp_path / frozen.STATE_LOG)] == ['read_failed', 'ready']


def test_settings_frozen_notice(tmp_path: Path) -> None:
    from src.phase_j.distribution_runtime import DistributionRuntime
    runtime = DistributionRuntime(tmp_path)
    runtime.latest = dict(display=dict(input_status='frozen'))
    diagnostics = runtime.diagnostics()
    assert diagnostics['input']['reason'] == diagnostics['calibration'] == 'frozen'
    assert diagnostics['input']['message'].split(' / ') == [
        '映像が止まっています（ゲーム機・キャプチャの画面を確認してください）',
        'Video is frozen. Check the console or capture screen.']

def test_retry_backoff_and_second_freeze(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('PUYO_LIVE_FROZEN_RECONNECT', '1')
    guard, continuity = frozen.FrozenInput(), FrameContinuity(1.)
    image = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    attempts = []
    for stamp in range(260):
        if stamp in (211, 212, 213):
            image[0, 0, 0] ^= 1
        ready = continuity.ready(image, SIZE, stamp)
        if guard.observe(continuity, ready, True, True, stamp):
            guard.reconnector.record_attempt(True, stamp, reason='frozen')
            attempts.append(stamp)
    assert attempts == [10, 15, 25, 45, 85, 145, 205, 223, 228, 238, 258]

"""実機を使わず、OBS の映像ソース診断と待機中の状態表示を検証する。"""
from __future__ import annotations

import base64
import json
import threading
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import cv2
import numpy as np
import pytest

from src.phase_j import distribution_obs_diagnosis as obs
from src.phase_j import live_device
from src.phase_j.distribution_input import MESSAGES
from src.phase_j.distribution_obs import ObsAuthenticationError, VIRTUAL_CAMERA_SOURCE_WARNING
from src.phase_j.distribution_runtime import DistributionRuntime
from tests.phase_j.test_distribution_app import distribution

TARGET = '映像キャプチャデバイス'
OTHER = '映像キャプチャデバイス 2'
DEVICE = 'capture:usb#private-address'
OLD_DEVICE = 'camera:usb#old-private-address'
PASSWORD = 'fake-private-password'
COLLECTION = '試験のシーン'


class FakeObs:
    def __init__(self) -> None:
        self.devices = {TARGET: DEVICE, OTHER: 'another-device'}
        self.available = {DEVICE, 'another-device'}
        self.frames: dict[str, str] = {}
        self.filters: dict[str, list[dict[str, Any]]] = {}
        self.calls: list[str] = []
        self.closed = False

    def request(self, kind: str, **data: Any) -> dict[str, Any]:
        self.calls.append(kind)
        if kind == 'GetInputList':
            return dict(inputs=[dict(inputName=name, inputKind='dshow_input') for name in self.devices])
        if kind == 'GetInputSettings':
            return dict(inputSettings=dict(video_device_id=self.devices[data['inputName']]))
        if kind == 'GetInputPropertiesListPropertyItems':
            assert data['propertyName'] == 'video_device_id'
            return dict(propertyItems=[dict(itemValue=value, itemEnabled=True)
                                       for value in sorted(self.available)])
        if kind == 'GetSceneCollectionList':
            return dict(currentSceneCollectionName=COLLECTION)
        if kind == 'GetSourceScreenshot':
            if data['sourceName'] not in self.frames:
                raise ValueError('fake screenshot failure')
            return dict(imageData=self.frames[data['sourceName']])
        if kind == 'GetSourceFilterList':
            return dict(filters=self.filters.get(data['sourceName'], []))
        raise AssertionError(kind)

    def close(self) -> None:
        self.closed = True


def _image(colors: tuple[int, int]) -> str:
    frame = np.empty((1080, 1920, 3), np.uint8)
    frame[:, :960], frame[:, 960:] = colors
    ok, encoded = cv2.imencode('.jpg', frame)
    assert ok
    return 'data:image/jpeg;base64,' + base64.b64encode(encoded).decode('ascii')


@pytest.fixture
def fake_obs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[FakeObs, Path]:
    scenes = tmp_path / 'obs-studio' / 'basic' / 'scenes'
    scenes.mkdir(parents=True)
    monkeypatch.setenv('APPDATA', str(tmp_path))
    monkeypatch.setenv(obs.FLAG, '1')
    path = scenes / f'{COLLECTION}.json'
    path.write_text(json.dumps({'name': COLLECTION, 'virtual-camera': {'type2': 2, 'source': TARGET}}),
                    encoding='utf-8')
    client = FakeObs()
    monkeypatch.setattr(obs, 'ObsClient', lambda port, password, *, timeout: client)
    return client, path


def _color_filter(enabled: bool = True) -> dict[str, Any]:
    return dict(filterName='色補正', filterKind='color_filter_v2', filterEnabled=enabled)


@pytest.mark.parametrize('kind, ja, en', [
    ('missing_device', 'が使う機器が見つかりません', 'points to a missing device'),
    ('duplicate_device', 'が同じ機器を使っています', 'use the same device'),
    ('color_filter', 'フィルター「色補正」が有効です', 'Turn off “色補正”'),
])
def test_each_obs_diagnosis(fake_obs: tuple[FakeObs, Path], kind: str, ja: str, en: str) -> None:
    client, _ = fake_obs
    if kind == 'missing_device':
        client.devices[TARGET] = OLD_DEVICE
    if kind == 'duplicate_device':
        client.devices[OTHER] = DEVICE
    if kind == 'color_filter':
        client.filters[TARGET] = [_color_filter()]
    (finding,) = obs.diagnose(4455, PASSWORD)
    assert finding.kind == kind
    japanese, english = finding.message.split(' / ')
    assert TARGET in japanese and TARGET in english and ja in japanese and en in english
    assert all(secret not in finding.message for secret in (DEVICE, OLD_DEVICE, PASSWORD))
    assert client.closed and all(kind.startswith('Get') for kind in client.calls)


def test_prefers_game_to_another_visible_source(fake_obs: tuple[FakeObs, Path],
                                               waiting_worker: obs.ObsSourceDiagnosis,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = fake_obs
    game = 'ゲーム'
    client.devices[game] = 'game-device'
    client.available.add('game-device')
    client.frames.update({TARGET: _image((5, 5)), OTHER: _image((16, 220)), game: _image((140, 240))})
    monkeypatch.setattr(live_device, 'PuyoScreenVerifier', lambda: lambda frame: frame[0, 0, 0] > 100)
    waiting_worker.tick(0)
    waiting_worker.tick(3)
    waiting_worker.tick(13)
    (finding,) = waiting_worker.current()
    assert '→「ゲーム」' in finding.message


def test_scene_output_reuses_current_warning(fake_obs: tuple[FakeObs, Path]) -> None:
    client, path = fake_obs
    path.write_text('{"virtual-camera":{"type2":1,"scene":"配信用"}}', encoding='utf-8')
    assert obs.diagnose(4455, PASSWORD) == (obs.Finding('scene_output', VIRTUAL_CAMERA_SOURCE_WARNING),)
    assert 'GetSourceScreenshot' not in client.calls


def test_only_enabled_filters_on_output_source(fake_obs: tuple[FakeObs, Path]) -> None:
    client, _ = fake_obs
    client.filters = {TARGET: [_color_filter(False)], OTHER: [_color_filter()]}
    assert obs.diagnose(4455, PASSWORD) == ()


def _waiting(runtime: DistributionRuntime) -> None:
    runtime.settings.update(obs_enabled=True, obs_password=PASSWORD)
    runtime.input_waiting = True
    runtime.input_probe = dict(reason='not_game', message=MESSAGES['waiting'])
    runtime.logs.mkdir(exist_ok=True)


@pytest.fixture
def waiting_worker(fake_obs: tuple[FakeObs, Path], tmp_path: Path) -> obs.ObsSourceDiagnosis:
    runtime = DistributionRuntime(tmp_path)
    _waiting(runtime)
    worker = runtime.obs_source_diagnosis
    assert worker is not None
    return worker


def test_blank_source_only_after_two_queries(fake_obs: tuple[FakeObs, Path],
                                            waiting_worker: obs.ObsSourceDiagnosis,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = fake_obs
    client.frames.update({TARGET: _image((0, 0)), OTHER: _image((16, 220))})
    checked: list[tuple[int, ...]] = []
    monkeypatch.setattr(live_device, 'PuyoScreenVerifier',
                        lambda: lambda frame: checked.append(frame.shape) or True)
    waiting_worker.tick(0)
    waiting_worker.tick(3)
    calls = list(client.calls)
    assert not waiting_worker.current() and not checked
    waiting_worker.tick(12)
    assert client.calls == calls and not waiting_worker.current()
    waiting_worker.tick(13)
    (finding,) = waiting_worker.current()
    assert finding.kind == 'blank_source'
    japanese, english = finding.message.split(' / ')
    assert f'→「ソース」→「{OTHER}」' in japanese
    assert f'→ Source → “{OTHER}”' in english
    assert checked == [(1080, 1920, 3)]


@pytest.mark.parametrize('picture_recovers', [True, False])
def test_dark_sample_waits_again_after_recovery_or_failed_screenshot(
        fake_obs: tuple[FakeObs, Path], waiting_worker: obs.ObsSourceDiagnosis,
        monkeypatch: pytest.MonkeyPatch, picture_recovers: bool) -> None:
    client, _ = fake_obs
    dark, picture = _image((0, 0)), _image((16, 220))
    client.frames.update({TARGET: dark, OTHER: picture})
    monkeypatch.setattr(live_device, 'PuyoScreenVerifier', lambda: lambda frame: True)
    waiting_worker.tick(0)
    waiting_worker.tick(3)
    assert not waiting_worker.current()
    if picture_recovers:
        client.frames[TARGET] = picture
    else:
        del client.frames[TARGET]
    waiting_worker.tick(13)
    assert not waiting_worker.current()
    client.frames[TARGET] = dark
    waiting_worker.tick(23)
    assert not waiting_worker.current()
    waiting_worker.tick(33)
    assert [row.kind for row in waiting_worker.current()] == ['blank_source']


def test_webcam_without_game_is_not_named(fake_obs: tuple[FakeObs, Path],
                                         waiting_worker: obs.ObsSourceDiagnosis,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = fake_obs
    webcam = 'Webcam (C920)'
    client.devices[webcam] = client.devices.pop(OTHER)
    client.frames.update({TARGET: _image((0, 0)), webcam: _image((16, 220))})
    monkeypatch.setattr(live_device, 'PuyoScreenVerifier', lambda: lambda frame: False)
    waiting_worker.tick(0)
    waiting_worker.tick(3)
    assert not waiting_worker.current()
    waiting_worker.tick(13)
    (finding,) = waiting_worker.current()
    assert finding.kind == 'blank_source'
    japanese, english = finding.message.split(' / ')
    assert TARGET in japanese and TARGET in english
    assert 'ゲーム機の出力' in japanese and 'Check the console output' in english
    assert webcam not in finding.message and '→' not in finding.message


def test_blank_confirmation_is_per_output_source(fake_obs: tuple[FakeObs, Path],
                                                  waiting_worker: obs.ObsSourceDiagnosis,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    client, path = fake_obs
    game = 'ゲーム'
    client.devices[game] = 'game-device'
    client.available.add('game-device')
    dark = _image((0, 0))
    client.frames.update({TARGET: dark, OTHER: dark, game: _image((16, 220))})
    monkeypatch.setattr(live_device, 'PuyoScreenVerifier', lambda: lambda frame: True)
    waiting_worker.tick(0)
    waiting_worker.tick(3)
    path.write_text(json.dumps({'virtual-camera': {'type2': 2, 'source': OTHER}}), encoding='utf-8')
    waiting_worker.tick(13)
    assert not waiting_worker.current()
    waiting_worker.tick(23)
    (finding,) = waiting_worker.current()
    assert f'出力先「{OTHER}」' in finding.message


def test_state_orders_issues_and_logs_changes(fake_obs: tuple[FakeObs, Path],
                                              distribution: tuple[DistributionRuntime, str],
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = fake_obs
    runtime, url = distribution
    _waiting(runtime)
    client.devices.update({OTHER: DEVICE, '旧カメラ': OLD_DEVICE})
    client.frames.update({TARGET: _image((0, 0)), OTHER: _image((16, 220))})
    client.filters[TARGET] = [_color_filter()]
    monkeypatch.setattr(live_device, 'PuyoScreenVerifier', lambda: lambda frame: True)
    worker = runtime.obs_source_diagnosis
    assert worker is not None
    worker.tick(0)
    worker.tick(2)
    assert not client.calls
    worker.tick(3)
    assert [row.kind for row in worker.current()] == ['missing_device', 'duplicate_device', 'color_filter']
    calls = list(client.calls)
    worker.tick(12)
    assert client.calls == calls
    worker.tick(13)
    with urlopen(url + '/api/state') as response:
        state = json.load(response)
    probe = state['diagnostics']['input']
    assert [item['kind'] for item in probe['obs_source_diagnosis']] == [
        'missing_device', 'duplicate_device', 'blank_source', 'color_filter']
    assert probe['message'] == probe['obs_source_diagnosis'][0]['message']
    assert probe['reason'] == 'not_game'
    with urlopen(url + '/latest') as response:
        assert json.load(response)['display']['obs_source_notice'] == probe['message']
    worker.tick(23)
    lines = (runtime.logs / 'runtime.log').read_text(encoding='utf-8').splitlines()
    assert len(lines) == 2
    assert lines[0].endswith('missing_device, duplicate_device, color_filter')
    assert lines[1].endswith('missing_device, duplicate_device, blank_source, color_filter')
    assert all(secret not in json.dumps(state) + ''.join(lines) for secret in (DEVICE, OLD_DEVICE, PASSWORD))


@pytest.mark.parametrize('failure', ['offline', 'password', 'scene_missing', 'scene_invalid', 'screenshot'])
def test_failures_keep_input_wait_and_allow_ready(fake_obs: tuple[FakeObs, Path], tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    client, path = fake_obs
    runtime = DistributionRuntime(tmp_path)
    _waiting(runtime)
    before = runtime.diagnostics()['input']
    if failure in ('offline', 'password'):
        error = OSError('fake offline') if failure == 'offline' else ObsAuthenticationError('fake password')

        def fail(port: int, password: str, *, timeout: float) -> FakeObs:
            raise error

        monkeypatch.setattr(obs, 'ObsClient', fail)
    if failure == 'scene_missing':
        path.unlink()
    if failure == 'scene_invalid':
        path.write_text('{', encoding='utf-8')
    if failure == 'screenshot':
        client.frames[OTHER] = _image((16, 220))
    worker = runtime.obs_source_diagnosis
    assert worker is not None
    worker.tick(0)
    worker.tick(3)
    assert runtime.diagnostics()['input'] == before
    assert runtime.input_waiting and not runtime.error and not runtime.cancel_start.is_set()
    assert not (runtime.logs / 'runtime.log').exists()
    runtime.input_probe = dict(reason='ready', message=MESSAGES['ready'])
    assert runtime.diagnostics()['input']['message'] == MESSAGES['ready']


def test_ready_while_obs_request_is_pending(fake_obs: tuple[FakeObs, Path], tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = fake_obs
    client.devices[TARGET] = OLD_DEVICE
    runtime = DistributionRuntime(tmp_path)
    _waiting(runtime)
    started, release = threading.Event(), threading.Event()
    connect_requests = client.request

    def request(kind: str, **data: Any) -> dict[str, Any]:
        started.set()
        assert release.wait(5)
        return connect_requests(kind, **data)

    monkeypatch.setattr(client, 'request', request)
    worker = runtime.obs_source_diagnosis
    assert worker is not None
    worker.tick(0)
    thread = threading.Thread(target=worker.tick, args=(3,), daemon=True)
    thread.start()
    try:
        assert started.wait(5)
        assert runtime.diagnostics()['input']['message'] == MESSAGES['waiting']
        runtime.input_probe = dict(reason='ready', message=MESSAGES['ready'])
        assert runtime.diagnostics()['input']['message'] == MESSAGES['ready']
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and not worker.current()


def test_disabled_leaves_waiting_state_unchanged(fake_obs: tuple[FakeObs, Path], tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = fake_obs
    client.devices[TARGET] = OLD_DEVICE
    monkeypatch.setenv(obs.FLAG, '0')
    runtime = DistributionRuntime(tmp_path)
    _waiting(runtime)
    assert runtime.obs_source_diagnosis is None
    assert runtime.diagnostics()['input'] is runtime.input_probe
    assert not client.calls and not (runtime.logs / 'runtime.log').exists()


@pytest.mark.parametrize('enabled, reason, expected', [
    (False, 'not_game', False), (True, 'ready', False), (True, 'wrong_size', False),
    (True, 'unavailable', True), (True, 'no_input', True),
])
def test_only_checks_obs_when_enabled_and_waiting(fake_obs: tuple[FakeObs, Path], tmp_path: Path,
                                                  enabled: bool, reason: str, expected: bool) -> None:
    client, _ = fake_obs
    runtime = DistributionRuntime(tmp_path)
    _waiting(runtime)
    runtime.settings['obs_enabled'] = enabled
    runtime.input_probe = dict(reason=reason)
    worker = runtime.obs_source_diagnosis
    assert worker is not None
    worker.tick(0)
    worker.tick(3)
    assert bool(client.calls) == expected


def test_matches_saved_scene_collection_name(fake_obs: tuple[FakeObs, Path]) -> None:
    client, path = fake_obs
    saved = path.with_name('obs_collection_2.json')
    path.rename(saved)
    path.write_text('{"name":"別のコレクション","virtual-camera":{"type2":1}}', encoding='utf-8')
    client.filters[TARGET] = [_color_filter()]
    assert [row.kind for row in obs.diagnose(4455, PASSWORD)] == ['color_filter']

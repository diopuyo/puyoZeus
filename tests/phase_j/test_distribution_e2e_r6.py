"""6回目の修正を模擬プロセスと合成画像だけで確認する。"""
from contextlib import closing
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from playwright.sync_api import Browser

from src.phase_j.distribution_runtime import DistributionRuntime
from src.phase_j import distribution_runtime as module
from src.phase_j.distribution_input import discover, marker_image, MESSAGES
from src.phase_j.live_device import DirectShowSource, VERIFY_PERIOD_SEC
from tests.phase_j.test_distribution_app import distribution
from tests.phase_j.test_overlay_browser import browser


def dead_child() -> Mock:
    return Mock(stdout=BytesIO(b'synthetic crash\n'), wait=Mock(return_value=1), poll=Mock(return_value=1))


def test_restart_limit_and_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = DistributionRuntime(tmp_path)
    clock, delays, launches = [0.0], [], []
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(runtime.cancel_start, 'wait', lambda delay: delays.append(delay) or False)
    monkeypatch.setattr(runtime, 'start', lambda: launches.append(True))
    runtime.settings['auto_input'] = False
    for _ in range(module.RESTART_LIMIT + 1):
        runtime.child = dead_child()
        runtime.latest = dict(display=dict(input_status='ready'))
        runtime._watch_child(runtime.child)
    assert len(launches) == 3 and delays == [5, 10, 15]
    assert runtime.error['type'] == 'abnormal_exit' and not runtime.restarting
    log = (runtime.logs / 'runtime.log').read_text('utf-8')
    assert log.count('reason=abnormal_exit') == 4 and 'allowed=False' in log
    clock[0] = module.RESTART_WINDOW_SECONDS
    runtime.child = dead_child()
    runtime._watch_child(runtime.child)
    assert len(launches) == 4 and len(runtime.restart_times) == 1
    assert runtime.restarting and not runtime.error
    runtime.accept_snapshot(dict(display=dict(input_status='ready')))
    assert not runtime.restarting


@pytest.mark.parametrize('during_wait', [False, True])
def test_stop_prevents_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, during_wait: bool) -> None:
    runtime = DistributionRuntime(tmp_path)
    child = dead_child()
    runtime.child = child
    launch = Mock()
    monkeypatch.setattr(runtime, 'start', launch)
    if during_wait:
        monkeypatch.setattr(runtime.cancel_start, 'wait', lambda delay: runtime.stop(final=False) or True)
    else:
        runtime.stop(final=False)
    runtime._watch_child(child)
    assert launch.call_count == 0 and not runtime.restarting and not runtime.error


def test_stale_child_cannot_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = DistributionRuntime(tmp_path)
    runtime.child = Mock()
    launch = Mock()
    monkeypatch.setattr(runtime, 'start', launch)
    runtime._watch_child(dead_child())
    assert not runtime.restart_times and launch.call_count == 0


def test_restart_creates_new_analysis_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = DistributionRuntime(tmp_path)
    runtime.settings['auto_input'] = False
    runtime.child = dead_child()
    replacement = Mock()
    replacement.poll.return_value = None
    monkeypatch.setattr(runtime.cancel_start, 'wait', lambda delay: False)
    monkeypatch.setattr(runtime, 'preview_environment', lambda: {})
    monkeypatch.setattr(module, 'distribution_user_config', lambda *args: {})
    monkeypatch.setattr(module, 'prepare_output', lambda *args: None)
    monkeypatch.setattr(module, 'create_job', lambda: None)
    monkeypatch.setattr(module, 'assign_job', lambda *args: None)
    monkeypatch.setattr(module.threading, 'Thread', Mock())
    spawn = Mock(return_value=replacement)
    monkeypatch.setattr(module.subprocess, 'Popen', spawn)
    runtime._watch_child(runtime.child)
    assert runtime.child is replacement and spawn.call_count == 1
    assert 'src.phase_j.launcher' in spawn.call_args.args[0]
    assert not runtime.error and runtime.restarting


def test_feedback_blocks_accepted_frames_then_recovers(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.phase_j.live_device import DeviceConfig, FrameContinuity
    from tests.phase_j.test_dshow_color import FakeDevice
    import time
    # 実時間の切れ目で入力を変えると、非同期の検査が目印を一度も見ないことがある。
    deadline_sec = 10
    required_hold_reads = 2
    statuses: list[str] = []
    clean = np.zeros((1080, 1920, 3), dtype=np.uint8)
    marked = clean.copy()
    marker = marker_image()
    marked[20:20 + marker.shape[0], 948:948 + marker.shape[1]] = marker
    device = FakeDevice(clean)
    marking = False

    def read() -> tuple[bool, np.ndarray]:
        hold_reads = statuses.count('overlay_feedback')
        return True, marked if marking and hold_reads < required_hold_reads else clean

    device.read = read
    monkeypatch.setenv('PUYO_LIVE_VERIFY_ASYNC', '0')
    monkeypatch.setenv('PUYO_LIVE_ASYNC_SCREEN_VERIFY', '0')
    monkeypatch.setattr(FrameContinuity, 'ready', lambda *args: True)
    source = DirectShowSource(DeviceConfig('synthetic', 0, color_correction='off'), deadline_sec,
        lambda: None, lambda *args: device, lambda image: True,
        time.perf_counter, time.sleep, on_status=statuses.append)
    with closing(iter(source)) as frames:
        assert np.array_equal(next(frames).image, clean)
        marking = True
        for frame in frames:
            if 'overlay_feedback' in statuses:
                assert statuses.count('overlay_feedback') >= required_hold_reads
                assert np.array_equal(frame.image, clean)
                break
        else:
            pytest.fail(f'回り込みの保留から復帰しなかった: {statuses[-3:]}')
    assert device.released


def test_feedback_on_accepted_synthetic_input() -> None:
    import time
    from src.phase_j.live_device import DeviceConfig
    source = DirectShowSource(DeviceConfig('synthetic', 0), 0, lambda: None)
    source.on_status, source.sleep = Mock(), Mock()
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    marker = marker_image()
    image[20:20 + marker.shape[0], 948:948 + marker.shape[1]] = marker
    def wait_result(stamp: float) -> None:
        deadline = time.perf_counter() + 3
        while source._feedback_worker.result(stamp)[1] != stamp and time.perf_counter() < deadline:
            time.sleep(.01)
        assert source._feedback_worker.result(stamp)[1] == stamp
    try:
        source._check_feedback(image, 0)
        wait_result(0)
        assert source._hold_input(True, True, image, 0, Mock(), 0, Mock())
        source.on_status.assert_called_with('overlay_feedback')
        clean = np.zeros_like(image)
        source._check_feedback(clean, VERIFY_PERIOD_SEC)
        wait_result(VERIFY_PERIOD_SEC)
        assert not source._hold_input(True, True, clean, VERIFY_PERIOD_SEC, Mock(), 0, Mock())
    finally:
        source._close_feedback()


@pytest.mark.parametrize('name', ['HD Webcam', 'OBS Virtual Camera'])
def test_wrong_size_guidance(name: str) -> None:
    result = discover([dict(index=0, name=name)], lambda index: dict(reason='wrong_size'))
    assert result['reason'] == 'wrong_size'
    if name == 'OBS Virtual Camera':
        assert result['message'] == MESSAGES['wrong_size']
    else:
        assert name in result['message'] and 'Select OBS Virtual Camera' in result['message']
        assert 'ゲームの映像ではないようです' in result['message'] and '1920' not in result['message']


def test_feedback_diagnostics_clear(tmp_path: Path) -> None:
    runtime = DistributionRuntime(tmp_path)
    runtime.input_probe = dict(reason='ready', message=MESSAGES['ready'])
    runtime.accept_snapshot(dict(display=dict(input_status='overlay_feedback')))
    assert runtime.diagnostics()['input']['message'] == MESSAGES['feedback']
    runtime.accept_snapshot(dict(display=dict(input_status='ready')))
    assert runtime.diagnostics()['input']['reason'] == 'ready'


@pytest.mark.parametrize('language', ['ja', 'en'])
@pytest.mark.parametrize('restarting', [False, True])
def test_recovery_and_feedback_labels(distribution: tuple, browser: Browser, language: str, restarting: bool) -> None:
    _, url = distribution
    page = browser.new_page()
    page.goto(url + '/settings')
    page.locator('#tab-other').click()
    page.locator('[name=language]').select_option(language)
    state = dict(running=True, settings=dict(device_name='synthetic'),
        diagnostics=dict(restarting=restarting, calibration='overlay_feedback',
        input=dict(reason='feedback', message=MESSAGES['feedback'])))
    rendered = page.evaluate('''state=>{window.renderDistributionUX(state);return [
        document.getElementById('runtime-state').textContent,
        document.getElementById('app-notice').textContent]}''', state)
    expected = (['Waiting for a match', 'Restarting analysis'] if language == 'en'
                else ['試合待ち', '解析を再開しています'])
    if restarting:
        assert rendered[0] == expected[0]
        assert ('step ②' if language == 'en' else '手順②') in rendered[1]
    else:
        assert rendered[0] == ('Needs attention' if language == 'en' else '要対応')
        assert ('Overlay detected' if language == 'en' else '表示が映り込んでいます') in rendered[1]
    page.close()

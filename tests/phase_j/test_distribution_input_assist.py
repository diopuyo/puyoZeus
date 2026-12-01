"""実機を使わず入力・OBS・通知・再起動の境界を確かめる。"""
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.phase_j.distribution_assist import Assist, Notices, ObsMonitor
from src.phase_j.live_assist_signal import InputSignal
from src.phase_j.live_device import DeviceConfig, DirectShowSource
from tests.test_live_capture_reconnect import FakeCamera


@pytest.fixture
def assist(tmp_path: Path) -> Assist:
    rt = SimpleNamespace(root=tmp_path, settings={}, child=Mock(), control_lock=threading.RLock(),
                         latest={}, input_probe={}, stopping=False, input_waiting=False,
                         restart_times=[], os_language='ja', stop=Mock(), request_start=Mock(),
                         _terminate_stalled_child=Mock(return_value=True))
    rt.child.poll.return_value = None
    app = Assist(rt)
    app.directory.mkdir()
    return app


def row(app: Assist, now: float, reason: str, playing: bool = False) -> None:
    (app.directory/'input.json').write_text(json.dumps(dict(at=now, since=0, reason=reason,
                                                            playing=playing)), encoding='ascii')


@pytest.mark.parametrize('reason', ['read_failed', 'wrong_size', 'repeated'])
def test_input_notice_episode(assist: Assist, reason: str) -> None:
    notices = Notices()
    for now in range(20):
        row(assist, now, reason)
        view, faults = assist.inspect(now)
        assert faults == {reason} and view['seconds'] == now
        assert notices.update(faults, now, False) == ([reason] if now == 8 else [])
    row(assist, 20, 'ready')
    view, faults = assist.inspect(20)
    assert view['recognition'] == 'waiting' and not faults
    assert notices.update(faults, 20, True) == ['restored']
    assert not notices.update(faults, 21, True)


def test_stalled_requires_flow_and_game(assist: Assist) -> None:
    row(assist, 0, 'ready', True)
    assist.tick(30)
    assert not assist.runtime._terminate_stalled_child.called
    (assist.directory/'arrival.json').write_text('{"at":30}')
    row(assist, 0, 'ready', False)
    assist.tick(30)
    assert not assist.runtime._terminate_stalled_child.called
    row(assist, 0, 'ready', True)
    assist.tick(30)
    assist.tick(31)
    assist.runtime._terminate_stalled_child.assert_called_once_with(assist.runtime.child,'recognition_stalled',30)


def test_obs_stream_and_camera(assist: Assist) -> None:
    client = Mock()
    state = {'GetStreamStatus': True, 'GetVirtualCamStatus': True}
    client.request.side_effect = lambda kind: {'outputActive': state[kind]}
    assist.obs = ObsMonitor(Mock(return_value=client))
    sent = []
    assist.notify = sent.append
    assist.tick(0)
    assist.obs.connect.assert_not_called()
    assist.runtime.settings.update(obs_enabled=True,obs_password='test',obs_port=1)
    for now in (1,19,20,21,22):
        assist.tick(now)
    assert len(sent)==1 and '未準備' in sent[0]
    row(assist,23,'ready')
    assist.tick(23)
    assert len(sent)==2 and '復帰' in sent[-1]
    state['GetVirtualCamStatus'] = False
    assist.tick(25)
    assist.tick(26)
    assert len(sent)==3 and '仮想カメラ' in sent[-1]
    assist.obs.connect.assert_called_once()


def test_obs_failure_backoff() -> None:
    connect = Mock(side_effect=OSError)
    obs = ObsMonitor(connect)
    settings = dict(obs_enabled=True,obs_port=1,obs_password='test')
    for now in range(121):
        obs.poll(settings,now)
    assert connect.call_count==2


def test_one_click_actions(assist: Assist, monkeypatch: pytest.MonkeyPatch) -> None:
    for key,value in assist.environment().items():
        monkeypatch.setenv(key,value)
    source = DirectShowSource(DeviceConfig('fake',0), 10, lambda:None)
    source._capture = Mock(return_value=FakeCamera())
    source._buffered_capture = False
    old = FakeCamera()
    assist.action('video')
    new = source._maintain(old,0,0)
    assert old.released and new is source._capture.return_value
    assert source._maintain(new,0,1) is new
    assist.action('recognition')
    assist.runtime.stop.assert_called_once_with(final=False)
    assist.runtime.request_start.assert_called_once()


def test_reopen_limit_and_reset(assist: Assist, monkeypatch: pytest.MonkeyPatch) -> None:
    for key,value in assist.environment().items():
        monkeypatch.setenv(key,value)
    source = DirectShowSource(DeviceConfig('fake',0), 10, lambda:None)
    source._buffered_capture = False
    source._capture = Mock(side_effect=FakeCamera)
    camera = FakeCamera()
    for now in range(10):
        source._assist.observe('repeated',False,now)
        camera = source._maintain(camera,0,now,True)
    assert source._capture.call_count == 6
    source._assist.observe('ready',True,10)
    source._maintain(camera,0,20,True)
    assert source._capture.call_count == 7

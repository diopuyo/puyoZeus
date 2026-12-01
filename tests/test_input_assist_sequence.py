"""入力ループから窓・通知まで同じ時計で再生し、実機には接続しない。"""
from io import BytesIO
from pathlib import Path
import sys
from types import SimpleNamespace
import threading
from unittest.mock import Mock, call
import json

import numpy as np
import pytest

from src.phase_j import live_device
from src.phase_j.distribution_assist import Assist
from src.phase_j.live_assist_signal import DIRECTORY_ENV
from tests.test_live_capture_reconnect import Clock, FakeCamera


def test_freeze_reopen_then_recover(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clock = Clock()
    rt = SimpleNamespace(root=tmp_path, settings={}, child=Mock(), latest={}, restart_times=[],
                         stopping=False, input_waiting=False, input_probe={}, os_language='ja',
                         control_lock=threading.RLock())
    rt.child.poll.return_value = None
    assist = Assist(rt)
    assist.directory.mkdir()
    monkeypatch.setenv(DIRECTORY_ENV, str(assist.directory))
    monkeypatch.setattr('src.phase_j.live_assist_signal.time.monotonic', clock)
    monkeypatch.setattr(live_device,'NATIVE_SIZE',(32,18))
    image = np.zeros((18,32,3),np.uint8)
    notices, attempts = [], []
    assist.notify = notices.append

    def open_camera(*args: object) -> FakeCamera:
        attempts.append(clock())
        camera = FakeCamera()
        def read() -> tuple[bool,np.ndarray]:
            if clock() >= 18:
                image[0,0,0] ^= 1
            return True,image
        camera.read = read
        return camera

    def observe(phase: str) -> None:
        assist.tick(clock())
        if phase == 'verifying' and 12 <= clock() <= 14:
            assert assist.view['video']=='repeated' and assist.view['attempts']==1

    source = live_device.DirectShowSource(live_device.DeviceConfig('fake',0), 22, lambda:None,
                                          open_camera,lambda image:True,clock,clock.sleep,observe)
    # 仮想時計の取得は同期。独立した取得の心拍は見張りの別試験で検査する。
    source._buffered_capture = False
    for frame in source:
        assist.tick(clock())
    assert len(attempts)==3
    assert attempts[1:] == pytest.approx([10,15],abs=.15)
    assert len(notices)==2 and '止まって' in notices[0] and '復帰' in notices[1]


def test_menu_and_window_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.phase_j import distribution_tray as tray
    from src.phase_j.distribution_http import DistributionHandler
    from PIL import Image
    menu = Mock()
    menu.MenuItem.side_effect = lambda title, action, **kwargs: (title, action)
    monkeypatch.setitem(sys.modules,'pystray',menu)
    monkeypatch.setattr(tray,'os',SimpleNamespace(name='nt'))
    monkeypatch.setattr(tray,'threading',Mock())
    monkeypatch.setattr(Image,'open',Mock())
    rt = SimpleNamespace(port=1,assist=Mock())
    icon = tray.start_tray(rt,Mock())
    for title,action in menu.Menu.call_args.args:
        if title.startswith(('映像','認識')):
            action()
    handler = object.__new__(DistributionHandler)
    handler.runtime = rt
    for kind in ('video','recognition'):
        assert handler.action('/api/recover/'+kind,{}) == {'accepted':True}
    assert rt.assist.action.call_args_list == [call('video'),call('recognition')]*2
    rt.assist.notify('入力が復帰しました')
    icon.notify.assert_called_once_with('入力が復帰しました','puyoZeus Live')
    rt.assist=None
    with pytest.raises(ValueError,match='Unknown action'):
        handler.action('/api/recover/video',{})


def test_dead_launcher_restarts_with_limit(tmp_path: Path,monkeypatch: pytest.MonkeyPatch) -> None:
    from src.phase_j.distribution_runtime import DistributionRuntime, RESTART_LIMIT
    rt=DistributionRuntime(tmp_path)
    rt.assist=Assist(rt)
    wait=Mock()
    monkeypatch.setattr(rt,'_wait_for_input',wait)
    monkeypatch.setattr(rt.cancel_start,'wait',Mock(return_value=False))
    monkeypatch.setattr(rt,'record_failure',Mock())
    for _ in range(RESTART_LIMIT+1):
        child=Mock(stdout=BytesIO())
        child.poll.return_value=child.wait.return_value=0
        rt.child=child
        rt._watch_child(child)
    assert wait.call_count==RESTART_LIMIT
    assert [c.args[0] for c in rt.cancel_start.wait.call_args_list]==[5,10,15]
    rt.record_failure.assert_called_once()
    assert 'allowed=False' in (rt.logs/'runtime.log').read_text(encoding='utf-8')


def test_heartbeat_or_publication_suppresses_restart(tmp_path: Path) -> None:
    rt=SimpleNamespace(root=tmp_path,child=Mock(),settings={},control_lock=threading.RLock(),
                       latest={},stopping=False,input_waiting=False,input_probe={},restart_times=[])
    rt.child.poll.return_value=None
    assist=Assist(rt)
    assist.directory.mkdir()
    (assist.directory/'arrival.json').write_text('{"at":100}')
    (assist.directory/'input.json').write_text(json.dumps(dict(at=100,reason='ready',playing=True,play_since=1)))
    assert 'stalled' in assist.inspect(100)[1]
    (assist.directory/'recognition.json').write_text('{"at":99}')
    assert not assist.inspect(100)[1]
    (assist.directory/'recognition.json').unlink()
    assist.last_publish=99
    assert not assist.inspect(100)[1]


def test_auth_failure_waits_for_new_settings() -> None:
    from src.phase_j.distribution_assist import ObsMonitor
    from src.phase_j.distribution_obs import ObsAuthenticationError
    connect=Mock(side_effect=ObsAuthenticationError())
    obs=ObsMonitor(connect)
    settings=dict(obs_enabled=True,obs_port=4455,obs_password='test')
    for t in (0,5,120,600):
        obs.poll(settings,t)
    assert connect.call_count==1
    obs.poll(dict(settings,obs_password='changed'),601)
    assert connect.call_count==2


def test_failed_restart_is_bounded(tmp_path: Path) -> None:
    rt=SimpleNamespace(root=tmp_path,child=Mock(),restart_times=[],_terminate_stalled_child=Mock(return_value=False))
    assist=Assist(rt)
    times=[]
    for now in range(100):
        view=dict(recognition='stalled',ready=False,stalled_seconds=30+now)
        previous=rt._terminate_stalled_child.call_count
        assist.recover_stall(view,now)
        if rt._terminate_stalled_child.call_count!=previous:
            times.append(now)
    assert times==[0,5,15] and view['restarts']==3


def test_independent_capture_heartbeat(tmp_path: Path,monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DIRECTORY_ENV,str(tmp_path))
    camera=FakeCamera()
    camera.read=lambda:(True,np.zeros((18,32,3),np.uint8))
    source=live_device.DirectShowSource(live_device.DeviceConfig('fake',0),10,lambda:None,
                                        lambda *args:camera)
    buffered=source._capture()
    try:
        assert buffered.isOpened() and buffered.read()[0]
        assert json.loads((tmp_path/'arrival.json').read_text())['at']>0
    finally:
        buffered.release()
    assert camera.released


def test_recognition_heartbeat_follows_success(tmp_path: Path,monkeypatch: pytest.MonkeyPatch) -> None:
    from src.phase_j.live_assist_signal import with_recognition_heartbeat
    recognize=Mock(side_effect=[ValueError('failed'),42])
    monkeypatch.delenv(DIRECTORY_ENV,raising=False)
    assert with_recognition_heartbeat(recognize) is recognize
    monkeypatch.setenv(DIRECTORY_ENV,str(tmp_path))
    wrapped=with_recognition_heartbeat(recognize)
    with pytest.raises(ValueError):
        wrapped(None,None)
    assert not (tmp_path/'recognition.json').exists()
    assert wrapped(None,None)==42
    assert json.loads((tmp_path/'recognition.json').read_text())['at']>0


def test_overlapping_faults_share_one_notification() -> None:
    from src.phase_j.distribution_assist import Notices
    notices=Notices()
    assert notices.update({'camera','read_failed'},0,False)==['camera']
    assert not notices.update({'camera','read_failed'},8,False)
    assert notices.update({'camera','read_failed','unprepared'},20,False)==['unprepared']
    assert not notices.update({'camera','read_failed','unprepared'},21,False)
    assert notices.update(set(),22,True)==['restored']
    assert not notices.update(set(),23,True)

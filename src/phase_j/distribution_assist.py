"""入力の状態表示、通知の重複抑止、OBS の読み取り専用の見張り。"""
from __future__ import annotations

import json
import logging
import subprocess
import os
import time
from pathlib import Path
from typing import Any, Callable

from src import production_config
from .distribution_obs import ObsAuthenticationError, ObsClient
from .live_assist_signal import DIRECTORY_ENV, REOPEN_LIMIT

NOTICE_SECONDS = 8
STREAM_GRACE = 20
STALL_SECONDS = 30
FRESH_SECONDS = 4
OBS_POLL = 2
OBS_RETRY = 120

# アプリと通知で共有。overlay は各組の先頭の短文だけを使う。
COPY = {
    'repeated': ('映像が止まっています', 'Video frozen', 'ゲーム機のスリープと OBS のキャプチャ映像を確認してください。', 'Check console sleep and the capture source in OBS.'),
    'read_failed': ('映像が届いていません', 'No video input', 'OBS の仮想カメラを開始し、入力機器を確認してください。', 'Start OBS Virtual Camera and check the input device.'),
    'wrong_size': ('映像サイズが違います', 'Input size changed', '入力を 1920×1080 に設定してください。', 'Set the input to 1920×1080.'),
    'stalled': ('認識が止まっています', 'Analysis stalled', '続く場合は「認識をやり直す」を押してください。', 'If this persists, choose Restart analysis.'),
    'camera': ('仮想カメラが停止中', 'Virtual camera stopped', 'OBS の「仮想カメラ開始」を押してください。', 'Click Start Virtual Camera in OBS.'),
    'unprepared': ('配信の入力が未準備です', 'Stream input is not ready', 'OBS の映像と入力の状態を確認してください。', 'Check the OBS picture and video input status.'),
    'restored': ('入力が復帰しました', 'Input recovered', '', ''),
}


def enabled() -> bool:
    return os.getenv('PUYO_DISTRIBUTION_INPUT_ASSIST', str(int(production_config.DISTRIBUTION_INPUT_ASSIST))) == '1'


def read_signal(directory: Path, name: str) -> dict:
    try:
        return json.loads((directory / name).read_bytes())
    except (OSError, ValueError):
        return {}


class ObsMonitor:
    def __init__(self, connect: Callable = ObsClient) -> None:
        self.connect = connect
        self.client = self.key = self.live_since = None
        self.next_poll = 0.
        self.state = 'off'
        self.camera = self.camera_stopped = self.start_checked = self.unprepared = False

    def close(self) -> None:
        if self.client:
            try:
                self.client.close()
            except OSError:
                pass
        self.client = self.live_since = None
        self.camera = self.camera_stopped = self.start_checked = self.unprepared = False

    def poll(self, settings: dict, now: float) -> None:
        configured = settings.get('obs_enabled') and settings.get('obs_port')
        key = (settings['obs_port'], settings.get('obs_password', '')) if configured else None
        if key != self.key:
            self.close()
            self.key, self.next_poll = key, 0.
        if not key:
            self.state = 'off'
            return
        if now < self.next_poll:
            return
        try:
            self.client = self.client or self.connect(*key)
            stream = self.client.request('GetStreamStatus')
            live = stream['outputActive']
            camera = self.client.request('GetVirtualCamStatus')['outputActive']
            self.camera_stopped = bool(live and self.live_since is not None and not camera
                                       and (self.camera or self.camera_stopped))
            self.camera = camera
            if not live:
                self.start_checked = self.unprepared = False
            started = now - stream.get('outputDuration', 0) / 1000
            self.live_since = (started if self.live_since is None else self.live_since) if live else None
            self.state = 'streaming' if live else 'connected'
            self.next_poll = now + OBS_POLL
        except Exception as error:
            self.close()
            self.state = 'unavailable'
            self.next_poll = float('inf') if isinstance(error, ObsAuthenticationError) else now + OBS_RETRY


class Notices:
    def __init__(self) -> None:
        self.pending: dict[str, float] = {}
        self.sent: set[str] = set()

    def update(self, faults: set[str], now: float, recovered: bool) -> list[str]:
        due = set()
        for key in faults:
            start = self.pending.setdefault(key, now)
            delay = 0 if key in ('unprepared', 'camera', 'stalled') else NOTICE_SECONDS
            if key not in self.sent and now - start >= delay:
                due.add(key)
        self.pending = {k: v for k, v in self.pending.items() if k in faults}
        if not faults and recovered and self.sent:
            self.sent.clear()
            return ['restored']
        eligible = due if not self.sent else due.intersection({'camera', 'unprepared'})
        self.sent.update(due)
        for key in ('unprepared', 'camera', 'stalled', 'wrong_size', 'repeated', 'read_failed'):
            if key in eligible:
                return [key]
        return []


class Assist:
    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        self.directory = runtime.root / 'output'
        self.obs, self.notices = ObsMonitor(), Notices()
        self.view: dict = {}
        self.notify: Callable[[str], None] | None = None
        self.target: object = None
        self.restart_tries = 0
        self.next_retry = 0.
        self.last_publish = float('-inf')

    def environment(self) -> dict[str, str]:
        return {DIRECTORY_ENV: str(self.directory)}

    def action(self, kind: str) -> None:
        rt = self.runtime
        with rt.control_lock:
            if kind == 'recognition':
                if rt.input_waiting or (getattr(rt, 'restarting', False) and not rt.child):
                    return
                rt.stop(final=False)
                rt.request_start()
            elif kind == 'video':
                if rt.child and rt.child.poll() is None:
                    (self.directory / 'reopen').touch()
                else:
                    rt.request_start()
            else:
                raise ValueError('Unknown recovery action')

    def inspect(self, now: float) -> tuple[dict, set[str]]:
        from .distribution_runtime import RESTART_LIMIT
        rt = self.runtime
        active = rt.child is not None and rt.child.poll() is None and not rt.stopping
        row = read_signal(self.directory, 'input.json') if active else {}
        arrival = read_signal(self.directory, 'arrival.json') if active else {}
        reason = row.get('reason', 'checking')
        probe = rt.input_probe.get('reason')
        if not row and (rt.input_waiting or (not rt.stopping and not active)):
            reason = 'wrong_size' if probe == 'wrong_size' else 'read_failed' if probe in (
                'no_input', 'unavailable', 'obs_stopped', 'timeout') else 'checking'
        if active and rt.latest.get('display', {}).get('input_status') == 'obs_stopped':
            reason = 'read_failed'
        flowing = now - arrival.get('at', float('-inf')) <= FRESH_SECONDS
        age = now - row.get('at', now)
        progress = read_signal(self.directory, 'recognition.json') if row.get('playing') else {}
        last_progress = max(row.get('play_since', row.get('at', now)), progress.get('at', 0), self.last_publish)
        stalled = reason == 'ready' and row.get('playing') and flowing and now - last_progress >= STALL_SECONDS
        ready = reason == 'ready' and age <= FRESH_SECONDS and not stalled
        faults = {reason} if reason in ('repeated', 'wrong_size', 'read_failed') else set()
        if stalled:
            faults.add('stalled')
        live = self.obs.live_since
        if self.obs.camera_stopped:
            faults.add('camera')
        if live is not None and not self.obs.start_checked and now - live >= STREAM_GRACE:
            self.obs.start_checked, self.obs.unprepared = True, not ready
        if ready:
            self.obs.unprepared = False
        if self.obs.unprepared:
            faults.add('unprepared')
        view = dict(video='ready' if stalled else 'checking' if reason == 'ready' and not ready else reason,
                    recognition='stalled' if stalled else 'active' if ready and row.get('playing') else 'waiting',
                    obs=self.obs.state, virtual_camera=self.obs.camera if self.obs.client else None,
                    seconds=max(0, int(now - row.get('since', now))),
                    stalled_seconds=now - last_progress if stalled else 0,
                    attempts=row.get('attempts', 0), limit=REOPEN_LIMIT, ready=ready,
                    restarts=len(rt.restart_times), restart_limit=RESTART_LIMIT, faults=sorted(faults))
        primary = next((key for key in ('camera', 'stalled', 'wrong_size', 'repeated', 'read_failed', 'unprepared') if key in faults), None)
        view['headline'] = list(COPY[primary][:2]) if primary else []
        view['guidance'] = [list(COPY[key]) for key in sorted(faults)]
        return view, faults

    def recover_stall(self, view: dict, now: float) -> None:
        from .distribution_runtime import RESTART_DELAY_SECONDS, RESTART_LIMIT, RESTART_WINDOW_SECONDS
        rt = self.runtime
        if rt.child is not self.target or view['ready']:
            self.target, self.restart_tries, self.next_retry = rt.child, 0, 0.
        recent = sum(now - stamp < RESTART_WINDOW_SECONDS for stamp in rt.restart_times)
        view['restarts'] = recent + self.restart_tries
        if view['recognition'] != 'stalled' or view['restarts'] >= RESTART_LIMIT or now < self.next_retry:
            return
        self.restart_tries += 1
        view['restarts'] += 1
        self.next_retry = now + RESTART_DELAY_SECONDS * self.restart_tries
        if rt._terminate_stalled_child(rt.child, 'recognition_stalled', view['stalled_seconds']):
            self.next_retry = float('inf')

    def tick(self, now: float) -> None:
        rt = self.runtime
        self.obs.poll(rt.settings, now)
        with rt.control_lock:
            view, faults = self.inspect(now)
            self.view = view
            self.recover_stall(view, now)
        for key in self.notices.update(faults, now, view['ready']):
            if self.notify:
                language = rt.settings.get('language')
                en = (rt.os_language if language in (None, 'auto') else language) == 'en'
                self.notify(' '.join(COPY[key][int(en)::2]).strip())

    def run(self) -> None:
        try:
            while not self.runtime.finished.wait(1):
                try:
                    self.tick(time.monotonic())
                except (OSError, RuntimeError, subprocess.TimeoutExpired):
                    logging.getLogger(__name__).exception('入力の見張りを次の周期で再試行します')
        finally:
            self.obs.close()

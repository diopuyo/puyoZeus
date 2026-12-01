"""配布アプリと入力の子が共有する、起動ごとの小さな状態ファイル。"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

DIRECTORY_ENV = 'PUYO_INPUT_ASSIST_DIRECTORY'
WRITE_PERIOD = 1.0
REOPEN_LIMIT = 6


class Signal:
    def __init__(self, directory: Path, name: str) -> None:
        self.path = directory / name
        self.next_write = float('-inf')

    def write(self, **fields: object) -> None:
        now = time.monotonic()
        if now < self.next_write:
            return
        self.next_write = now + WRITE_PERIOD
        tmp = self.path.with_suffix('.tmp')
        try:
            tmp.write_text(json.dumps(dict(at=now, **fields)), encoding='ascii')
            tmp.replace(self.path)
        except OSError:
            pass


def signal(name: str) -> Signal | None:
    directory = os.getenv(DIRECTORY_ENV)
    return Signal(Path(directory), name) if directory else None


Notice = TypeVar('Notice')


def with_recognition_heartbeat(recognize: Callable[[Any, Any], Notice]) -> Callable[[Any, Any], Notice]:
    progress = signal('recognition.json')
    if progress is None:
        return recognize

    def observed(pipe: Any, frame: Any) -> Notice:
        result = recognize(pipe, frame)
        progress.write()
        return result

    return observed


class InputSignal(Signal):
    def __init__(self, directory: Path) -> None:
        super().__init__(directory, 'input.json')
        self.command = directory / 'reopen'
        self.next_check = float('-inf')
        self.reason = ''
        self.playing = False
        self.play_since = 0.
        self.reported_attempts = 0
        self.since = 0.
        self.attempts = 0

    def manual(self, now: float) -> bool:
        if now < self.next_check:
            return False
        self.next_check = now + WRITE_PERIOD
        try:
            self.command.unlink()
            return True
        except OSError:
            return False

    def observe(self, reason: str, playing: bool, now: float, repeated_sec: float = 0.) -> None:
        if reason != self.reason:
            self.reason, self.since = reason, now - repeated_sec
            self.next_write = float('-inf')
        if reason == 'ready':
            self.attempts = 0
        if playing and not self.playing:
            self.play_since = now
        if playing != self.playing or self.attempts != self.reported_attempts:
            self.next_write = float('-inf')
            self.playing, self.reported_attempts = playing, self.attempts
        self.write(reason=reason, since=self.since, playing=playing, play_since=self.play_since, attempts=self.attempts)

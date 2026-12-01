"""映像入力の停止理由と、静止中の再接続の時機を扱う。"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import time

from src.production_config import (LIVE_FROZEN_DISPLAY_DEFAULT, LIVE_FROZEN_RECONNECT_DEFAULT,
                                   LIVE_INPUT_STATE_LOG_DEFAULT)
from .live_capture_reconnect import (CaptureReconnector, OPEN_RETRY_INTERVAL_SEC, OUTPUT_ENV,
                                     RECONNECT_AFTER_FAIL_SEC)
from .live_input_guard import FrameContinuity

MAX_RETRY_INTERVAL_SEC = 60.0
STATE_LOG = 'input_state.jsonl'
MAX_LOG_BYTES = 256 * 1024


class FrozenInput:
    def __init__(self, assist: bool = False) -> None:
        self.display = os.getenv('PUYO_LIVE_FROZEN_DISPLAY', str(int(LIVE_FROZEN_DISPLAY_DEFAULT))) == '1'
        retry = assist or os.getenv('PUYO_LIVE_FROZEN_RECONNECT', str(int(LIVE_FROZEN_RECONNECT_DEFAULT))) == '1'
        log = os.getenv('PUYO_LIVE_INPUT_STATE_LOG', str(int(LIVE_INPUT_STATE_LOG_DEFAULT))) == '1'
        output = os.getenv(OUTPUT_ENV)
        self.path = Path(output) / STATE_LOG if log and output else None
        self.reconnector = CaptureReconnector() if retry else None
        self.active = self.display or retry or self.path is not None
        self.valid_since: float | None = None
        self.retry_interval = OPEN_RETRY_INTERVAL_SEC
        self.reason = ''
        self.repeated_sec = 0.

    def observe(self, continuity: FrameContinuity, ready: bool, normalized: bool,
                read_ok: bool, stamp: float) -> bool:
        diag = continuity.diagnostics
        valid = read_ok and normalized and not diag['wrong_size']
        if not valid:
            self.valid_since = None
        elif self.valid_since is None:
            self.valid_since = stamp
        elapsed = stamp - max(self.valid_since, continuity.changed_at) if self.valid_since is not None else 0.
        if not read_ok:
            reason = 'read_failed'
        elif not normalized or diag['wrong_size']:
            reason = 'wrong_size'
        elif diag['repeated'] and elapsed >= continuity.period_sec:
            reason = 'repeated'
        else:
            reason = 'ready' if ready else 'recovery_wait'
        frozen = reason == 'repeated'
        self.repeated_sec = elapsed if frozen else 0.
        if reason != self.reason and self.path is not None:
            self._record('ready' if ready else 'frozen' if frozen else 'verifying',
                         reason, elapsed, read_ok, stamp)
        self.reason = reason
        if self.reconnector is None:
            return False
        if ready:
            self.retry_interval = OPEN_RETRY_INTERVAL_SEC
            self.reconnector.last_attempt = None
        if not frozen or elapsed < RECONNECT_AFTER_FAIL_SEC:
            return False
        previous = self.reconnector.last_attempt
        if previous is None:
            return True
        if stamp - previous < self.retry_interval:
            return False
        self.retry_interval = min(2 * self.retry_interval, MAX_RETRY_INTERVAL_SEC)
        return True

    def _record(self, state: str, reason: str, elapsed: float, read_ok: bool, stamp: float) -> None:
        row = dict(at_wall=time.time(), at_mono=stamp, state=state, reason=reason,
                   repeated_sec=elapsed, read_ok=read_ok)
        line = (json.dumps(row) + '\n').encode('utf-8')
        assert self.path is not None
        try:
            with self.path.open('ab') as stream:
                if stream.tell() + len(line) <= MAX_LOG_BYTES:
                    stream.write(line)
                    return
            # ひとつ前の区間も退避し、2ファイル合計で512 KiB以内に収める。
            self.path.replace(self.path.with_suffix('.previous.jsonl'))
            self.path.write_bytes(line)
        except OSError:
            logging.getLogger(__name__).exception('入力状態の記録を保存できませんでした')

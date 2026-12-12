"""明示呼び出し専用の読み直し。認識・公開可否は配信の DeviceSession が決める。"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, replace
from fractions import Fraction
from hashlib import file_digest
from itertools import count
from typing import TYPE_CHECKING
from uuid import uuid5, NAMESPACE_URL
from pathlib import Path
from typing import Any, Callable, Iterator

from .live_bridge import recognize
from .live_device import DeviceConfig, DirectShowSource
from .live_device_session import DeviceSession
from .live_file_decode import FileDecoder
from .live_source import CapturedFrame

if TYPE_CHECKING:
    from .live_file_pair_order import OrderedPair
    from .live_file_startup_zero import StartupBoundary


@dataclass(frozen=True)
class ReplayHeader:
    first_pts: int
    time_base: Fraction
    clip_zero: Fraction | None
    start: Fraction
    end: Fraction | None


@dataclass(frozen=True)
class ReplayInput:
    input_id: int
    pts: int
    time_base: Fraction
    media_sec: float
    published: bool
    hold_reason: str | None
    epoch: int
    game_idx: int | None


class EndOfWindow(Exception):
    pass


class FileCapture:
    dropped = dropped_before = 0

    def __init__(self, frames: Iterator, unit: Fraction, clip_zero: Fraction | None,
                 start: Fraction, end: Fraction | None, header: Callable[[ReplayHeader], None]) -> None:
        self.frames, self.unit, self.header = frames, unit, header
        self.clip_zero, self.start, self.end = clip_zero, start, end
        self.first_pts: int | None = None
        self.input_id = -1
        self.last_captured_at = 0.
        self.pts = 0
        self.image = None

    def prepare(self) -> None:
        for pts, image in self.frames:
            if self.first_pts is None:
                self.first_pts = pts
                self.header(ReplayHeader(pts, self.unit, self.clip_zero, self.start, self.end))
            elapsed = (pts - self.first_pts) * self.unit
            if self.end is not None and elapsed >= self.end:
                break
            if elapsed >= self.start:
                self.input_id += 1
                self.pts, self.image = pts, image
                self.last_captured_at = float(elapsed)
                return
        if self.first_pts is None:
            raise EOFError("動画に表示可能なコマがありません")
        raise EndOfWindow

    def read(self) -> tuple[bool, Any]:
        return True, self.image

    def clock(self) -> float:
        return self.last_captured_at

    def period_elapsed(self, now: float, previous: float, period: float) -> bool:
        if previous == float("-inf"):
            return True
        ticks = round(Fraction(now)/self.unit) - round(Fraction(previous)/self.unit)
        return ticks * self.unit >= Fraction(str(period))

    def isOpened(self) -> bool:
        return True

    def set(self, *_: Any) -> bool:
        return True

    def release(self) -> None:
        pass


class FileDevice(DirectShowSource):
    def __init__(self, config: DeviceConfig, capture: FileCapture, hold: Callable[[str], None],
                 pixels: Callable[[int, Any], None] | None) -> None:
        super().__init__(config, float("inf"), lambda: hold("verifying"), clock=capture.clock,
                         sleep=lambda _: None, on_status=hold)
        self.file_capture, self.pixels = capture, pixels
        self.startup_zero = None
        self.startup_image = None
        self.feedback_stamp = float("-inf")
        self.feedback_found = False

    def _screen_state(self, verifier: Any) -> Any:
        identity = getattr(self.file_capture, 'order_identity', None)
        if identity is not None and hasattr(verifier, 'new_source_key'):
            sequence = count()
            verifier.new_source_key = lambda: uuid5(NAMESPACE_URL, f'{identity}:{next(sequence)}').hex
            verifier.source_key = verifier.new_source_key()
        if self.entry_score_alignment is not None:
            self.entry_score_alignment.clock = self.file_capture.clock
        state = super()._screen_state(verifier)
        if state is not None:
            state.period_elapsed = self.file_capture.period_elapsed
        return state

    def _async_check(self, state: Any, image: Any, size: Any, captured: float, ready: bool) -> tuple[bool, int]:
        # 次の入力の poll で採用し、検証器の診断だけが認識中に書き換わることも防ぐ。
        result = super()._async_check(state, image, size, captured, ready)
        future = state.worker.future
        if future is not None:
            future.result()
        return result

    def _check_feedback(self, image: Any, captured: float, corrected: Any = None) -> None:
        from .live_feedback_worker import FeedbackWorker, MAX_RESULT_AGE_SEC, PERIOD_SEC
        age = captured - self.feedback_stamp
        self._feedback_present = self.feedback_found and 0 <= age <= MAX_RESULT_AGE_SEC
        self._feedback_checked_at = self.feedback_stamp
        if self.file_capture.period_elapsed(captured, self.feedback_stamp, PERIOD_SEC):
            lazy = corrected is not None and hasattr(corrected, "raw")
            self.feedback_found = FeedbackWorker._detect(image, corrected.raw if lazy else corrected, lazy)
            self.feedback_stamp = captured

    def _capture(self) -> FileCapture:
        return self.file_capture

    def _read(self, capture: FileCapture) -> tuple:
        capture.prepare()
        if getattr(capture, 'order_tick', None) is not None:
            capture.order_tick(capture.input_id)
        result = super()._read(capture)
        if self.startup_zero is not None and not self.startup_zero.done:
            self.startup_image = result[1]
        if self.pixels is not None:
            self.pixels(capture.input_id, result[1])
        return result


class Status:
    def put(self, item: Any) -> None:
        pass


def replay_file(path: Path, pipe: Any, config_path: Path, on_header: Callable[[ReplayHeader], None],
                on_input: Callable[[ReplayInput, CapturedFrame | None, Any], None], *,
                start: Fraction = Fraction(0), end: Fraction | None = None, clip_zero: Fraction | None = None,
                on_pixels: Callable[[int, Any], None] | None = None,
                order_log: Path | None = None, order_replay: Path | None = None,
                fixed_delay: bool = False, precalibrate: bool = False,
                calibration_factory: Callable[[], Any] | None = None,
                training_saver: Any = None,
                on_startup_boundary: Callable[[StartupBoundary], None] | None = None) -> None:
    """入力ごとに一度だけ同期通知する。画像と認識結果の使用期限は callback が返るまで。"""
    if start < 0 or (end is not None and end < start):
        raise ValueError("窓の始点または終点が不正")
    config = DeviceConfig.load(config_path)
    prepared = None
    if precalibrate:
        if calibration_factory is None:
            raise ValueError('先行較正には同じ認識設定の calibration_factory が必要です')
        from .live_file_precalibration import prepare
        prepared = prepare(path, config_path, config, calibration_factory)
    _play(path, pipe, config_path, config, on_header, on_input, start, end, clip_zero, on_pixels,
          order_log, order_replay, fixed_delay, training_saver, prepared, on_startup=on_startup_boundary,
          guard_resume=precalibrate)


def _play(path: Path, pipe: Any, config_path: Path, config: DeviceConfig, on_header: Callable,
          on_input: Callable, start: Fraction, end: Fraction | None, clip_zero: Fraction | None,
          on_pixels: Callable | None, order_log: Path | None, order_replay: Path | None,
          fixed_delay: bool, training_saver: Any, prepared: Any, *, probe: Callable | None = None,
          on_startup: Callable | None = None, guard_resume: bool = False) -> None:
    from src.continuity_idle_close import configure_chain_input_stride
    from .live_process import configure_media_tick
    configure_chain_input_stride(pipe, 1)
    configure_media_tick(pipe, 1)
    with closing(FileDecoder(path)) as decoder:
        capture = FileCapture(decoder.frames(), decoder.unit, clip_zero, start, end, on_header)
        from .live_file_workers import AsyncMatchEndPairDetector, MediaPair
        detector = getattr(pipe, "_match_end_detector", None)
        session = DeviceSession(pipe, config_path, float("inf"), Status())
        session.file_calibration = prepared
        session.file_guard_resume = guard_resume
        session.switch(config)
        if training_saver is not None:
            session.training_saver = training_saver
        if probe is not None:
            probe(session)
        if session._soft_hold is not None:
            session._soft_hold.clock = capture.clock
        from src.async_match_end_pair import close_pair_worker
        from .live_b3 import close_capture
        ordered = isinstance(detector, AsyncMatchEndPairDetector)
        if probe is None and order_log is None and session._pair_log_path:
            order_log = Path(session._pair_log_path)
        if training_saver is not None and order_log is None:
            from .live_pair_order import saver_path
            order_log = saver_path(training_saver)
        worker = None
        if order_log is not None and not ordered and not fixed_delay and order_replay is None:
            from .live_pair_order import AdoptionLog
            AdoptionLog(order_log)
        elif fixed_delay or order_log is not None or order_replay is not None:
            worker = _ordered_pair(capture, path, detector, order_log, order_replay, fixed_delay)
            pipe._match_end_detector = worker
        elif ordered:
            pipe._match_end_detector = MediaPair(detector, capture.period_elapsed)
        try:
            _recognize_inputs(capture, config, session, on_input, on_pixels, on_startup)
            if worker is not None:
                worker.finish()
        finally:
            if ordered:
                pipe._match_end_detector = detector
            else:
                close_pair_worker(session)
            close_capture(session)


def _ordered_pair(capture: FileCapture, path: Path, detector: Any, output: Path | None,
                  replay: Path | None, fixed: bool) -> OrderedPair:
    from .live_file_pair_order import OrderedPair, AdoptionLog
    from .live_file_workers import AsyncMatchEndPairDetector
    if fixed and replay is not None:
        raise ValueError('固定遅れと記録順再生は同時指定できません')
    if not isinstance(detector, AsyncMatchEndPairDetector):
        raise ValueError('非同期終了判定が有効な認識器が必要です')
    with path.open('rb') as stream:
        identity = file_digest(stream, 'sha256').hexdigest()
    media = dict(sha256=identity, start=str(capture.start), end=str(capture.end), unit=str(capture.unit))
    log = AdoptionLog(output, media) if output is not None else None
    worker = OrderedPair(detector, capture.period_elapsed, log, fixed, replay, media)
    capture.order_tick = worker.begin
    capture.order_identity = f'{identity}:{capture.start}'
    return worker


def _recognize_inputs(capture: FileCapture, config: DeviceConfig, session: DeviceSession,
                      emit: Callable, pixels: Callable | None, on_startup: Callable | None = None) -> None:
    game: int | None = None
    epoch = session.epoch
    last_recognized: int | None = None

    def record(reason: str | None, frame: CapturedFrame | None = None, notice: Any = None) -> None:
        nonlocal game, epoch
        if session.epoch != epoch:
            game, epoch = None, session.epoch
        if notice is not None and notice.b3 is not None:
            game = notice.b3[0]["game_idx"]
        row = ReplayInput(capture.input_id, capture.pts, capture.unit, capture.clock(),
                          reason is None, reason, session.epoch, game)
        if on_startup is not None and not device.startup_zero.done:
            device.startup_zero.record(row, device.startup_image)
            device.startup_image = None
        emit(row, frame, notice)

    def hold(phase: str) -> None:
        session.remember_input_diagnostics(dict(device.input_diagnostics))
        session.hold(phase)
        record(phase)

    device = FileDevice(config, capture, hold, pixels)
    if on_startup is not None:
        from .live_file_startup_zero import HeldZeros
        device.startup_zero = HeldZeros(on_startup)
    session.source.active_source = device
    if config.fast_first_judgment:
        device.on_format_change = session.invalidate_format
    if session.source.on_match_end_hold:
        device.on_match_end_hold = lambda image, stamp: session.source.on_match_end_hold(image, stamp, stamp)
    with closing(iter(device)) as frames:
        while True:
            try:
                frame = next(frames)
            except (EndOfWindow, StopIteration):
                return
            frame = replace(frame, index=capture.input_id, media_sec=capture.clock())
            if getattr(session, 'file_guard_resume', False):
                session.file_resuming = last_recognized != capture.input_id - 1
            last_recognized = capture.input_id
            notice = recognize(session, frame)
            reason = None if session.publishing_ready else session.last_status["phase"]
            if reason == "ready":
                reason = "calibration_reset"
            record(reason, frame, notice)

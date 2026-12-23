"""DirectShow入力の明示選択と内容確認。色較正本体はここでは実行しない。"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Iterator

import cv2
import numpy as np
from src.production_config import (FAST_FIRST_JUDGMENT_DEFAULT, LIVE_REBASE_SCENE_AFTER_LOSS_ENV,
                                   LIVE_SCENE_ABSOLUTE_ENV, LIVE_VERIFY_ASYNC_DEFAULT)
from src.live_speed_c import enabled as c_enabled

from .dshow_color import (COLOR_CORRECTION_MODES, DEFAULT_COLOR_CORRECTION, correct_601_as_709,
                          fourcc_to_str, resolve_correction)
from .live_source import CapturedFrame, FrameSource, NATIVE_SIZE, RECOGNITION_HZ
from .live_input_guard import FrameContinuity
from .live_frozen_input import FrozenInput
from .live_assist_signal import DIRECTORY_ENV, InputSignal, REOPEN_LIMIT
from . import live_stage_timing as timing
from .live_border_grace import BORDER_EDGE_POSITION_CONFIRMED, UnconfirmedBorderPosition, wrap_verifier, verify_screen
from .live_screen_errors import check_screen
from . import live_verify_reasons as reasons
from . import live_verify_split as split
from . import live_verify_entry as entry
from .live_match_end_feed import result_animation_enabled

ASPECT_TOLERANCE = 0.01
VERIFY_PERIOD_SEC = 1.0
READ_RETRY_SEC = 0.05
GRID_MARGIN = 20
GRID_POSITION_TOLERANCE = 80
BORDER_POSITION_TOLERANCE = 24
BORDER_COVERAGE = 0.65
# 継続確認の不合格を何回連続で数えたら hold するか。既定 1 = 従来 (1 回で hold)。
DEFAULT_VERIFY_FAIL_STREAK = 1
CALIBRATION_ROOT = Path('config/device_calibration')
# 保存先の切替 (任意)。未設定なら従来の CALIBRATION_ROOT のまま (配布ランチャーが設定から与える)。
CALIBRATION_DIR_ENV = 'PUYO_CALIBRATION_DIR'


@dataclass(frozen=True)
class DeviceConfig:
    name: str
    index: int
    verification_only: bool = True
    # DirectShow の色行列補正 (off / auto / 601to709)。既定 off = 従来と同一 (dshow_color.py)。
    color_correction: str = DEFAULT_COLOR_CORRECTION
    # 画面確認の緩和 (既定 False = 従来と同一): 得点 8 桁 または 掛け算式で得点欄を許容し、外枠照合は上辺を免除。
    relaxed_verify: bool = False
    # 継続確認で連続 K 回不合格になって初めて不合格扱い (既定 1 = 従来)。入口の初回確認は常に 1 回。
    verify_fail_streak: int = DEFAULT_VERIFY_FAIL_STREAK
    fast_first_judgment: bool = FAST_FIRST_JUDGMENT_DEFAULT

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip() or type(self.index) is not int or self.index < 0:
            raise ValueError('機器名と非負の機器indexを明示してください')
        if type(self.verification_only) is not bool:
            raise ValueError('verification_onlyはboolが必要です')
        if self.color_correction not in COLOR_CORRECTION_MODES:
            raise ValueError(f'color_correctionは{COLOR_CORRECTION_MODES}のいずれかが必要です')
        if type(self.relaxed_verify) is not bool:
            raise ValueError('relaxed_verifyはboolが必要です')
        if type(self.verify_fail_streak) is not int or self.verify_fail_streak < 1:
            raise ValueError('verify_fail_streakは1以上の整数が必要です')
        if type(self.fast_first_judgment) is not bool:
            raise ValueError('fast_first_judgmentはboolが必要です')

    @classmethod
    def load(cls, path: Path) -> DeviceConfig:
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        return cls(name=data['name'], index=data['index'], verification_only=data.get('verification_only', True),
                   color_correction=data.get('color_correction', DEFAULT_COLOR_CORRECTION),
                   relaxed_verify=data.get('relaxed_verify', False),
                   verify_fail_streak=data.get('verify_fail_streak', DEFAULT_VERIFY_FAIL_STREAK),
                   fast_first_judgment=data.get('fast_first_judgment', FAST_FIRST_JUDGMENT_DEFAULT))

    @property
    def calibration_path(self) -> Path:
        identity = hashlib.sha256(f'{self.name}:{self.index}'.encode()).hexdigest()
        override = os.environ.get(CALIBRATION_DIR_ENV)
        return (Path(override) if override else CALIBRATION_ROOT) / (identity + '.json')


class PuyoScreenVerifier:
    """固定の盤面枠位置と両側得点OCRを既存検出器で確認する。

    relaxed=True (既定 False = 従来と同一) のとき:
      - 得点欄は「8桁が読める」または「掛け算式が有効」で合格 (連鎖中の式表示を許容)。
      - 外枠フォールバックは上辺を免除し下/左/右の3辺で照合 (高積みで上辺が隠れる局面)。
    """

    relaxed = False
    check_feedback = True
    # live_verify_soft_hold が ON のときだけ、直近の失敗の段を failure に残す (OFF は何も残さず従来と同一)。
    _record_failure = False
    _entry_alignment = None
    _allow_single_score = False
    _recover_shifted_score = False
    failure: split.VerifyFailure | None = None
    _formula_edge = False

    def __init__(self, relaxed: bool = False, check_feedback: bool = True, *,
                 allow_entry_alignment: bool = True, allow_formula_edge: bool = True) -> None:
        from src.board_grid_detector import BoardGridDetector
        from src.image_reader import DEFAULT_P1_REGION, DEFAULT_P2_REGION
        from src.score_ocr import ScoreOcr
        self.grid = BoardGridDetector()
        self.score = ScoreOcr.load_default()
        self.score.allow_score_retry = False
        from src.production_config import (LIVE_BORDER_FORMULA_EDGE_ENV, LIVE_ENTRY_SCORE_ALIGNMENT_DEFAULT,
                                           RELEASE_LIVE_ENV_DEFAULTS)
        if allow_entry_alignment and os.getenv(
                'PUYO_LIVE_ENTRY_SCORE_ALIGNMENT', str(int(LIVE_ENTRY_SCORE_ALIGNMENT_DEFAULT))) == '1':
            from .live_entry_score_alignment import EntryScoreAlignment
            self._entry_alignment = EntryScoreAlignment(self.score)
        self.regions = (DEFAULT_P1_REGION, DEFAULT_P2_REGION)
        self.relaxed = relaxed
        self._allow_single_score = relaxed and os.getenv('PUYO_LIVE_SINGLE_SCORE_WITH_BOARDS', '0') == '1'
        from .live_chain_regen import border_enabled, enabled as chain_regen_enabled
        self._recover_shifted_score = relaxed and allow_entry_alignment and chain_regen_enabled()
        self.check_feedback = check_feedback
        self._formula_edge = allow_formula_edge and os.getenv(
            LIVE_BORDER_FORMULA_EDGE_ENV, RELEASE_LIVE_ENV_DEFAULTS[LIVE_BORDER_FORMULA_EDGE_ENV]) == '1'
        self._record_failure = split.enabled() or result_animation_enabled() or border_enabled() or self._formula_edge

    def _fail(self, stage: str, side: str = '', failed_edges: int | None = None) -> bool:
        """不合格を返す。ON のときだけ、どの段で落ちたかを残す。"""
        if self._record_failure:
            self.failure = split.VerifyFailure(stage, side, failed_edges)
        return False

    def _border_ok(self, crop: np.ndarray, region: Any, side: str,
                   single_in_range_out: list[bool] | None = None) -> bool:
        """格子が見つからない側の外枠照合。ON のときだけ失敗した辺の数を記録する (OFF は従来と同じ呼び出し)。"""
        if not self._record_failure:
            return frame_border_matches(crop, region.width, region.height, exempt_top=self.relaxed)
        edges: list[int] = []
        options = {} if single_in_range_out is None else {'single_in_range_out': single_in_range_out}
        matched = frame_border_matches(crop, region.width, region.height,
                                       exempt_top=self.relaxed, failed_edges_out=edges, **options)
        if not matched:
            self._fail(split.STAGE_BORDER, side, edges[0] if edges else None)
        return matched

    def score_ok(self, image: np.ndarray, side: str, formula_out: list[bool] | None = None) -> bool:
        """得点欄が読めるか。relaxed 時は掛け算式が有効でも可 (既存 read_formula_side を再利用)。"""
        score = self.score.read_side(image, side)[0]
        if score is not None:
            reasons.side_detail('score', passed=True, ocr_ok=True, value=score, formula_valid=None)
            return True
        formula = bool(self.score.read_formula_side(image, side).valid) if self.relaxed else None
        passed = self.relaxed and bool(formula)
        if not passed and self._entry_alignment is not None:
            value = self._entry_alignment.read(image, side)
            if value is not None:
                reasons.side_detail('score', passed=True, ocr_ok=True, value=value, formula_valid=formula)
                return True
        if not passed and self._recover_shifted_score:
            shifted = (self._shifted_score_ok(image, side) if formula_out is None
                       else self._shifted_score_ok(image, side, formula_out))
            if shifted:
                return True
        if passed and formula_out is not None:
            formula_out.append(True)
        reasons.side_detail('score', passed=passed, ocr_ok=False, value=None, formula_valid=formula)
        return passed

    def _shifted_score_ok(self, image: np.ndarray, side: str, formula_out: list[bool] | None = None) -> bool:
        from .live_score_box import nearby_formula, nearby_score
        offset = self.score._region_offsets[side]
        if self._entry_alignment is not None:
            offset = self._entry_alignment.offsets.get(side, offset)
        terms = nearby_formula(self.score, image, side, offset)
        if terms is not None:
            if formula_out is not None:
                formula_out.append(True)
            reasons.side_detail('score', passed=True, ocr_ok=False, value=None, formula_valid=True)
            return True
        value = nearby_score(self.score, image, side, offset)
        if value is not None:
            reasons.side_detail('score', passed=True, ocr_ok=True, value=value, formula_valid=False)
        return value is not None

    def __call__(self, image: np.ndarray) -> bool:
        from .distribution_input import has_feedback
        if self._record_failure:
            self.failure = None
        self.feedback = self.check_feedback and has_feedback(image)
        reasons.detail('feedback', passed=not self.feedback, value=bool(self.feedback),
                       **reasons.feedback_values())
        if self.feedback:
            return self._fail(split.STAGE_FEEDBACK)
        missing_score = False
        formulas = [] if self._formula_edge and BORDER_EDGE_POSITION_CONFIRMED.get() else None
        deferred = None
        for side, region in zip(('1P', '2P'), self.regions):
            reasons.select_side(side)
            x, y = region.x-GRID_MARGIN, region.y-GRID_MARGIN
            crop = image[y:region.y+region.height+GRID_MARGIN,
                         x:region.x+region.width+GRID_MARGIN]
            grid = self.grid.detect(crop)
            reasons.side_detail('grid', detected=grid is not None)
            score_ok = self.score_ok(image, side) if formulas is None else self.score_ok(image, side, formulas)
            if not score_ok:
                if not self._allow_single_score or missing_score:
                    return False if deferred is not None else self._fail(split.STAGE_SCORE, side)
                missing_score = True
            if grid is None:
                positioned = [] if formulas is not None and deferred is None else None
                matched = (self._border_ok(crop, region, side) if positioned is None
                           else self._border_ok(crop, region, side, positioned))
                if matched:
                    continue
                if positioned != [True]:
                    if deferred is not None:
                        self.failure = deferred
                    return False
                deferred = self.failure
                continue
            if not self._grid_position_ok(grid, region):
                return False if deferred is not None else self._fail(split.STAGE_GRID_POSITION, side)
        if deferred is not None:
            if missing_score or not formulas:
                return False
            reasons.detail('border_formula_edge', passed=True, side=deferred.side)
            self.failure = None
        return True


    @staticmethod
    def _grid_position_ok(grid: Any, region: Any) -> bool:
        expected = np.array([GRID_MARGIN, GRID_MARGIN, region.width+GRID_MARGIN, region.height+GRID_MARGIN])
        detected = np.array([*grid.top_left, *grid.bottom_right])
        error = np.max(np.abs(expected-detected))
        reasons.side_detail('grid_position', passed=bool(error <= GRID_POSITION_TOLERANCE),
                            error_px=float(error), tolerance_px=GRID_POSITION_TOLERANCE)
        return not error > GRID_POSITION_TOLERANCE


def frame_border_matches(crop: np.ndarray, width: int, height: int, exempt_top: bool = False,
                         failed_edges_out: list[int] | None = None,
                         single_in_range_out: list[bool] | None = None) -> bool:
    """内部grid線が隠れる局面は、既存Hough分離器で外枠4辺を照合する (exempt_top 時は上辺を除く3辺)。

    failed_edges_out を渡したときだけ、不合格なら被覆の足りない辺の数を 1 件追加する (判定は変えない)。
    """
    from src.board_grid_detector import (CANNY_LOW, CANNY_HIGH, HOUGH_RHO, HOUGH_THETA,
        HOUGH_THRESHOLD, HOUGH_MIN_LINE_LENGTH, HOUGH_MAX_LINE_GAP, _segments_to_lines)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
    segments = cv2.HoughLinesP(edges, HOUGH_RHO, HOUGH_THETA, HOUGH_THRESHOLD,
        minLineLength=HOUGH_MIN_LINE_LENGTH, maxLineGap=HOUGH_MAX_LINE_GAP)
    if segments is None:
        reasons.border_details([], [], width, height, exempt_top)
        _note_failed_edges(failed_edges_out, [], [], width, height, exempt_top, single_in_range_out)
        return False
    horizontal, vertical = _segments_to_lines(segments)
    reasons.border_details(horizontal, vertical, width, height, exempt_top)
    matched = (border_pair(horizontal, 1, width, height, exempt_first=exempt_top)
               and border_pair(vertical, 0, height, width))
    if not matched:
        _note_failed_edges(failed_edges_out, horizontal, vertical, width, height, exempt_top, single_in_range_out)
    return matched


def failed_edge_count(lines: list[tuple], axis: int, span: int, distance: int,
                      exempt_first: bool = False) -> int:
    """被覆の足りない辺の数。border_pair と同じ辺・同じ基準で数える (border_pair が真なら 0)。"""
    targets = (GRID_MARGIN, GRID_MARGIN+distance)[1 if exempt_first else 0:]
    return sum(1 for target in targets
               if not border_coverage(lines, axis, span, target) >= BORDER_COVERAGE)


def _note_failed_edges(out: list[int] | None, horizontal: list[tuple], vertical: list[tuple],
                       width: int, height: int, exempt_top: bool,
                       single_in_range_out: list[bool] | None = None) -> None:
    """out があるときだけ、失敗した辺の合計 (上下 + 左右) を追加する。None なら計算もしない。"""
    if single_in_range_out is not None:
        targets = ((horizontal, 1, width, GRID_MARGIN), (horizontal, 1, width, GRID_MARGIN+height),
                   (vertical, 0, height, GRID_MARGIN), (vertical, 0, height, GRID_MARGIN+width))
        coverages = [border_coverage(*target) for target in targets[int(exempt_top):]]
        failed = [coverage for coverage in coverages if not coverage >= BORDER_COVERAGE]
        single_in_range_out.append(len(failed) == 1 and failed[0] > 0.0)
        if out is not None:
            out.append(len(failed))
    elif out is not None:
        out.append(failed_edge_count(horizontal, 1, width, height, exempt_first=exempt_top)
                   + failed_edge_count(vertical, 0, height, width))


def border_pair(lines: list[tuple], axis: int, span: int, distance: int,
                exempt_first: bool = False) -> bool:
    """位置と辺の長さの両方が合う線を、対向する2辺に要求する。exempt_first 時は先頭辺 (上/左) を免除。"""
    targets = (GRID_MARGIN, GRID_MARGIN+distance)[1 if exempt_first else 0:]
    return all(border_coverage(lines, axis, span, target) >= BORDER_COVERAGE
               for target in targets)


def border_coverage(lines: list[tuple], axis: int, span: int, target: int) -> float:
    """ぷよや演出で分断された同じ辺の線分を重複なく合計する。"""
    intervals = []
    for line in lines:
        if abs((line[axis]+line[axis+2])/2-target) > BORDER_POSITION_TOLERANCE:
            continue
        start, end = sorted((line[1-axis], line[3-axis]))
        intervals.append((max(GRID_MARGIN, start), min(GRID_MARGIN+span, end)))
    covered, previous_end = 0.0, float('-inf')
    for start, end in sorted(intervals):
        covered += max(0.0, end-max(start, previous_end))
        previous_end = max(previous_end, end)
    return covered/span


class _SynchronousScreen:
    """同期検証の定期判定と、元位置の公開に使う現在の画面判定を持つ。"""

    def __init__(self, verifier: Any, judge: Callable[[bool, bool, int], tuple[bool, int]]) -> None:
        self.verifier, self.judge = verifier, judge
        self.last_verify = float('-inf')
        self.passed = self.verified = False
        self.fail_streak = self.generation = 0
        self.fast_retry = entry.enabled()

    def update(self, image: Any, size: Any, captured: float, ready: bool,
               recheck: bool = False) -> tuple[bool, int]:
        if not ready or recheck:
            self.generation += 1
            self.verified, self.fail_streak = False, 0
            self.last_verify = float('-inf')
        if ready and captured-self.last_verify >= entry.verification_period(self.verified, VERIFY_PERIOD_SEC, self.fast_retry):
            self.passed = self.check_current(image, captured, size)
            self.verified, self.fail_streak = self.judge(self.passed, self.verified, self.fail_streak)
            self.last_verify = captured
        return self.verified, self.fail_streak

    def check_current(self, image: Any, captured: float, size: Any) -> bool:
        if self.last_verify == captured:
            return self.passed
        return timing.measure('screen_verify', check_screen, 'screen_verify', verify_screen,
                              self.verifier, image, captured, size, self.generation)


class DirectShowSource(FrameSource):
    """名前だけでは検索しない。未確認映像は認識へ一枚も渡さない。"""

    # live_verify_soft_hold が ON のときだけ、保留の入力診断へ失敗の種別を足す (OFF の診断は従来と同じ)。
    _split_diagnostics = False
    _result_animation_enabled = False
    _chain_regen_enabled = False
    result_animation_sample: tuple[np.ndarray, float] | None = None

    def __init__(self, config: DeviceConfig, duration: float,
                 on_hold: Callable[[], None],
                 capture_factory: Callable[..., Any] = cv2.VideoCapture,
                 verifier: Callable[[np.ndarray], bool] | None = None,
                 clock: Callable[[], float] = time.perf_counter,
                 sleep: Callable[[float], None] = time.sleep,
                 on_status: Callable[[str], None] | None = None) -> None:
        self.config, self.duration, self.on_hold = config, duration, on_hold
        self.capture_factory, self.verifier = capture_factory, verifier
        self.clock, self.sleep, self.dropped = clock, sleep, 0
        self.on_status = on_status
        self.on_format_change: Callable[[], None] | None = None
        self.on_match_end_hold: Callable[[Any, float], None] | None = None
        self._match_end_hold_verifier: PuyoScreenVerifier | None = None
        self._scene_unconfirmed = False
        self._rebase_scene_after_loss = os.getenv(LIVE_REBASE_SCENE_AFTER_LOSS_ENV, '0') == '1'
        self._scene_loss_at: float | None = None
        self._use_scene_absolute = os.getenv(LIVE_SCENE_ABSOLUTE_ENV, '0') == '1'
        self._absolute_verifier: Any = None
        self._absolute_raw: np.ndarray | None = None
        self._wait_scene_ocr = os.getenv('PUYO_MATCH_SCORE_ALIGNMENT', '0') == '1'
        self._scene_alignment = self._new_scene_tracking()
        self._source_size: tuple[int, int] | None = None
        self._correct_color = False  # 開いた機器のサブタイプ確定後に __iter__ が決める
        from .live_color_buffer import configured_corrector
        self._color_corrector = configured_corrector()
        self.input_diagnostics: dict[str, Any] = {}
        self._result_animation_enabled = result_animation_enabled()
        from .live_chain_regen import border_enabled, enabled as chain_regen_enabled
        self._chain_regen_enabled = chain_regen_enabled()
        self.chain_regen_sample: tuple[Any, float] | None = None
        self._split_diagnostics = split.enabled() or self._result_animation_enabled or border_enabled()
        from .live_degrade import EventPriority
        self.event_priority = EventPriority()
        self._buffered_capture = self.event_priority.enabled or c_enabled('live_capture_thread')
        from .live_capture_reconnect import make_reconnector
        self._reconnector = make_reconnector()   # 既定 OFF は None (従来どおり 1 回だけ開く)
        directory = os.getenv(DIRECTORY_ENV)
        self._assist = InputSignal(Path(directory)) if directory else None
        if self._assist:
            from .live_capture_reconnect import CaptureReconnector
            self._buffered_capture = True
            self._reconnector = self._reconnector or CaptureReconnector()
        self._input_guard = FrozenInput(assist=bool(self._assist))
        self._read_ok = True
        self._feedback_checked_at = float('-inf')
        self._feedback_present = False
        self._feedback_worker = None

    def _capture(self) -> Any:
        if not self._buffered_capture:
            return self.capture_factory(self.config.index, cv2.CAP_DSHOW)
        from .live_capture_buffer import BufferedCapture
        return BufferedCapture(self.capture_factory, (self.config.index, cv2.CAP_DSHOW),
                               self.event_priority, self.clock, expose_metadata=bool(self._assist) or c_enabled('live_capture_thread'))

    def _configure(self, capture: Any) -> None:
        """開いた直後の機器へ解像度・FPS を要求し、色補正の要否を決める (起動時と再接続時で共通)。"""
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, NATIVE_SIZE[0])
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, NATIVE_SIZE[1])
        capture.set(cv2.CAP_PROP_FPS, RECOGNITION_HZ)
        self._correct_color = self._decide_color_correction(capture)

    def _maintain(self, capture: Any, origin: float, now: float, frozen: bool = False) -> Any:
        """既定 OFF の再接続 (live_capture_reconnect)。読めない状態が続いたら機器を作り直して返す。
        OFF (None) では何もしない。直前の機器は必ず解放してから新しい機器を開く。"""
        reconnector = self._reconnector
        manual = self._assist is not None and self._assist.manual(now)
        if self._assist and not manual and not self._read_ok and self._assist.attempts >= REOPEN_LIMIT:
            return capture
        if frozen and not manual:
            if self._assist and self._assist.attempts >= REOPEN_LIMIT:
                return capture
            reconnector = self._input_guard.reconnector
        elif not manual and (reconnector is None or not reconnector.due(
                self._read_ok, self._read_ok or capture.isOpened(), now)):
            return capture
        capture.release()
        fresh = self._capture()
        if self._buffered_capture:
            fresh.origin, fresh.duration = origin, self.duration
        self._configure(fresh)
        reason = 'manual' if manual else 'frozen' if frozen else None
        reconnector.record_attempt(bool(fresh.isOpened()), self.clock(), reason=reason)
        if self._assist and not manual:
            self._assist.attempts += 1
        return fresh

    def _read(self, capture: Any) -> tuple[float, Any, tuple[int, int] | None]:
        captured = self.clock()
        timing.begin('recognition', captured)
        ok, image = timing.measure('capture', capture.read) if capture.isOpened() else (False, None)
        self._read_ok = bool(ok)
        if ok:
            from .live_preview import offer_frame
            offer_frame(image)
        if self.config.fast_first_judgment and ok and image is not None and image.ndim >= 2:
            self._check_format((image.shape[1], image.shape[0]))
        if self._buffered_capture:
            captured = capture.last_captured_at if ok else captured
            self.dropped = capture.dropped
        normalized = timing.measure('normalize', self._normalize, image) if ok else None
        if self._use_scene_absolute:
            self._absolute_raw = normalized if self._correct_color else None
        if normalized is not None and self._correct_color:
            normalized = self._correct_frame(normalized)
        if normalized is not None:
            self._check_feedback(image, captured, normalized if self._correct_color else None)
        else:
            self._close_feedback()
        size = (image.shape[1], image.shape[0]) if normalized is not None else None
        return captured, normalized, size

    def _correct_frame(self, image: np.ndarray) -> Any:
        from .live_color_roi import correct_input
        correct = correct_input if c_enabled('live_color_roi') else (self._color_corrector or correct_601_as_709)
        return timing.measure('color_correction', correct, image)

    def _check_feedback(self, image: Any, captured: float, corrected: Any = None) -> None:
        """検査は別スレッドへ渡し、読み取りでは最新の一枚を置くだけ。"""
        self._feedback_present = False
        self._feedback_checked_at = float('-inf')
        if not check_screen('feedback_offer', self._offer_feedback, image, captured, corrected):
            self._close_feedback()

    def _offer_feedback(self, image: Any, captured: float, corrected: Any) -> bool:
        from .live_feedback_worker import FeedbackWorker, valid_image
        if not valid_image(image):
            if self._feedback_worker is not None:
                self._feedback_worker.clear()
            return True
        if self._feedback_worker is None:
            self._feedback_worker = FeedbackWorker()
        self._feedback_worker.offer(image, captured, corrected)
        return True

    def _close_feedback(self) -> None:
        worker, self._feedback_worker = self._feedback_worker, None
        self._feedback_present = False
        self._feedback_checked_at = float('-inf')
        if worker is not None:
            check_screen('feedback_close', worker.close)

    def _feedback_result(self, captured: float) -> bool:
        if self._feedback_worker is not None:
            self._feedback_present, self._feedback_checked_at = self._feedback_worker.result(captured)
        return True

    def _feedback_hold(self) -> bool:
        """目印がある間は警告を保ち、次の入力取得は続ける。"""
        if not self._feedback_present:
            return False
        if self.on_status:
            self.on_status('overlay_feedback')
        else:
            self.on_hold()
        timing.finish(held=True)
        self.sleep(READ_RETRY_SEC)
        return True

    def _check_format(self, size: tuple[int, int]) -> None:
        """正規化前の形式変更を通知する。画面検証と強制境界の条件は変更しない。"""
        if self._source_size is not None and size != self._source_size and self.on_format_change:
            self.on_format_change()
        if self._source_size is not None and size != self._source_size and self._scene_alignment is not None:
            self._scene_alignment = self._scene_alignment.for_new_format()
        self._source_size = size

    def _screen_state(self, verifier: Any) -> Any:
        """既存の非同期設定に従い、検証状態の所有者を作る。"""
        nonblocking = os.environ.get('PUYO_LIVE_VERIFY_ASYNC', str(int(LIVE_VERIFY_ASYNC_DEFAULT))) == '1'
        if nonblocking or os.environ.get('PUYO_LIVE_ASYNC_SCREEN_VERIFY') == '1':
            from .live_screen_worker import AsyncScreenState
            return AsyncScreenState(verifier, self._judge, VERIFY_PERIOD_SEC, wait_initial=not nonblocking)
        return None

    def __iter__(self) -> Iterator[CapturedFrame]:
        from .child_watchdog import start_input_heartbeat
        heartbeat = start_input_heartbeat()
        try:
            yield from self._frames(heartbeat)
        finally:
            if heartbeat is not None:
                heartbeat.close()

    def _transport(self, capture: Any, origin: float, captured: float, normalized: Any,
                   size: tuple[int, int] | None, continuity: FrameContinuity) -> tuple[bool, Any]:
        ready = normalized is not None and timing.measure(
            'continuity', continuity.ready, normalized, size, captured)
        guard = self._input_guard
        frozen_due = guard.active and guard.observe(continuity, ready, normalized is not None,
                                                    self._read_ok, captured)
        return ready, self._maintain(capture, origin, captured, frozen_due)

    def _align_input(self, image: Any, captured: float, ready: bool
                     ) -> tuple[Any, tuple[bool, bool], bool]:
        tracking = self._scene_alignment
        self._scene_unconfirmed = False
        if tracking is None:
            return image, (True, True), False
        if getattr(self, '_use_scene_absolute', False) and tracking.next is None and tracking.edge is None:
            return image, (True, True), False
        if not ready:
            tracking.reset_near_confirmation()
            return image, (True, True), False
        aligned = tracking.normalize(image, captured)
        self._scene_unconfirmed = aligned is None
        return image if aligned is None else aligned, tracking.visible, tracking.native_screen_fallback

    def _new_scene_tracking(self) -> Any:
        use_next = os.getenv('PUYO_LIVE_SCENE_ALIGNMENT', '0') == '1'
        use_edge = os.getenv('PUYO_LIVE_BOARD_EDGE_ALIGNMENT', '0') == '1'
        if use_next or use_edge or self._use_scene_absolute:
            from .live_scene_tracking import SceneTracking
            return SceneTracking(use_next, use_edge, self._use_scene_absolute)
        return None

    def _absolute_image(self, image: Any, captured: float, size: Any, ready: bool,
                        verified: bool) -> tuple[Any, Any, bool]:
        tracking = self._scene_alignment
        absolute = tracking.absolute if tracking is not None else None
        if absolute is None:
            return image, None, False
        if tracking.reference and not absolute.settled:
            absolute.settled = True
        if absolute.settled and absolute.confirmed_at is None and absolute.preview is None:
            self._absolute_raw = None
            return image, None, False
        raw = self._absolute_raw if self._absolute_raw is not None else image
        corrected_input = raw is not image
        checked_image = None

        def verify(corrected: Any) -> bool:
            nonlocal checked_image
            checked_image = self._correct_frame(corrected) if corrected_input else corrected
            if self._absolute_verifier is None:
                self._absolute_verifier = self.verifier or PuyoScreenVerifier(
                    relaxed=self.config.relaxed_verify, check_feedback=False)
            return check_screen('scene_absolute', verify_screen, self._absolute_verifier,
                                checked_image, captured, size, 0)

        was_preview = absolute.preview is not None
        aligned, accepted = absolute.observe(raw, captured, ready, verified, verify,
                                             before_reference=not tracking.reference)
        if absolute.settled:
            self._absolute_verifier = None
        if aligned is raw:
            aligned = image
        elif accepted:
            aligned = checked_image
        elif corrected_input:
            aligned = self._correct_frame(aligned)
        # 候補を捨てた時は、補正画像の検証結果で元の画像を公開しない。
        recheck = was_preview and absolute.preview is None and not accepted
        return aligned, checked_image if absolute.preview is not None else None, recheck

    def _publication_sides(self, visible: tuple[bool, bool], partial: bool, fallback: bool,
                           verified: bool, screen: Any, image: Any, captured: float,
                           size: Any) -> tuple[bool, tuple[bool, bool]]:
        if not fallback:
            return verified or partial, visible
        # 片側が元位置と分かっていれば通常の画面検証でよい。
        # 両側の照合が外れた直後は、切り替わる前の画面の検証を使い回さない。
        if verified and (partial or screen.check_current(image, captured, size)):
            self._scene_unconfirmed = False
            return True, (True, True)
        return partial, visible

    def _screen_check_image(self, corners: Callable | None, aligned: Any, original: Any,
                            visible: tuple[bool, bool], formula_edge: bool) -> Any:
        image = corners(aligned, original) if corners else aligned
        if formula_edge and image is not None and (self._scene_unconfirmed or not all(visible)):
            return UnconfirmedBorderPosition(image)
        return image

    def _start_screen_verifier(self) -> tuple[Any, bool]:
        verifier = wrap_verifier(self.verifier or PuyoScreenVerifier(
            relaxed=self.config.relaxed_verify, check_feedback=False))
        base = getattr(verifier, 'base', verifier)
        self.entry_score_alignment = getattr(base, '_entry_alignment', None)
        self.screen_verifier = verifier
        return verifier, getattr(base, '_formula_edge', False)

    def _frames(self, heartbeat: Any = None) -> Iterator[CapturedFrame]:
        capture = self._capture()
        origin = self.clock()
        verified, fail_streak = False, 0
        if self._buffered_capture:
            capture.origin, capture.duration = origin, self.duration
        continuity = FrameContinuity(VERIFY_PERIOD_SEC)
        async_screen = None
        try:
            verifier, formula_edge = self._start_screen_verifier()
            with_scene_corners = getattr(verifier, 'with_scene_corners', None)
            async_screen = self._screen_state(verifier)
            screen = async_screen or _SynchronousScreen(verifier, self._judge)
            self._configure(capture)
            while self.clock()-origin < self.duration:
                if heartbeat is not None:
                    heartbeat.beat()
                captured, normalized, size = self._read(capture)
                transport_ready, capture = self._transport(capture, origin, captured, normalized, size, continuity)
                normalized, preview, recheck = (self._absolute_image(normalized, captured, size, transport_ready, verified)
                                                if self._use_scene_absolute else (normalized, None, False))
                original = normalized
                normalized, visible, fallback = self._align_input(normalized, captured, transport_ready)
                check_image = (self._screen_check_image(with_scene_corners, normalized, original, visible, formula_edge)
                               if preview is None else preview)
                partial = transport_ready and sum(visible) == 1
                if not partial or fallback:
                    verified, fail_streak = self._check_scene_screen(
                        screen, check_image, size, captured, transport_ready, async_screen is not None, recheck)
                publish, visible = self._publication_sides(visible, partial, fallback, verified, screen,
                                                           check_image, captured, size)
                self._scene_unconfirmed |= preview is not None
                held = self._hold_input(publish, transport_ready, normalized, captured,
                                        continuity, fail_streak, async_screen or verifier)
                if self._assist:
                    guard = self._input_guard
                    self._assist.observe(guard.reason, not held and transport_ready, time.monotonic(), guard.repeated_sec)
                if held:
                    continue
                self._establish_scene_reference(normalized)
                elapsed = captured-origin
                yield CapturedFrame(round(elapsed*RECOGNITION_HZ), elapsed,
                                    captured, self.clock(), normalized,
                                    dropped_before=getattr(capture, 'dropped_before', 0), source_size=size, visible_sides=visible)
                self.sleep(max(0.0, captured+1/RECOGNITION_HZ-self.clock()))
        finally:
            self._close_feedback()
            self._release_capture(capture, async_screen)
            if self._buffered_capture:
                self.dropped = capture.dropped

    def _establish_scene_reference(self, image: Any) -> None:
        tracking = self._scene_alignment
        if tracking is not None and not self._wait_scene_ocr and not tracking.reference:
            tracking.establish(image)

    def _check_scene_screen(self, screen: Any, image: Any, size: Any, captured: float,
                            ready: bool, asynchronous: bool, recheck: bool) -> tuple[bool, int]:
        if asynchronous:
            return self._async_check(screen, image, size, captured, ready, recheck)
        if recheck:
            return screen.update(image, size, captured, ready, recheck)
        return screen.update(image, size, captured, ready)

    @staticmethod
    def _release_capture(capture: Any, async_screen: Any) -> None:
        try:
            capture.release()
        finally:
            if async_screen is not None:
                async_screen.close()

    def _refresh_scene_reference(self, publishable: bool, transport_ready: bool, captured: float) -> None:
        """入力が続く長い画面切替を境に、次の画面で盤位置を取り直す。"""
        tracking = self._scene_alignment
        if publishable or not transport_ready or tracking is None or not tracking.reference:
            self._scene_loss_at = None
        elif self._scene_loss_at is None:
            self._scene_loss_at = captured
        elif captured - self._scene_loss_at >= split.SOFT_HOLD_MAX_SEC:
            self._scene_alignment = tracking.for_new_format()
            self._scene_loss_at = None

    def _hold_input(self, verified: bool, ready: bool, image: Any, captured: float,
                    continuity: FrameContinuity, streak: int, verifier: Any) -> bool:
        """画面として合格しても、映り込みがあれば保留を通知する。"""
        if getattr(self, '_rebase_scene_after_loss', False):
            self._refresh_scene_reference(verified, ready, captured)
        if not check_screen('feedback_result', self._feedback_result, captured):
            self._close_feedback()
        if image is not None and self._feedback_hold():
            return True
        if verified and getattr(self, '_scene_unconfirmed', False):
            # 位置の未確定は入力断ではない。画面検証器の時計はそのまま進める。
            self.input_diagnostics = dict(transport_ready=ready, scene_alignment_hold=True)
            try:
                if self.on_status:
                    self.on_status('verifying')
                else:
                    self.on_hold()
            finally:
                self._scene_unconfirmed = False
            timing.finish(held=True, input_diagnostics=self.input_diagnostics)
            self.sleep(READ_RETRY_SEC)
            return True
        if verified:
            return False
        if self.on_match_end_hold is not None:
            self._feed_match_end_hold(image, captured, ready)
        reason = self._input_guard.reason if self._input_guard.display else None
        if self._result_animation_enabled and ready and image is not None:
            self.result_animation_sample = (image, captured)
        if self._chain_regen_enabled and ready and image is not None:
            self.chain_regen_sample = (image, captured)
        try:
            self._screen_hold(ready, image, continuity, streak, verifier, reason)
        finally:
            if self._result_animation_enabled:
                self.result_animation_sample = None
            if self._chain_regen_enabled:
                self.chain_regen_sample = None
        return True

    def _feed_match_end_hold(self, image: Any, captured: float, ready: bool) -> None:
        """検証workerとOCR等の可変状態を共有せず、最新の画像を独立確認する。"""
        from .live_match_end_feed import eligible
        allowed = False
        if ready:
            if self._match_end_hold_verifier is None:
                self._match_end_hold_verifier = PuyoScreenVerifier(
                    relaxed=self.config.relaxed_verify, allow_entry_alignment=False, allow_formula_edge=False)
            allowed = eligible(image, self._match_end_hold_verifier, feedback_present=self._feedback_present)
        self.on_match_end_hold(image if allowed else None, captured)

    def _async_check(self, state: Any, image: Any, size: Any,
                     captured: float, ready: bool, recheck: bool = False) -> tuple[bool, int]:
        """workerの実時間は対象画像の時刻付きで記録し、認識側の待ちと分離する。"""
        from dataclasses import asdict
        args = (image, size, captured, ready, recheck) if recheck else (image, size, captured, ready)
        result = timing.measure('screen_verify', state.update, *args)
        if state.latest_result is not None:
            record = asdict(state.latest_result)
            if not self._split_diagnostics:
                record.pop('failure', None)   # OFF の診断出力は従来と同じキー集合のまま
            if not state.wait_initial:
                record.update(applied_at=captured, application_delay_sec=state.application_delay_sec,
                              fail_streak=result[1])
            timing.detail(screen_result=record)
        return result

    def _screen_hold(self, ready: bool, image: Any, continuity: FrameContinuity,
                     streak: int, verifier: Any, reason: str | None = None) -> None:
        """保留通知はworkerではなく、入力所有者から従来どおり発行する。"""
        from .distribution_input import is_obs_stopped
        self.input_diagnostics = dict(transport_ready=ready, normalized=image is not None,
            continuity=dict(continuity.diagnostics) if image is not None else None,
            verifier_fail_streak=streak, verifier_fail_limit=self.config.verify_fail_streak)
        if reason is not None:
            self.input_diagnostics['transport_reason'] = reason
        if self._split_diagnostics:
            self.input_diagnostics.update(split.diagnostics(getattr(verifier, 'failure', None), ready))
        if self.on_status:
            transport_phase = 'frozen' if reason == 'repeated' else 'verifying'
            self.on_status(transport_phase if not ready else
                           'obs_stopped' if check_screen('obs_stopped', is_obs_stopped, image) else
                           'overlay_feedback' if getattr(verifier, 'feedback', False) else 'no_puyo_screen')
        else:
            self.on_hold()
        timing.finish(held=True, input_diagnostics=self.input_diagnostics)
        self.sleep(READ_RETRY_SEC)

    def _judge(self, passed: bool, verified: bool, fail_streak: int) -> tuple[bool, int]:
        """検証結果を継続確認の連続不合格数へ反映する。入口 (未検証) の不合格は即不合格 (K=1)。"""
        if passed:
            return True, 0
        fail_streak += 1
        return verified and fail_streak < self.config.verify_fail_streak, fail_streak

    def _decide_color_correction(self, capture: Any) -> bool:
        """色補正の要否。auto は開いた機器のメディアサブタイプ (BufferedCapture 等 get が無い場合は不明扱い)。"""
        mode = self.config.color_correction
        if mode == DEFAULT_COLOR_CORRECTION:
            return False
        getter = getattr(capture, 'get', None)
        subtype = fourcc_to_str(getter(cv2.CAP_PROP_FOURCC)) if callable(getter) else None
        return resolve_correction(mode, subtype)

    @staticmethod
    def _normalize(image: np.ndarray | None) -> np.ndarray | None:
        if image is None or image.ndim != 3 or image.shape[2] != 3 or not image.size:
            return None
        height, width = image.shape[:2]
        if abs(width/height-NATIVE_SIZE[0]/NATIVE_SIZE[1]) > ASPECT_TOLERANCE:
            return None
        return image if (width, height) == NATIVE_SIZE else cv2.resize(image, NATIVE_SIZE)


class DeviceMetadataCapture:
    """既存動画CLIへFPS/尺のみ渡す。実デバイスは認識processだけが開く。"""

    def __init__(self, duration: float) -> None:
        self.duration = duration

    def isOpened(self) -> bool:
        return True

    def get(self, key: int) -> float:
        return {cv2.CAP_PROP_FPS: RECOGNITION_HZ,
                cv2.CAP_PROP_FRAME_COUNT: self.duration*RECOGNITION_HZ,
                cv2.CAP_PROP_FRAME_WIDTH: NATIVE_SIZE[0],
                cv2.CAP_PROP_FRAME_HEIGHT: NATIVE_SIZE[1]}.get(key, 0.0)

    def set(self, key: int, value: float) -> bool:
        return True

    def release(self) -> None:
        pass

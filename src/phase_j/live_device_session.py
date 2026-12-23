"""入力切替を監視し、機器別ウォームアップが終わるまで認識通知を配信しない。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import os
import time
from typing import TYPE_CHECKING, Any, Callable, Iterator

from src.production_config import (FAST_FIRST_BACKGROUND_RECHECK, LIVE_KEEP_FINISHED_MATCH_AFTER_HOLD_ENV,
                                   LIVE_SOFT_HOLD_KEEP_DISPLAY_ENV, RELEASE_LIVE_ENV_DEFAULTS)
from . import live_verify_split as split
from .live_calibration import ColorWarmup
from .live_chain_regen import LiveChainRegenCarry, enabled as chain_regen_enabled
from .live_match_end_feed import ResultAnimationHold, result_animation_enabled
from .live_tsumo_resume import LiveTsumoResume
from .live_device import DeviceConfig, DirectShowSource, VERIFY_PERIOD_SEC
from .live_source import CapturedFrame, FrameSource, RECOGNITION_HZ

if TYPE_CHECKING:
    from .live_finished_match import FinishedMatch


class InputChanged(Exception):
    """captureを解放して新しい設定へ切り替える内部制御。"""


class ConfiguredSource(FrameSource):
    def __init__(self, path: Path, duration: float, on_switch: Callable, on_status: Callable,
                 source_factory: Callable = DirectShowSource,
                 on_format_change: Callable[[], None] | None = None,
                 on_diagnostics: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.path, self.duration = path, duration
        self.on_switch, self.on_status, self.source_factory = on_switch, on_status, source_factory
        self.last_check = float('-inf')
        self.dropped = 0
        self.on_format_change = on_format_change
        self.on_diagnostics = on_diagnostics
        self.on_match_end_hold: Callable[[Any, float, float], None] | None = None

    def check(self, config: DeviceConfig) -> None:
        if time.perf_counter()-self.last_check < VERIFY_PERIOD_SEC:
            return
        self.last_check = time.perf_counter()
        try:
            if DeviceConfig.load(self.path) == config:
                return
        except (OSError, ValueError, KeyError, TypeError):
            pass
        raise InputChanged()

    def __iter__(self) -> Iterator[CapturedFrame]:
        origin = time.perf_counter()
        while time.perf_counter()-origin < self.duration:
            try:
                config = DeviceConfig.load(self.path)
            except (OSError, ValueError, KeyError, TypeError):
                self.on_status('verifying')
                time.sleep(VERIFY_PERIOD_SEC)
                continue
            self.on_switch(config)
            def hold(phase: str) -> None:
                self.check(config)
                if self.on_diagnostics:
                    self.on_diagnostics(dict(getattr(source, 'input_diagnostics', {})))
                self.on_status(phase)
            source = self.source_factory(config, self.duration-(time.perf_counter()-origin),
                                         lambda: hold('verifying'), on_status=hold)
            self.active_source = source
            if self.on_match_end_hold is not None:
                source.on_match_end_hold = lambda image, stamp: self.on_match_end_hold(image, stamp-origin, stamp)
            if config.fast_first_judgment:
                source.on_format_change = self.on_format_change
            iterator = iter(source)
            try:
                for frame in iterator:
                    self.check(config)
                    elapsed = frame.captured_at-origin
                    yield replace(frame, index=round(elapsed*RECOGNITION_HZ), media_sec=elapsed)
            except InputChanged:
                self.on_status('verifying')
                continue
            finally:
                iterator.close()
            break


class DeviceSession:
    """認識器のproxy。機器切替・入力喪失後に履歴と較正を再初期化する。"""

    # live_verify_soft_hold (既定 OFF)。クラス属性の既定にして、属性を手動設定する試験用の構築でも従来どおり動かす。
    # (__getattr__ が未設定の名前を pipe へ委譲するので、getattr の既定値には頼らない)
    _pair_log_path = None
    _pair_log = None
    file_guard_resume = False
    file_resuming = False
    file_score_continuity = None
    file_calibration = None
    _soft_enabled = False
    _soft_hold: split.SoftHoldTimer | None = None
    _soft_keep_display = False   # PUYO_LIVE_SOFT_HOLD_KEEP_DISPLAY (既定 OFF)。soft hold が ON の時だけ効く
    _display_hold: split.SoftHoldTimer | None = None   # 表示を変えない印の期限 (旗が ON の時だけ持つ)
    _in_match = False
    _match_scene_key: str | None = None
    _result_animation: ResultAnimationHold | None = None
    _finished_match: FinishedMatch | None = None
    result_observation = None
    _tsumo_resume: LiveTsumoResume | None = None
    _chain_regen: LiveChainRegenCarry | None = None

    def __init__(self, pipe: Any, path: Path, duration: float, queue: Any) -> None:
        self.pipe, self.queue = pipe, queue
        self._pair_log_path = os.environ.get('PUYO_PAIR_ORDER_LOG')
        from .live_result_observation import ResultObservation
        self.result_observation = ResultObservation.configured()
        self.base_ranges = deepcopy(pipe._reader._classifier._hsv._ranges)
        self.calibrator_template = deepcopy(pipe._online_hsv)
        self.pipe._online_hsv = None
        self.warmup: ColorWarmup | None = None
        self.epoch = -1
        self.publishing_ready = False
        self.last_status: dict | None = None
        self._held = False
        self._calibration_invalid = False
        self._recheck: ColorWarmup | None = None
        self._needs_recheck = False
        self._input_diagnostics: dict[str, Any] = {}
        self._soft_enabled = split.enabled()
        self._soft_hold = split.SoftHoldTimer() if self._soft_enabled else None
        keep = LIVE_SOFT_HOLD_KEEP_DISPLAY_ENV
        self._soft_keep_display = self._soft_enabled and os.getenv(keep, RELEASE_LIVE_ENV_DEFAULTS[keep]) == '1'
        self._display_hold = split.SoftHoldTimer(split.DISPLAY_KEEP_MAX_SEC) if self._soft_keep_display else None
        self._chain_regen = LiveChainRegenCarry() if chain_regen_enabled() else None
        flag = LIVE_KEEP_FINISHED_MATCH_AFTER_HOLD_ENV
        if os.getenv(flag, RELEASE_LIVE_ENV_DEFAULTS[flag]) == '1':
            from .live_finished_match import FinishedMatch
            self._finished_match = FinishedMatch()
        self.source = ConfiguredSource(path, duration, self.switch, self.hold,
                                       on_format_change=self.invalidate_format,
                                       on_diagnostics=self.remember_input_diagnostics)
        from .live_match_end_feed import enabled, feed
        if enabled() and getattr(pipe, '_enable_match_end_pair', False):
            self.source.on_match_end_hold = lambda image, stamp, captured: feed(self, image, stamp, captured)
            if result_animation_enabled():
                self._result_animation = ResultAnimationHold()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.pipe, name)

    def switch(self, config: DeviceConfig, advance_epoch: bool = True) -> None:
        self._match_end_hold_eligible = False
        if self._finished_match is not None and (self.warmup is None or self.warmup.device != config):
            self._finished_match.reset()
        if self._chain_regen is not None:
            self._chain_regen.clear()
        counter = getattr(self.pipe, '_settled_tsumo', None)
        if counter is not None and self.warmup is not None:
            prior = self.warmup.device
            if (prior.name, prior.index) != (config.name, config.index):
                from src.settled_tsumo_count import SettledTsumoCount
                self.pipe._settled_tsumo = SettledTsumoCount()
        self._held, self._calibration_invalid, self._recheck = False, False, None
        self._needs_recheck = False
        self.epoch += int(advance_epoch)
        self.pipe.reset()
        self._tsumo_resume = LiveTsumoResume() if getattr(self.pipe, '_preview_count', None) is not None else None
        self._forget_match()
        hsv = self.pipe._reader._classifier._hsv
        hsv._ranges = deepcopy(self.base_ranges)
        hsv._native_ranges_cache = hsv._native_params_cache = None
        self.warmup = ColorWarmup(config, verification_only=config.verification_only,
                                  calibrator=self.calibrator_template)
        if self.file_calibration is not None:
            warmup, ranges = self.file_calibration
            if not warmup.verification_only:
                hsv.set_color_ranges_from_simple(ranges)
            self.restore_calibration_metadata()
        self.publishing_ready = False
        self.emit(self.warmup.status('verifying'))

    def emit(self, status: dict) -> None:
        status = dict(status, epoch=self.epoch)
        alignment = getattr(self.pipe, '_score_roi_alignment', None)
        if alignment is not None:
            status['score_roi_alignment'] = alignment.status()
        if status != self.last_status:
            # 比較対象へ計装を混ぜず、従来と同じ状態遷移だけを送る。
            self.queue.put(('hold', dict(status, at=time.perf_counter(),
                input_diagnostics=dict(self._input_diagnostics) if status['phase'] != 'ready' else None)))
            self.last_status = status

    def remember_input_diagnostics(self, diagnostics: dict[str, Any]) -> None:
        """入力保留の原因を現在の状態判定と次の状態通知に引き渡す。"""
        self._input_diagnostics = diagnostics

    def hold(self, phase: str) -> None:
        source = getattr(vars(self).get('source'), 'active_source', None)
        if self._finished_match is not None:
            self._finished_match.hold(phase)
        if phase == 'verifying' and getattr(source, '_scene_unconfirmed', False):
            self.publishing_ready = False
            self.emit(self.warmup.status(phase) if self.warmup else dict(phase=phase, progress=0))
            return
        if self._chain_regen is not None:
            locked = self._chain_regen._border_enabled and self._end_locked()
            self._chain_regen.observe_hold(self.pipe, self._input_diagnostics,
                                           getattr(source, 'chain_regen_sample', None),
                                           phase=phase, match_end_locked=locked)
        counter = getattr(self.pipe, '_settled_tsumo', None)
        if counter is not None:
            counter.hold()
        if self._tsumo_resume is not None:
            self._tsumo_resume.hold(phase, self._input_diagnostics)
        waiting = self._result_animation is not None and self._result_animation.keep(self, phase)
        if (waiting or getattr(self, '_match_end_hold_eligible', False)
                or (self.file_score_continuity is not None and self.file_score_continuity.keep(self, phase))):
            self._clear_soft_hold()   # eligible 中は期限を進めない (1fd4b1cf の無期限の抑止はそのまま)
            self.publishing_ready = False
            self.emit(self._kept_state_status(phase))
            return
        if self._keeps_state_on_hold(phase):
            self.publishing_ready = False
            self.emit(self._kept_state_status(phase))
            return
        if (self.warmup is not None and getattr(self.warmup.device, 'fast_first_judgment', False)
                and not self._calibration_invalid):
            self.hold_retaining_calibration(phase, advance_epoch=not self._same_scene_hold(phase))
            return
        if self.warmup is not None and (self.warmup.ready or self.warmup.progress > 0):
            self.switch(self.warmup.device, advance_epoch=not self._held and not self._same_scene_hold(phase))
        self.publishing_ready = False
        self.emit(self.warmup.status(phase) if self.warmup else dict(phase=phase, progress=0))

    def _same_scene_hold(self, phase: str) -> bool:
        """両枠の位置が同じ映像で画面の確かめだけ待つ時は、試合は進めない。"""
        source = getattr(vars(self).get('source'), 'active_source', None)
        tracking = getattr(source, '_scene_alignment', None)
        return bool(tracking is not None and tracking.reference
                    and (all(tracking.visible) or getattr(source, '_scene_unconfirmed', False))
                    and phase == 'no_puyo_screen'
                    and self._input_diagnostics.get('transport_ready') is True)

    @staticmethod
    def _verified_scene_key(source: Any) -> str | None:
        verifier = getattr(source, 'screen_verifier', None)
        return getattr(verifier, 'source_key', None) if getattr(verifier, '_scene_guard', False) else None

    def _same_match_screen_recheck(self, phase: str) -> bool:
        """同じ画面の両枠が残る試合中は、短い再確認で台帳を捨てない。

        大連鎖のカットイン (光の帯が両盤の上を横切る演出) のコマでは、両盤の位置が 1 コマだけ未確定になる。
        入力が正常で画面の識別子も同じなら、両枠が見えている時と同じく期限内は保つ (12/11 PC1:
        video_oiu_4YqJFTdFhrE_04 の 60.767 秒で 10 連鎖が 5 連鎖と 10 連鎖に割れた)。
        """
        key = self._match_scene_key
        if phase != 'no_puyo_screen' or key is None:
            return False
        source = getattr(vars(self).get('source'), 'active_source', None)
        tracking = getattr(source, '_scene_alignment', None)
        diagnostics = getattr(source, 'input_diagnostics', {})
        return bool(tracking is not None and tracking.reference
                    and (all(tracking.visible) or getattr(source, '_scene_unconfirmed', False))
                    and diagnostics.get('transport_ready') is True
                    and self._verified_scene_key(source) == key)

    def _keeps_state_on_hold(self, phase: str) -> bool:
        """試合中の一時的な検証失敗は、入力と画面を確かめて期限内だけ保留する。"""
        if not self._soft_enabled or self.warmup is None:
            return False
        if not (self.warmup.ready or self.warmup.progress > 0):
            return False
        transient = self._input_diagnostics.get(split.KIND_KEY) == split.KIND_TRANSIENT
        if not self._in_match or not (transient or self._same_match_screen_recheck(phase)):
            self._clear_soft_hold()
            return False
        return self._soft_hold.within_limit()

    def _kept_state_status(self, phase: str) -> dict[str, Any]:
        """状態を保つ保留の通知。旗が ON で _display_keeps が真の時だけ、表示を変えない印 (state_kept) を付ける。

        公開側 (LivePublisher.input_pending) は印のある通知では直前の勝率を出したままにする
        (12/12 PC1: 連鎖の演出で盤の外枠の 1 辺が落ちると、試合中なのに「試合待ち」で勝率が 0.7〜3.1 秒消えた)。
        状態を捨てる保留 (期限切れ・入力の異常) と、OBS の停止・映り込みの案内には印を付けない。
        """
        status = self.warmup.status(phase) if self.warmup else dict(phase=phase, progress=0)
        if self._display_keeps(phase):
            status = dict(status, state_kept=True)
        return status

    def _display_keeps(self, phase: str) -> bool:
        """試合中に状態を保つ画面の保留なら、表示の期限内は真 (旗 OFF は常に偽)。失敗の種類では選ばない。

        状態を保つ道は 3 つ (期限内の保留 _keeps_state_on_hold、ゲーム画面らしい時の期限なしの保持
        _match_end_hold_eligible ほか、勝ち負けの演出の保持) あり、どれにも同じ判定を使う (12/12 PC1 段 2g:
        期限なしの保持が印なしで「試合待ち」を出した)。失敗の種類 (外枠 1 辺・得点欄だけ・外枠 2 辺など) で選ぶと、
        実時間の確かめのたびに別の種類の漏れが出た (video_39_01 の 122 秒は連鎖の演出で外枠 2 辺) ので、種類は見ない。
        決着の後に印を使わない判断は LivePublisher の側 (この試合の決着 = 片側の死亡の確定をもう受け取ったか) で行う
        (段 2g: 決着直後の保留に印が付き「判定中」が出た)。ここで外すのは試合の外・終了の検出の固定・入力の異常
        (transport_ready が偽) だけ。期限なしの保持は保留の期限を進めないので、表示の期限は別に数え、
        画面を再確認した時 (update) と試合を忘れた時に消す。表示の期限は状態を保つ期限 (8 秒) より短い
        split.DISPLAY_KEEP_MAX_SEC (段 2h: 決着が保留の前に届かない試合で、試合の後に古い勝率と「判定中」が残った)。
        """
        if (not self._soft_keep_display or phase != 'no_puyo_screen' or not self._in_match
                or self._input_diagnostics.get('transport_ready') is False or self._end_locked()):
            self._clear_display_hold()
            return False
        if self._display_hold is None:   # 属性を手動設定する試験用の構築
            self._display_hold = split.SoftHoldTimer(split.DISPLAY_KEEP_MAX_SEC)
        return self._display_hold.within_limit()

    def _end_locked(self) -> bool:
        """終了の検出 (やった!・ばたんきゅーの組) が固定しているか。認識の結果と検出器の両方を見る。"""
        detector = getattr(self.pipe, '_match_end_detector', None)
        return bool(getattr(self.pipe, '_last_match_end_locked', False)
                    or getattr(detector, 'lock_started_t', None) is not None)

    def _clear_display_hold(self) -> None:
        """表示を変えない印の期限の起点を消す。タイマーが無い (旗 OFF) なら何もしない。"""
        if self._display_hold is not None:
            self._display_hold.clear()

    def _clear_soft_hold(self) -> None:
        """保留の期限の起点を消す (復帰・eligible・reset のとき)。タイマーが無い (OFF) なら何もしない。"""
        if self._soft_hold is not None:
            self._soft_hold.clear()

    def _forget_match(self) -> None:
        """pipe.reset() の直後に、試合中の画面と保留期限を破棄する。"""
        self._match_scene_key = None
        if self._result_animation is not None:
            self._result_animation.started = None
        if self._soft_enabled or self._result_animation is not None:
            self._in_match = False
            self._clear_soft_hold()
            self._clear_display_hold()

    def invalidate_format(self) -> None:
        """解像度変更は、次の既存holdで較正も初期化する。"""
        self._calibration_invalid = True
        if self._finished_match is not None:
            self._finished_match.reset()
        if self._chain_regen is not None:
            self._chain_regen.clear()
        if self._tsumo_resume is not None:
            self._tsumo_resume = LiveTsumoResume()

    def hold_retaining_calibration(self, phase: str, advance_epoch: bool = True) -> None:
        """保留の初回だけ従来の世代更新・履歴リセットを行い、較正だけ残す。"""
        if not self._held and (self.warmup.ready or self.warmup.progress > 0):
            self.epoch += int(advance_epoch)
            if self._tsumo_resume is not None:
                self._tsumo_resume.hold(phase, self._input_diagnostics, resetting=True)
            if self._chain_regen is not None:
                self._chain_regen.hold(self.pipe, self._input_diagnostics, same_scene=not advance_epoch)
            self.pipe.reset()
            self._forget_match()
            self._recheck = None
            self._needs_recheck = self.warmup.ready
            self.emit(self.warmup.status('verifying'))
            self._held = True
        self.publishing_ready = False
        self.emit(self.warmup.status(phase))

    def recheck_calibration(self, image: Any, result: Any) -> bool:
        """既存の保存profile照合を裏で継続し、色ずれ時だけ全サンプル再収集へ戻す。"""
        if not self._needs_recheck or not self.warmup.ready:
            return False
        if self._recheck is None:
            self._recheck = ColorWarmup(self.warmup.device, self.warmup.verification_only,
                                        self.calibrator_template)
        self._recheck.observe(image, result, self.pipe._reader._classifier)
        if (FAST_FIRST_BACKGROUND_RECHECK and self.warmup.verification_only
                and self.warmup.device.fast_first_judgment):
            # 検証専用では新旧どちらの範囲も認識器へ適用しない。履歴は壊さず収集する。
            if self._recheck.ready:
                self.warmup = self._recheck
                self._recheck, self._needs_recheck = None, False
            return False
        if self._recheck.changed_profile:
            recheck = self._recheck
            # 色ずれは入力世代の変更ではない。既存の照合失敗と同じく強制境界を増やさない。
            if self._chain_regen is not None:
                self._chain_regen.clear()
            self.pipe.reset()
            if self._tsumo_resume is not None:
                self._tsumo_resume = LiveTsumoResume()
            self._forget_match()
            hsv = self.pipe._reader._classifier._hsv
            hsv._ranges = deepcopy(self.base_ranges)
            hsv._native_ranges_cache = hsv._native_params_cache = None
            self.publishing_ready = False
            self._recheck, self._needs_recheck = None, False
            self.warmup = recheck
            if recheck.ready and not recheck.verification_only:
                # 同じ観測で全量収集まで済んだ場合も、初期値へ戻した補正を再適用する。
                recheck.advance(self.pipe._reader._classifier)
            self.emit(self.warmup.status())
            return True
        elif self._recheck.ready:
            self._recheck = None
            self._needs_recheck = False
        return False

    def update(self, index: int, stamp: float, image: Any) -> Any:
        if self._pair_log_path or getattr(self, 'training_saver', None) is not None:
            from .live_pair_order import attach_live
            attach_live(self)
        self._match_end_hold_eligible = False
        self._held = False
        alignment, tracking = self._set_input_offsets(image, stamp)
        self.restore_calibration_metadata()
        absolute = getattr(tracking, 'absolute', None)
        if absolute is not None and absolute.confirmed_at is not None and absolute.transform[0] != 1.:
            result = self.pipe.update(index, stamp, image, scaled_input=True)
        else:
            result = self.pipe.update(index, stamp, image)
        if self.result_observation is not None:
            self.result_observation.update(image, stamp, getattr(self.pipe, '_match_end_detector', None))
        if tracking is not None and alignment is not None and not tracking.ocr_offsets:
            if all(alignment.side_ready(side) for side in ('1P', '2P')):
                tracking.establish(image)
                tracking.ocr_offsets = alignment.offsets.copy()
        result, internal = self._display_result(result)
        if self._tsumo_resume is not None:
            self._tsumo_resume.observe(self.pipe._preview_count, internal, stamp)
        if self._result_animation is not None:
            self._result_animation.started = None
        if self._soft_enabled or self._result_animation is not None:
            # 画面を再確認したので、一時保留の起点と直近の試合状態を更新する。
            self._in_match = bool(getattr(internal, 'is_match_active', False))
            source = getattr(vars(self).get('source'), 'active_source', None)
            self._match_scene_key = self._verified_scene_key(source) if self._in_match else None
            self._clear_soft_hold()
            self._clear_display_hold()
        if getattr(getattr(self.warmup, 'device', None), 'fast_first_judgment', False):
            if self.recheck_calibration(image, internal):
                return result
        status = self._observe_warmup(image, internal)
        if self.file_resuming and self.publishing_ready:
            if internal.p1.score is None or internal.p2.score is None:
                self.publishing_ready = False
                status = self.warmup.status('no_puyo_screen' if self.waiting_after_finish
                                            else 'score_unconfirmed_after_hold')
        if self.file_guard_resume and self.publishing_ready:
            from .live_file_score_continuity import remember_scores
            remember_scores(self, internal, stamp)
        self.restore_calibration_metadata()
        self.emit(status)
        return result

    def _set_input_offsets(self, image: Any, stamp: float) -> tuple[Any, Any]:
        alignment = getattr(self.pipe, '_match_score_alignment', None)
        source = getattr(self.source, 'active_source', None)
        tracking = getattr(source, '_scene_alignment', None)
        if alignment is not None and (tracking is not None or getattr(alignment, 'scene_offsets', None)):
            alignment.set_scene_offsets(tracking.ocr_offsets if tracking is not None and tracking.changed else {})
        entry = getattr(source, 'entry_score_alignment', None)
        if alignment is not None:
            alignment.entry_offsets = entry.offsets.copy() if entry is not None else {}
        elif entry is not None:
            legacy = getattr(self.pipe, '_score_roi_alignment', None)
            if legacy is not None:
                legacy.recheck_input(image, stamp, entry.offsets)
        return alignment, tracking

    def _observe_warmup(self, image: Any, internal: Any) -> dict:
        previously_ready = self.warmup.ready
        if self.file_calibration is not None:
            from .live_file_precalibration import start_when_playing
            start_when_playing(self, internal, image)
        status = self.warmup.observe(image, internal, self.pipe._reader._classifier)
        if self.file_guard_resume and self.warmup.ready:
            self.file_calibration = None
        self.publishing_ready = self.warmup.ready
        if self.warmup.ready and not previously_ready and not self.warmup.verification_only:
            # 補正前の確定盤面を公開せず、補正後の画面から履歴を作り直す。
            if self._chain_regen is not None:
                self._chain_regen.clear()
            self.pipe.reset()
            if self._tsumo_resume is not None:
                self._tsumo_resume = LiveTsumoResume()
            self._forget_match()
            self.publishing_ready = False
        return status

    def _display_result(self, result: Any) -> tuple[Any, Any]:
        from src.row1_publication import evaluation_result

        internal = evaluation_result(result)
        if self._finished_match is not None and self._finished_match.observe(internal) and internal.is_match_active:
            return replace(result, is_match_active=False), replace(internal, is_match_active=False)
        return result, internal

    @property
    def waiting_after_finish(self) -> bool:
        return self._finished_match is not None and self._finished_match.waiting

    def hold_finished_match(self) -> None:
        """片側の得点だけが読める時も、画面の再確認を続ける。"""
        self.publishing_ready = False
        self.emit(self.warmup.status('no_puyo_screen') if self.warmup else dict(phase='no_puyo_screen', progress=0))

    def restore_calibration_metadata(self) -> None:
        """較正済み色を既存のresyncガードへ通知する。試合reset後も維持する。"""
        warmup = self.file_calibration[0] if self.file_calibration is not None else self.warmup
        if warmup and warmup.ready:
            self.pipe._online_hsv_injected = True
            self.pipe._online_hsv_injected_colors = {
                c for c in (1, 2, 3, 4, 5) if warmup.calibrator.is_ready(c)}

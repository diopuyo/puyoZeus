"""24hは起動時に選んだ1モデルを使い続ける。EX欠測も同じモデルで推論する。"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from .live_24h_config import ENV_MODEL, ama_enabled, ex_settings
from .live_24h_model import LEARNING_COLUMNS, RETR_COLUMNS, SECOND_COLUMNS, XC_COLUMNS, load_model
from .live_ex_delay import DelayedAsyncEx
from .live_ex_hold import HOLD_SEC
from .live_xc_fill_frac import XC_FILL_FRAC_COLUMNS, fill_fractions
from src.b3_counter_x2d import CounterForecast, FC_COLUMNS, RETD_COLUMNS, RETD_MISSING, RetDResult, X2D_COLUMNS
from src.production_config import counter_x2d_cols_enabled, prefire_layer_enabled
from src.prob_temperature import TRANSFORM_PATH, V2_ENSEMBLE_SHA256, apply_temperature, load_temperature
from src.counter_fire_shift import CounterFireShift, load_shift
from src.midgame_board_layer import load_layer
from src.midgame_board_wrapper import MidgameBoardLayer, apply_midgame

MS = 1000.0


class Live24h:
    def __init__(self, output: Path, model: Any = None, settings: dict | None = None,
                 worker_factory: Callable = DelayedAsyncEx, clock: Callable = perf_counter,
                 use_ama: bool | None = None, temperature_path: Path = TRANSFORM_PATH,
                 temperature_enabled: bool | None = None,
                 counter_fire_shift_enabled: bool | None = None,
                 midgame_board_layer_enabled: bool | None = None) -> None:
        self.ama = ama_enabled() if use_ama is None else use_ama
        self.model = load_model(Path(os.environ[ENV_MODEL])) if self.ama and model is None else model
        manifest = getattr(self.model, 'manifest', None) if self.ama else None
        self.temperature = load_temperature(temperature_path, temperature_enabled,
                                            ensemble_sha256=getattr(manifest, 'sha256', None))
        self.counter_fire_shift = CounterFireShift(load_shift(enabled=counter_fire_shift_enabled))
        if self.counter_fire_shift.model is not None and self.temperature is None:
            raise ValueError('撃ち返し補正には24層温度較正を有効にしてください')
        self.midgame_board_layer = MidgameBoardLayer(load_layer(enabled=midgame_board_layer_enabled))
        if self.midgame_board_layer.model is not None and self.temperature is None:
            raise ValueError('中盤補正には24層温度較正を有効にしてください')
        self.prefire_layer = None
        self.last_prefire: dict | None = None
        if self.ama and prefire_layer_enabled():
            if (self.temperature is None or getattr(manifest, 'sha256', None) != V2_ENSEMBLE_SHA256
                    or self.counter_fire_shift.model is not None):
                raise ValueError('L2H_live には 0.7.2 の X2D と温度較正が必要です')
            from src.prefire_layer import PrefireLayer
            self.prefire_layer = PrefireLayer()
        self.clock, self.worker = clock, None
        from .live_ex_arrival_hold import create as create_arrival_hold
        self.arrival_hold = create_arrival_hold(self.ama)
        self.media_t: float | None = None
        self.ex_columns = LEARNING_COLUMNS
        self.fill_frac_columns: tuple[str, ...] = ()
        self.epoch: Any = None
        self.game: int | None = None
        self.base_result: dict | None = None
        self.signature: Any = None
        self.revision = 0
        self.last = dict(model_source='C2+EX' if self.ama else 'C2',
                         missing_reason='not_completed' if self.ama else 'ama_off')
        self.audit = (output / 'live_24h.jsonl').open('x', encoding='utf-8')
        self.counter_x2d: CounterForecast | None = None
        self.counter_model_columns: frozenset[str] = frozenset()
        self.counter_reads_retd = False
        self.counter_return: RetDResult | None = None
        try:
            if self.ama:
                self._configure_model_columns()
                settings = settings if settings is not None else ex_settings()
                self.worker = worker_factory(settings)
            self.settings = dict(settings or {})
            self.write(dict(kind='settings', ama=self.ama, settings=settings,
                            model=os.environ.get(ENV_MODEL) if self.ama else None))
        except Exception:
            self.audit.close()
            raise

    def _configure_model_columns(self) -> None:
        from ._live_ex_frozen.src.dl1k_retr import VISIBLE_COLUMNS, visible_enabled
        from .live_retr_use_cols import USE_COLUMNS, enabled as use_cols_enabled

        columns = {c for part in ('static', 'exchange')
                   for c in getattr(getattr(self.model, part, None), 'columns', ())}
        self.fill_frac_columns = tuple(c for c in XC_FILL_FRAC_COLUMNS if c in columns)
        if self.fill_frac_columns:
            columns.update(XC_COLUMNS)
        self.ex_columns += tuple(c for c in (*RETR_COLUMNS, *SECOND_COLUMNS, *XC_COLUMNS) if c in columns)
        use_columns = tuple(c for c in USE_COLUMNS if c in columns)
        if use_columns and not use_cols_enabled():
            raise ValueError('このモデルには返しの使う時点の列 (PUYO_RETR_USE_COLS=1) が必要です')
        self.ex_columns += use_columns
        if visible_enabled():
            self.ex_columns += VISIBLE_COLUMNS
        self.counter_model_columns = frozenset(columns.intersection(X2D_COLUMNS))
        self.counter_reads_retd = bool(self.counter_model_columns.intersection(RETD_COLUMNS))
        if counter_x2d_cols_enabled():
            self.counter_x2d = CounterForecast()
        elif self.counter_model_columns:
            raise ValueError('このモデルには返しの列 (PUYO_COUNTER_X2D_COLS=1) が必要です')

    def update(self, frame: dict, epoch: int, captured_at: float) -> None:
        if epoch != self.epoch or frame['game_idx'] != self.game:
            self.base_result, self.signature = None, None
            if getattr(self, 'counter_x2d', None) is not None:
                self.counter_x2d = CounterForecast()
                self.counter_return = None
            if getattr(self, 'counter_fire_shift', None) is not None:
                self.counter_fire_shift.reset()
            if getattr(self, 'midgame_board_layer', None) is not None:
                self.midgame_board_layer.reset()
            if getattr(self, 'arrival_hold', None) is not None:
                self.arrival_hold.reset()
        self.epoch, self.game = epoch, frame['game_idx']
        self.media_t = frame.get('t_sec')
        if getattr(self, 'midgame_board_layer', None) is not None:
            self.midgame_board_layer.observe(frame)
        if self.worker is not None:
            if self.settings.get('row_time', False) or self.settings.get('xc_same_time', False):
                from src.b3_eval_adapter import MAX_HOLD_SEC
                oldest = frame['t_sec'] - MAX_HOLD_SEC
                if self.base_result is not None:
                    oldest = min(oldest, self.base_result['t_sec'])
                self.worker.protect_rows(oldest, epoch)
            self.worker.poll()
            self.flush_events()
            if '_ex' not in frame:
                raise ValueError('24h ama ONのEX観測がありません')
            self.worker.submit(frame['_ex'], epoch, captured_at)

    def selection(self, result: dict) -> tuple[dict, Any, str]:
        select = getattr(self.worker, 'held_available', self.worker.available)
        selected_at = self.clock()
        extra, reason = select(selected_at, result['t_sec'],
                               admitted_at=result.get('captured_at'))
        if (result.get('row', {}).get('_light_candidates') == [] and extra is not None
                and extra.get('light_scenarios')):
            extra, reason = None, 'candidate_condition_changed'
        values = {name: math.nan for name in self.ex_columns}
        if extra is not None:
            values = {name: extra['extra'].get(name, math.nan) for name in self.ex_columns}
        signature = None if extra is None else (extra['epoch'], extra['serial'])
        xc_audit = self.select_xc(values, result['t_sec'], extra)
        if xc_audit.get('xc_source') == 'same_time':
            signature = (signature, 'xc', xc_audit['xc_serial'])
        self.selection_audit = dict(selected_at=self.clock(),
                                    hold={} if extra is None else extra.get('hold_audit', {}),
                                    availability=getattr(self.worker, 'availability_audit', {}))
        if getattr(self, 'settings', {}).get('xc_same_time', False):
            self.selection_audit.update(xc_audit)
        if os.environ.get('PUYO_LIVE_EX_AUDIT') == '1':
            self.write(dict(kind='ex_selection', frame=result['frame'], t=result['t_sec'],
                            selected_at=selected_at, reason=reason, **xc_audit,
                                    **self.worker.selection_record(result['t_sec'], extra)))
        from .live_light_probability import SCENARIOS, selected_values
        scenarios = selected_values(self, extra, result['t_sec'], result.get('row'))
        if scenarios:
            values[SCENARIOS] = scenarios
        if getattr(self, 'counter_reads_retd', False):
            source = self.counter_return
            retd = RETD_MISSING if source is None else source.columns()
            values.update(retd)
            for scenario in scenarios:
                scenario['values'].update(retd)
        return values, signature, reason

    def select_xc(self, values: dict, t: float, extra: dict | None) -> dict:
        from .live_ex_xc_same_time import select_xc
        history = getattr(self.worker, 'xc_history', None)
        key = history.key_at(t) if getattr(self, 'settings', {}).get('xc_same_time', False) and history else {}
        return select_xc(values, key, extra)

    def infer(self, row: dict, values: dict) -> float:
        from .live_light_probability import SCENARIOS, weighted_infer
        if values.get(SCENARIOS):
            return weighted_infer(self, row, values)
        return self.infer_single(row, values)

    def inference_row(self, row: dict, values: dict) -> dict:
        """学習時の列名に合わせ、候補行は同じ発火前の基準で計算する。"""
        values.update(fill_fractions(values, self.fill_frac_columns))
        merged = dict(row, **values)
        columns = getattr(self, 'counter_model_columns', None)
        if columns:
            for name in RETD_COLUMNS:
                if name not in columns:
                    merged.pop(name, None)
            if columns.intersection(FC_COLUMNS):
                merged.update((k, v) for k, v in self.counter_x2d.values(row).items() if k in columns)
        return merged

    def infer_single(self, row: dict, values: dict) -> float:
        # 推論中に xc が失効した場合も、欠測にした元の列から作り直す。
        merged = self.inference_row(row, values)
        probability = self.model.predict_row(merged)
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError('24hモデルの予測が有限な確率ではありません')
        return apply_temperature(float(probability), merged, self.temperature)

    def infer_candidates(self, rows: list[dict], values: list[dict]) -> list[float]:
        from .live_light_batch import predict_rows
        merged = [self.inference_row(row, extra) for row, extra in zip(rows, values)]
        probabilities = predict_rows(self.model, merged)
        if len(probabilities) != len(merged) or any(
                not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities):
            raise ValueError('24hモデルの予測が有限な確率ではありません')
        return [apply_temperature(float(value), row, self.temperature)
                for value, row in zip(probabilities, merged)]

    def _set_base_result(self, result: dict) -> None:
        counter = getattr(self, 'counter_x2d', None)
        if counter is not None and self.base_result is not result:
            counter.observe(result['row'])
            select = getattr(self.worker, 'retd_available', None)
            self.counter_return = None if select is None else select(result)
        self.base_result = result

    def _learning_values(self, row: dict, values: dict) -> dict:
        counter = getattr(self, 'counter_x2d', None)
        if counter is None:
            return values
        learning = {k: v for k, v in values.items() if k not in RETD_COLUMNS}
        learning.update(counter.values(row))
        source = self.counter_return
        learning.update(RETD_MISSING if source is None else source.columns())
        self.selection_audit['retD_source'] = None if source is None else dict(
            index=source.index, input_t=source.input_t, eligible_t=source.eligible_t)
        return learning

    def predict(self, result: dict) -> float:
        if not self.ama:
            return result['raw_probability']
        self._set_base_result(result)
        started = self.clock()
        values, signature, reason = self.selection(result)
        probability = self.infer(result['row'], values)
        current_values, current, after_reason = self.selection(result)
        if current != signature and values.get('_light_scenarios') and current_values.get('_light_scenarios'):
            # 行時刻で選び直した因果的な写しを使う。新着だけを理由に欠測化しない。
            values = current_values
            probability = self.infer(result['row'], values)
            signature, reason = current, 'reselected_during_inference:' + after_reason
        if current != signature:
            # xcだけの変更ならEX・retRは保持し、それ以外は従来どおり全欠測。
            from .live_ex_xc_same_time import ex_signature
            xc_only = ex_signature(current) == ex_signature(signature)
            missing = XC_COLUMNS if xc_only else self.ex_columns
            values.update({name: math.nan for name in missing if name in values})
            for candidate in values.get('_light_scenarios', []):
                candidate['values'].update({name: math.nan for name in missing
                                            if name in candidate['values']})
            probability = self.infer(result['row'], values)
            signature = ex_signature(signature) if xc_only else None
            reason = 'changed_during_inference:' + after_reason
            if self.settings.get('xc_same_time', False):
                self.selection_audit.update(self.select_xc_missing(values))
        if getattr(self, 'counter_fire_shift', None) is not None:
            probability = self.counter_fire_shift.apply(
                probability, result['t_sec'], dict(result['row'], **values))
        probability = apply_midgame(self, probability, result, values)
        return self._publish_prediction(result, values, signature, reason, probability, started)

    def _publish_prediction(self, result: dict, values: dict, signature: Any,
                            reason: str, probability: float, started: float) -> float:
        layer = getattr(self, 'prefire_layer', None)
        audit = {}
        if layer is not None:
            learning = self._learning_values(result['row'], values)
            probability, audit = layer.predict(probability, result['row'], learning)
            self.last_prefire = audit
        # 表示だけの保ち (既定 OFF)。記録の raw_probability と入力の列は推論のまま。
        from .live_ex_arrival_hold import project_prediction
        from .live_ex_xc_same_time import ex_signature as used_signature
        shown, hold_audit = project_prediction(
            self, result, used_signature(signature) is not None, probability)
        self.signature = signature
        self.revision += 1
        self.last = dict(model_source='C2+EX', missing_reason=reason,
                         ex_request=signature, ex_inference_ms=(self.clock()-started)*MS)
        if values.get('_light_scenarios'):
            self.last['light_posterior'] = self.light_audit
        if layer is None:
            learning = self._learning_values(result['row'], values)
        self.write(dict(kind='prediction', frame=result['frame'], t_sec=result['t_sec'],
                        raw_probability=probability, learning=learning,
                        **self.selection_audit, **self.last, **hold_audit, **audit))
        self.flush_events()
        return shown

    def select_xc_missing(self, values: dict) -> dict:
        from .live_ex_xc_same_time import select_xc
        return select_xc(values, {}, None)

    def revalidate(self, display: Any) -> None:
        """行を延命せずEX失効を再検査する。行時刻より後の完成を遡って足さない。"""
        result = self.base_result
        if not self.ama or result is None or result['epoch'] != self.epoch or display.failed:
            return
        from .live_ex_arrival_hold import release_expired
        release_expired(self, display)
        _, current, _ = self.selection(result)
        if current == self.signature:
            return
        try:
            display.probability = self.predict(result)
        except Exception as exc:
            display.failed = True
            self.write(dict(kind='error', error=repr(exc)))

    def decorate(self, row: dict) -> None:
        row['live24h'] = dict(ama=self.ama, revision=self.revision, **self.last)
        row['b3_model_label'] = '撃ち合い+B3' if self.ama else '実戦勝率: B3 (C2)'
        if 'judgment_id' in row:
            row['judgment_id'] = (*row['judgment_id'], self.revision)
        from .live_ex_arrival_hold import mark as mark_arrival_hold
        mark_arrival_hold(self, row)

    def record_config(self, value: dict) -> None:
        """実際に推論するモデルと、特徴だけを作る旧モデルを記録で区別する。"""
        if getattr(self, 'prefire_layer', None) is not None:
            value['prefire_layer'] = dict(enabled=True, model_sha256=self.prefire_layer.model_sha256)
        value['live24h'] = dict(ama=self.ama, model_source=self.last['model_source'],
                                logical_delay_ms=self.settings.get('logical_delay_ms'),
                                work_limit=self.settings.get('work_limit'), hold_sec=HOLD_SEC)
        if self.ama:
            from .live_obs_trial import C2_FEATURE_COLUMNS
            from src.b3_source import sha256_file
            from src.b3_ensemble import ensemble_record
            path = Path(os.environ[ENV_MODEL])
            value.update(feature_model=value['model'], feature_model_sha256=value['model_sha256'],
                         model=str(path), model_sha256=sha256_file(path), trial_model='C2+EX',
                         feature_columns=C2_FEATURE_COLUMNS + len(self.ex_columns), static_columns=len(self.model.static.columns),
                         exchange_columns=len(self.model.exchange.columns), **ensemble_record(self.model))

    def write(self, value: dict) -> None:
        self.audit.write(json.dumps(value, ensure_ascii=False, default=str) + '\n')
        self.audit.flush()

    def flush_events(self) -> None:
        if self.worker is None:
            return
        for event in self.worker.take_events():
            if event['kind'] == 'result':
                value = dict(event['value'])
                detail = value.pop('result', None)
                if detail:
                    value.update(compute_ms=detail.get('compute_ms'), failure=detail.get('failure'),
                                 work=(detail.get('output') or {}).get('work_units'))
                    value.update({k: detail.get(k) for k in (
                        'retr_why', 'retr_ms', 'retr_diag', 'retr_attack',
                        'xc_why', 'xc_diag', 'compute_ms_by_stage', 'retr_ama')})
                    if getattr(self, 'settings', {}).get('xc_same_time', False):
                        value['xc'] = detail.get('xc')
                event = dict(kind='result', value=value)
            self.write(event)

    def close(self) -> None:
        if self.worker is not None:
            self.worker.close()
            self.flush_events()
        self.audit.close()

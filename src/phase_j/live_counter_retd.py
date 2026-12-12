"""全入力の retD を順に計算し、通常の EX と独立に配信へ渡す。"""
from __future__ import annotations

import math
import multiprocessing as mp
from dataclasses import replace
from queue import Empty
from threading import Lock, Thread
from time import perf_counter
from typing import Any

from src.b3_counter_x2d import (MS_PER_SEC, RETD_COLUMNS, RETD_MISSING, RetDHistory, RetDResult,
                               retd_publish_time)
from src.b3_eval_adapter import MAX_HOLD_SEC
from .live_ex_async import CLOSE_SEC, POLL_SEC
from .live_ex_runtime import create_engine


class RetDComputer:
    """観測・持ち越し・AMA キャッシュを同じ入力列で進める。"""

    def __init__(self, settings: dict) -> None:
        self.settings = settings
        self.engine: Any = None
        self.epoch: Any = None
        self.error: str | None = None

    def calculate(self, packet: dict, epoch: Any, index: int) -> RetDResult:
        from ._live_ex_frozen.src.dl1k_retr import compute_retr

        if self.engine is None or self.epoch != epoch:
            self.close()
            self.engine, self.epoch = create_engine(self.settings, epoch), epoch
        self.engine.observe(packet)
        started = perf_counter()
        engine = self.engine.engine
        extra = RETD_MISSING
        # 台帳と両側の盤がそろう前は、射影の入力がまだない。
        if engine.state.sl_snap and all(side.board is not None for side in engine.state.sides):
            try:
                extra, _ = compute_retr(engine, engine.projection(), counter_x2d=True)
            except Exception as exc:
                self.error = repr(exc)
        completed = perf_counter()
        input_t = packet['t']
        return RetDResult(index, input_t, packet['game'],
                          retd_publish_time(input_t, (completed - started) * MS_PER_SEC),
                          tuple(extra[name] for name in RETD_COLUMNS), completed)

    def close(self) -> None:
        if self.engine is not None:
            self.engine.close()
            self.engine = None


def serve_retd(inputs: Any, outputs: Any, settings: dict, stop: Any) -> None:
    from .live_power import apply_power_policy
    from .live_priority import lower_background
    from .live_retr_v2_config import configure_retr_worker

    apply_power_policy()
    lower_background(idle=True)
    computer = RetDComputer(settings)
    try:
        configure_retr_worker(settings)
        while not stop.is_set():
            try:
                request = inputs.get(timeout=POLL_SEC)
            except Empty:
                continue
            if request is None or stop.is_set():
                break
            packet, epoch, index = request
            outputs.put((epoch, computer.calculate(packet, epoch, index), computer.error))
            computer.error = None
    except Exception as exc:
        outputs.put((None, None, repr(exc)))
    finally:
        computer.close()


class AsyncRetD:
    def __init__(self, settings: dict) -> None:
        ctx = mp.get_context('spawn')
        self.inputs, self.outputs = ctx.Queue(), ctx.Queue()
        self.stop = ctx.Event()
        self.history = RetDHistory()
        self.epoch: Any = None
        self.error: str | None = None
        self.lock = Lock()
        self.process = ctx.Process(target=serve_retd, args=(self.inputs, self.outputs, settings, self.stop),
                                   name='live-counter-retd')
        self.process.start()
        self.reader = Thread(target=self._receive, name='live-counter-retd-receiver', daemon=True)
        try:
            self.reader.start()
        except Exception:
            self.stop.set()
            self.process.join(CLOSE_SEC)
            self.inputs.close()
            self.outputs.close()
            raise

    def _receive(self) -> None:
        """計算子の結果を受け取り、配信本体はメモリ上の履歴だけを読む。"""
        try:
            while True:
                try:
                    epoch, result, error = self.outputs.get(timeout=POLL_SEC)
                except Empty:
                    if not self.process.is_alive():
                        if self.process.exitcode:
                            self.error = f'retD_exit:{self.process.exitcode}'
                        break
                    continue
                if error is not None:
                    self.error = error
                if result is not None:
                    result = replace(result, available_at=perf_counter())
                    with self.lock:
                        if epoch != self.epoch:
                            self.history.results.clear()
                            self.epoch = epoch
                        self.history.results.append(result)
                        self.history.prune(result.input_t - MAX_HOLD_SEC)
        except (OSError, EOFError) as exc:
            self.error = repr(exc)
        finally:
            self.stop.set()

    def select(self, row: dict) -> RetDResult | None:
        admitted_at = row.get('captured_at')
        with self.lock:
            if row['epoch'] != self.epoch:
                return None
            return self.history.select(row['t_sec'], row['game'],
                                       admitted_at=math.inf if admitted_at is None else admitted_at)

    def close(self) -> None:
        self.stop.set()
        self.inputs.put(None)
        self.inputs.cancel_join_thread()
        self.process.join(CLOSE_SEC * 2)
        if self.process.is_alive():
            self.error = 'retD_close_timeout'
        else:
            self.reader.join(CLOSE_SEC)
            if self.reader.is_alive():
                self.error = 'retD_reader_close_timeout'
            else:
                self.inputs.close()
                self.outputs.close()

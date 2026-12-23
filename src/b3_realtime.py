"""学習行と同じ状態・更新契機・特徴を使う、未来を持たないB3入力口。"""
from __future__ import annotations

from bisect import bisect_right, insort_right
from collections import deque
from dataclasses import dataclass, replace
from operator import attrgetter
from time import perf_counter
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from src import b3_rows
from src.b3_state import GameState, MATCH_TIME_EPS, SIDE_NAMES
from src.b3_timing import TimingTable
from src.b3_profile import profile, span
from src.production_config import prefire_layer_enabled

if TYPE_CHECKING:
    from src.prefire_hand import HandInput

MS = 1000.0
_QUEUE_TIME = attrgetter('t_sec')


@dataclass(frozen=True)
class QueueObservation:
    """収集器が採用した行だけを配送する。時刻はlean保存時と同じfloat32。"""
    index: int
    side: str
    frame: int
    t_sec: float
    queue: tuple[int, ...]
    game: int | None = None


class StreamingGameState(GameState):
    """NEXT行の全動画先読みを、当該フレームの入力と境界直前窓へ置換する。"""

    def __init__(self) -> None:
        super().__init__(SimpleNamespace(rows_of=lambda side: ()))
        self.recent: deque[QueueObservation] = deque()
        self.pending: tuple[QueueObservation, ...] = ()
        self.new_game = False
        self.start_key: tuple[int, int] | None = None
        self.start_t = float('inf')
        self.started = False
        self.prefire_next: list[tuple[int, ...]] | None = [(), ()] if prefire_layer_enabled() else None
        self.prefire_next_game: int | None = None
        self.prefire_queues: tuple[list[QueueObservation], ...] = ([], []) if self.prefire_next is not None else ()

    continuous_ledger = False
    _ledger_game: int | None = None

    def inherit_ledger(self, previous: StreamingGameState) -> None:
        self.sl = previous.sl
        self._ledger_game = previous.game_idx

    def reset_game(self, game_idx: int) -> None:
        saved = self.sl if self.continuous_ledger and self._ledger_game == game_idx else None
        super().reset_game(game_idx)
        if saved is not None:
            self.sl = saved
        self._ledger_game = game_idx
        if self.prefire_next is not None:
            self.prefire_next[:] = [(), ()]
            self.prefire_next_game = None
            for history in self.prefire_queues:
                history.clear()

    def accept(self, frame: dict, queues: tuple[QueueObservation, ...]) -> None:
        for q in queues:
            if q.frame > frame['frame'] or q.side not in SIDE_NAMES:
                raise ValueError('未来または不正なNEXT行')
        self.started = False
        self.new_game = frame['game_idx'] != self.game_idx
        if self.new_game:
            self.start_key = None
            self.recent.clear()
        for q in queues:
            key = (int(frame['game_idx']), q.game if q.game is not None else int(frame['game_idx']))
            if key != self.start_key:
                self.start_key = key
                self.start_t = q.t_sec
                self.recent.clear()
        self.pending = queues
        self.recent.extend(queues)
        cutoff = float(frame['t_sec']) - MATCH_TIME_EPS
        while self.recent and self.recent[0].t_sec < cutoff:
            self.recent.popleft()

    def _match_boundary(self, active: bool) -> tuple[bool, bool]:
        """採用行の試合開始通知と有効フレームが揃った時だけ初期化する。"""
        if self.start_key is None or self.t < self.start_t - MATCH_TIME_EPS:
            return False, False
        if self.start_key == self._match_key:
            return True, False
        if not active:
            return False, False
        self.reset_game(self.game_idx)
        self._match_key = self.start_key
        self.started = True
        self.new_game = True
        return True, True

    def apply_event(self, e: dict) -> int:
        """開始前に観測した遅延イベントも遮断する。"""
        if (not self._accept_match_observations or
                float(e['observed_at_sec']) < self.game_start_t - MATCH_TIME_EPS):
            return 0
        return super().apply_event(e)

    def _advance_lean(self) -> None:
        rows = self.recent if self.new_game else self.pending
        for side, st in zip(SIDE_NAMES, self.sides):
            for r in rows:
                if r.side != side or r.t_sec < self.game_start_t - MATCH_TIME_EPS:
                    continue
                q = tuple(int(v) if 1 <= int(v) <= 5 else 0 for v in r.queue)
                st.lean_row, st.queue, st.queue_t = r.index, q, min(r.t_sec, self.t)
                self.colors.add_queue(q)

    def observe_prefire_lean(self) -> None:
        from src.prefire_hand import LEAN_TOL
        for r in self.pending:
            # lean と観測の番号体系は start_key で対応付ける。
            raw_game = self.game_idx if r.game is None else r.game
            game = self.game_idx if self.start_key == (self.game_idx, raw_game) else None
            history = self.prefire_queues[SIDE_NAMES.index(r.side)]
            insort_right(history, replace(r, game=game), key=_QUEUE_TIME)
        for history in self.prefire_queues:
            # 採用できる最新の一件と、それより後の行だけを次のコマに持ち越す。
            eligible = bisect_right(history, self.t + LEAN_TOL, key=_QUEUE_TIME)
            del history[:max(0, eligible - 1)]

    def observe_prefire_next(self, frame: dict) -> None:
        if self.prefire_next is None:
            return
        from src.prefire_hand import screen_pairs
        reads = frame.get('_prefire_next')
        if reads is None:
            reads = tuple((s.get('next_pair'), s.get('dnext_pair')) for s in frame['sides'])
        self.prefire_next[:] = [screen_pairs(next_pair, dnext_pair) for next_pair, dnext_pair in reads]
        self.prefire_next_game = frame['game_idx']

    def prefire_inputs(self) -> tuple[HandInput, ...]:
        from src.prefire_hand import HandInput, LEAN_TOL
        assert self.prefire_next is not None
        observations = []
        for side, history, screen in zip(self.sides, self.prefire_queues, self.prefire_next):
            lean = history[0] if history and history[0].t_sec <= self.t + LEAN_TOL else None
            observations.append(HandInput(
                side.board, self.game_idx,
                () if lean is None else lean.queue,
                None if lean is None else lean.game,
                float('nan') if lean is None else lean.t_sec,
                screen if self.prefire_next_game == self.game_idx else (),
            ))
        return tuple(observations)


class RealtimeRows:
    """探索・特徴の差替え口はrow_builder一つ。既定は学習生成器そのもの。"""

    def __init__(self, table: TimingTable, video_id: str = 'live',
                 row_builder: Callable | None = None, measure_timing: bool = True,
                 refresh_sec: float | None = None) -> None:
        self.state = StreamingGameState()
        self.table, self.video_id = table, video_id
        self.row_builder = row_builder or b3_rows._make_row
        self.boundary = False
        self.last_t = -float('inf')
        self.refresh_sec = b3_rows.HEARTBEAT_SEC if refresh_sec is None else refresh_sec
        self.prev_icon: list = [None, None]
        self.prev_land = [0, 0]
        self.feature_ms = 0.0
        self.trigger = 0
        self.measure_timing = measure_timing
        self.timings: dict[str, float] = {}
        self.state_timings: dict[str, float] = {}

    def update(self, frame: dict, events: tuple[dict, ...] = (),
               queues: tuple[QueueObservation, ...] = (),
               emit: bool = True) -> dict | None:
        """全通知を処理する。emit=Falseは事後の試合選択のみで、状態は進める。"""
        started = perf_counter() if self.measure_timing else 0.0
        with profile(self.measure_timing) as self.timings:
            with span('state'):
                ready = self.advance(frame, events, queues, emit)
            self.state_timings = dict(self.timings)
            with span('feature_only'):
                row = self.build() if ready else None
        self.feature_ms = (perf_counter() - started) * MS if self.measure_timing else 0.0
        return row

    def advance(self, frame: dict, events: tuple[dict, ...] = (),
                queues: tuple[QueueObservation, ...] = (), emit: bool = True) -> bool:
        """計算の有無によらず、全観測と更新契機の時間軸を進める。"""
        gs = self.state
        if frame['frame'] <= gs.frame or frame['t_sec'] <= gs.t:
            raise ValueError('B3入力は厳密なフレーム・時刻順が必要')
        if frame['available_at_sec'] > frame['t_sec'] + b3_rows.AV_EPS:
            raise b3_rows.LeakError('未来の観測')
        if any(e['frame'] > frame['frame'] or e['observed_at_sec'] > frame['t_sec'] for e in events):
            raise b3_rows.LeakError('未来のイベント')
        gs.accept(frame, queues)
        placed = tuple(e['side'] for e in events if e['kind'] == 'placement_signal'
                       and e['frame'] == frame['frame'])
        self.boundary |= gs.update_frame(frame, placed)
        if gs.prefire_next is not None:
            gs.observe_prefire_lean()
            gs.observe_prefire_next(frame)
        if gs.started:
            self.last_t = -float('inf')
            self.prev_icon, self.prev_land = [None, None], [0, 0]
        self.trigger = 0
        for event in events:
            self.trigger |= gs.apply_event(event)
        return self._ready(emit) if gs.in_match else False

    def _ready(self, emit: bool) -> bool:
        gs = self.state
        self.trigger |= b3_rows._frame_triggers(gs, self.boundary, self.last_t,
            self.refresh_sec, self.prev_icon, self.prev_land)
        self.boundary = False
        if not self.trigger or all(s.board is None for s in gs.sides):
            return False
        self.last_t = gs.t
        return emit

    def build(self) -> dict:
        """advance済みの状態から同期・非同期で同じ行を組み立てる。"""
        gs = self.state
        row = self.row_builder(gs, self.table, self.video_id, self.trigger, None)
        if row['av_max'] > gs.t + b3_rows.AV_EPS:
            raise b3_rows.LeakError('特徴に未来の情報が混入')
        from src.phase_j.live_light_probability import attach_context
        attach_context(self, row)
        if gs.prefire_next is not None:
            from src.prefire_layer import HAND_INPUT
            row[HAND_INPUT] = gs.prefire_inputs()
        return row

    def _row(self, emit: bool) -> dict | None:
        """従来の内部呼出し口も維持する。"""
        return self.build() if self._ready(emit) else None

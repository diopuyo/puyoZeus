"""試合開始と安定した両予告から、置き終えた組の絶対数を読む。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from math import floor
from typing import TYPE_CHECKING

from src.board_state_machine import BoardState
from src import tsumo_seed_position
from src.tsumo_seed_position import ABS_BASE, FIRST_NEXT_INDEX, SeedPositions
from src.exchange_tsumo_tape import NEXT_CONFIRM_SEC, NEXT_RESYNC_SEC, TsumoTape, valid_pair

if TYPE_CHECKING:
    from src.recognition_pipeline import PipelineResult, SideResult


# 26区間の棋譜で隣り合う連続手3,093区間の最短（秒）。
MIN_PLACEMENT_SEC = 0.13
# 1窓の持続では停止した途中像を区別できない。次の置きに連動する2窓を要求する。
RESYNC_WINDOWS = 2
TIME_EPSILON = 1e-9
SEED_CONFIRM_SEC = 1 / 30 - TIME_EPSILON  # 独立の次位置と合う場合も2観測を要求する。
OPENING_RESET_SEC = 1.0  # 最初の予告の繰り上がり中に重なった得点リセットを区別する。
ENV_SEED_CHAIN_ADVANCE = 'PUYO_TSUMO_SEED_CHAIN_ADVANCE'
ENV_SEED_READ_GAP = 'PUYO_TSUMO_SEED_READ_GAP'
CHAIN_EXIT_STATES = (BoardState.GRAVITY_SETTLE, BoardState.STABLE, BoardState.TSUMO_FALL, BoardState.OJAMA_FALL)


@dataclass
class PreviewSide:
    value: int | None = None
    reason: str = "mid_match"
    slide: bool = False
    landing: bool = False
    previous_state: BoardState | None = None
    last_read: float | None = None
    evidence: str = ""
    placements: int = 0
    advanced: bool = False
    fresh: bool = False
    unknown_frames: int = 0
    recovered_after: int = 0
    floor: int = 0
    floor_time: float | None = None
    suspect_position: int | None = None
    suspect_total: int = 0
    suspect_windows: int = 0
    chain_roll: bool = False
    candidate_position: int | None = None
    candidate_time: float = 0.
    verified_read: float | None = None
    chain_position: int | None = None

    def remember(self, stamp: float) -> None:
        """確定値が変わった時刻を残し、同じ値を表示したコマごとに時計を戻さない。"""
        if self.value is not None and (self.floor_time is None or self.value > self.floor):
            self.floor, self.floor_time = self.value, stamp
            self.verified_read = None

    def reachable(self, value: int, stamp: float) -> bool:
        if self.floor_time is None:
            return True
        steps = floor((stamp - self.floor_time + TIME_EPSILON) / MIN_PLACEMENT_SEC)
        return self.floor <= value <= self.floor + steps

    def contradicts(self, position: int) -> bool:
        """食い違う位置が、実際の置きとともに次の窓に進んだか。"""
        if self.suspect_position != position or self.suspect_total != self.placements:
            linked = (self.suspect_position is not None
                      and self.placements == self.suspect_total + 1
                      and position == self.suspect_position + 1)
            self.suspect_windows = self.suspect_windows + 1 if linked else 1
            self.suspect_position, self.suspect_total = position, self.placements
        return self.suspect_windows >= RESYNC_WINDOWS

    def lose(self, reason: str) -> None:
        if self.value is not None:
            self.value, self.reason = None, reason


class PreviewTape(TsumoTape):
    def observe_preview(self, index: int, stamp: float, player: SideResult, motion: bool,
                        confirm_sec: float) -> bool:
        advanced = self.observe(index, stamp, player.next_pair, player.dnext_pair, motion)
        state = self.sides[index]
        if (not advanced and confirm_sec < NEXT_CONFIRM_SEC and state.candidate is not None
                and state.queue is not None and state.candidate != state.queue
                and state.candidate[0] == state.queue[1] and stamp - state.since >= confirm_sec):
            return self._confirm(index, stamp, state.candidate, stamp - state.since)
        return advanced


class PreviewCount:
    def __init__(self, started: bool = False) -> None:
        self.tape = PreviewTape()
        self.sides = [PreviewSide(), PreviewSide()]
        self.positions = [SeedPositions(), SeedPositions()]
        self.seed: int | None = None
        self.changed = False
        self.active = False
        self.after_menu = False
        self.empty_since: float | None = None
        self.first_active: float | None = None
        if started:
            self.anchor()

    def anchor(self) -> None:
        for side in self.sides:
            side.value, side.reason = 0, "match_start"

    def resume_seed(self, seed: int, floors: tuple[tuple[int, float | None], ...]) -> None:
        """復帰後の安定した予告と照合するため、種と検算に使う下限だけ受け取る。"""
        self.seed = seed
        for side, (value, stamp) in zip(self.sides, floors, strict=True):
            side.floor, side.floor_time = value, stamp
            side.fresh = True

    def same_opening(self, stamp: float) -> bool:
        """両側とも開幕の0手で、最初の繰り上がりを既に観測したか。"""
        if (not self.active or self.first_active is None
                or not 0 < stamp - self.first_active <= OPENING_RESET_SEC):
            return False
        return all(side.value == 0 and side.reason == 'match_start'
                   and tape.queue is not None and tape.candidate is not None
                   and tape.queue != tape.candidate and tape.queue[1] == tape.candidate[0]
                   for side, tape in zip(self.sides, self.tape.sides, strict=True))

    def update(self, result: PipelineResult) -> None:
        if not result.is_match_active:
            if self.active:
                self.__init__()
            self.after_menu = True
            return
        if self.first_active is None:
            self.first_active = result.time_sec
        self.active = True
        players = (result.p1, result.p2)
        if self.after_menu:
            empty = all(p.raw_cnn_board is not None and not p.raw_cnn_board._grid.any()
                        and p.score in (None, 0) for p in players)
            if empty:
                if self.empty_since is None:
                    self.empty_since = result.time_sec
                if result.time_sec - self.empty_since >= NEXT_CONFIRM_SEC:
                    self.anchor()
                    self.after_menu = False
            else:
                self.empty_since = None
        self.changed = False
        for index, player in enumerate(players):
            self.observe(index, player, result.time_sec)
        self.recover(result.time_sec)
        if any(s.queue is not None for s in self.tape.sides):
            self.after_menu = False

    def observe(self, index: int, player: SideResult, stamp: float) -> None:
        side, tape = self.sides[index], self.tape.sides[index]
        side.evidence = ""
        side.advanced = False
        side.recovered_after = 0
        side.remember(stamp)
        before, restarts = tape.queue, tape.restarts
        readable = valid_pair(player.next_pair) and valid_pair(player.dnext_pair)
        if side.last_read is not None and stamp - side.last_read >= NEXT_RESYNC_SEC:
            side.lose("read_gap")
            side.chain_position = None
            if not side.fresh:
                self.positions[index] = SeedPositions()
                tape.candidate = None
            side.fresh = True
        if readable and not player.next_slide_motion:
            side.last_read = stamp
        if before is not None and before[0] == before[1]:
            side.slide |= bool(player.next_slide_motion)
            side.landing |= (side.previous_state == BoardState.TSUMO_FALL
                             and player.state == BoardState.STABLE)
        side.previous_state = player.state
        intermediate = self.intermediate(before, player)
        confirm_sec = self.confirmation(side, player, before)
        advanced = self.tape.observe_preview(index, stamp, player,
                                             bool(player.next_slide_motion or intermediate), confirm_sec)
        side.advanced = advanced
        if side.advanced:
            side.placements += 1
            if side.value is not None:
                side.value += 1
        self.after_observe(index, player, stamp, before, restarts, confirm_sec)

    def after_observe(self, index: int, player: SideResult, stamp: float,
                      before: tuple | None, restarts: int, confirm_sec: float) -> None:
        side, tape = self.sides[index], self.tape.sides[index]
        self._chain_progress(side, player.state, before == tape.queue, confirm_sec)
        if before != tape.queue:
            side.slide = side.landing = False
        elif before is not None and before == tape.candidate and before[0] == before[1]:
            if stamp - tape.since >= NEXT_CONFIRM_SEC and (side.slide or side.landing):
                side.evidence = "+".join(k for k in ("slide", "landing") if getattr(side, k))
                side.lose("identical_preview")
                side.slide = side.landing = False
        cursor = self.positions[index]
        if (tape.queue is not None and tape.queue == tape.candidate
                and stamp - tape.since >= confirm_sec and (cursor.queue != tape.queue or side.fresh)):
            self.changed = True
            cursor.observe(tape.queue, side.fresh or tape.restarts != restarts, self.seed)
            side.fresh = False
        if tape.restarts != restarts and self.seed is None and cursor.value(None) is None:
            side.lose("discontinuous_queue")

    @staticmethod
    def _chain_progress(side: PreviewSide, state: BoardState, same_queue: bool, confirm_sec: float) -> None:
        if state == BoardState.CHAIN:
            if side.advanced:
                side.chain_roll = True
                seed_agrees = (os.environ.get(ENV_SEED_CHAIN_ADVANCE) == '1' and confirm_sec == SEED_CONFIRM_SEC)
                # 連鎖中に先に動いた予告は、確かでも連鎖が終わるまで手数に出さない。
                side.chain_position = side.value if seed_agrees else None
            elif not same_queue:
                side.chain_position = None
            return
        if state in CHAIN_EXIT_STATES and same_queue and side.value is None and side.chain_position is not None:
            side.value, side.reason = side.chain_position, 'seed_after_chain'
        side.chain_position = None
        side.chain_roll = False

    def recover(self, stamp: float) -> None:
        if self.changed and self.seed is None:
            import numpy as np
            pools = [cursor.candidates for cursor in self.positions if cursor.candidates.size]
            if pools:
                shared = pools[0] if len(pools) == 1 else np.intersect1d(*pools, assume_unique=True)
                if shared.size == 1:
                    self.seed = int(shared[0])
        use_read_gap_bound = os.environ.get(ENV_SEED_READ_GAP) == '1'
        for side, cursor, tape in zip(self.sides, self.positions, self.tape.sides):
            stable = (tape.queue is not None and tape.candidate == tape.queue == cursor.queue
                      and stamp - tape.since >= NEXT_CONFIRM_SEC and not side.fresh)
            position = None
            if side.chain_roll:
                side.lose("chain_roll")
            elif stable:
                position = cursor.value(self.seed)
                if use_read_gap_bound:
                    position = self._bounded_read_gap(side, cursor, position, tape.since)
                self.reconcile(side, position, stamp)
            else:
                side.candidate_position = None
            side.remember(stamp)
            if (use_read_gap_bound and self.seed is not None and position is not None
                    and side.floor == side.value == position and side.last_read == stamp):
                side.verified_read = stamp
            side.unknown_frames = side.unknown_frames + 1 if side.value is None else 0

    def _bounded_read_gap(self, side: PreviewSide, cursor: SeedPositions, position: int | None,
                          first_read: float) -> int | None:
        """予告欠測の前後で読めた時刻を使い、種の中の同じ並びを絞る。"""
        if (position is not None or self.seed is None or side.value is not None
                or side.reason != 'read_gap' or side.verified_read is None or first_read <= side.verified_read):
            return position
        # 前の予告が最後に見えた時点で、次の組を既に操作していた余地を残す。
        steps = 1 + floor((first_read - side.verified_read + TIME_EPSILON) / MIN_PLACEMENT_SEC)
        return cursor.value(self.seed, minimum=side.floor, maximum=side.floor + steps)

    def confirmation(self, side: PreviewSide, player: SideResult, before: tuple | None) -> float:
        if self.seed is None or side.value is None or before is None or not valid_pair(player.dnext_pair):
            return NEXT_CONFIRM_SEC
        if not valid_pair(player.next_pair) or tuple(player.next_pair) != before[1]:
            return NEXT_CONFIRM_SEC
        start = side.value + FIRST_NEXT_INDEX + 1
        sequence = tsumo_seed_position.seed_rows()[self.seed, start:start + 2]
        expected = tuple(a * ABS_BASE + b for a, b in (player.next_pair, player.dnext_pair))
        if len(sequence) == 2 and tuple(sequence) == expected:
            return SEED_CONFIRM_SEC
        return NEXT_CONFIRM_SEC

    @staticmethod
    def intermediate(before: tuple | None, player: SideResult) -> bool:
        """真の1組移動とは違い、色が1個だけ繰り上がった途中像を除く。"""
        if before is None or not valid_pair(player.next_pair) or not valid_pair(player.dnext_pair):
            return False
        a, b = before
        c, d = tuple(player.next_pair), tuple(player.dnext_pair)
        return c != b and c == (a[1], b[0]) and d[0] == b[1] and (c, d) != before

    @staticmethod
    def reconcile(side: PreviewSide, position: int | None, stamp: float) -> None:
        """確定中の位置検算と、欠測の後の時間制限つき再取得。"""
        if position != side.candidate_position:
            side.candidate_position, side.candidate_time = position, stamp
        if position is None:
            side.suspect_position, side.suspect_windows = None, 0
            return
        if side.value is not None:
            if position == side.value:
                side.suspect_position, side.suspect_windows = None, 0
            elif side.contradicts(position):
                side.lose("position_conflict")
            return
        expected = side.floor + int(side.advanced)
        if side.unknown_frames == 0 and side.floor_time is not None and position != expected:
            if side.reason in ("identical_preview", "discontinuous_queue") and not side.contradicts(position):
                side.value, side.reason = expected, "position_suspect"
            return
        if not side.reachable(position, side.candidate_time):
            side.reason = "position_time_bound"
            return
        side.value, side.reason = position, "seed"
        side.recovered_after = side.unknown_frames
        side.suspect_position, side.suspect_windows = None, 0


def placement(pipe: object, side: str) -> tuple[int, bool] | None:
    getter = getattr(type(pipe), "tsumo_placements", None)
    return None if getter is None else getter(pipe, side)

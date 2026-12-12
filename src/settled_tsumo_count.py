"""配信用の手数を、左右それぞれの確定した置きで進める。"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

from src.board import COLOR_OJAMA, COLOR_PURPLE, COLOR_RED, COLOR_UNKNOWN, DEATH_COL, HIDDEN_ROWS
from src.board_persist_turn import airborne_pairs
from src.board_state_machine import BoardState
from src.chain_continuity import MIN_CHAIN_SCORE
from src.exchange_tsumo_tape import valid_pair
from src.tsumo_count_next import MIN_PLACEMENT_SEC, PreviewCount
from src.tsumo_seed_position import ABS_BASE, FIRST_NEXT_INDEX, seed_rows

if TYPE_CHECKING:
    from src.recognition_pipeline import PipelineResult, SideResult

ENV = 'PUYO_LIVE_SETTLED_TSUMO_COUNT'
Counts = tuple[int | None, int | None]
Pair = tuple[int, int]
Cell = tuple[int, int, int]
Placement = tuple[Cell, Cell]
CONTACT_CONFIRM_SEC = 1 / 30
MOVING_CONTACT_CONFIRM_SEC = 2 * CONTACT_CONFIRM_SEC
OPENING_FLOOR_CONFIRM_SEC = 5 * CONTACT_CONFIRM_SEC
OCCLUDED_DROP_SETTLE_SEC = 3 * CONTACT_CONFIRM_SEC
TIME_EPSILON = 1e-8
OBSERVATION_GAP_SEC = 0.14
RECENT_FALL_SEC = 0.30
UNANCHORED_CONTACT_SEC = 1.0
MAX_CHANGED_CELLS = 2


def _ground(grid: np.ndarray) -> np.ndarray:
    supported = np.logical_and.accumulate(((grid > 0) & (grid <= COLOR_OJAMA))[::-1], axis=0)[::-1]
    return np.where(supported, grid, 0)


def _colors(a: np.ndarray) -> np.ndarray:
    return (COLOR_RED<=a) & (a<=COLOR_PURPLE)


def _grounded_observations(player: SideResult) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    raw = player.raw_cnn_board._grid.copy()
    raw[:HIDDEN_ROWS] = 0
    confirmed = _ground(player.confirmed_board._grid) if player.confirmed_board is not None else None
    if confirmed is not None:
        supported = _colors(confirmed[HIDDEN_ROWS]) & (raw[HIDDEN_ROWS]==confirmed[HIDDEN_ROWS])
        raw[:HIDDEN_ROWS] = np.where(supported, confirmed[:HIDDEN_ROWS], 0)
    return raw, _ground(raw), confirmed


def _key(side: SideResult) -> Pair | None:
    a,b = side.next_pair,side.dnext_pair
    if side.next_slide_motion or not valid_pair(a) or not valid_pair(b):
        return None
    return a[0]*ABS_BASE+a[1],b[0]*ABS_BASE+b[1]


def _additions(before: np.ndarray, after: np.ndarray, pair: Pair | None) -> Placement | None:
    if np.count_nonzero(_colors(before) & (before!=after))>MAX_CHANGED_CELLS:
        return None
    rows,cols=np.where((before==0) & _colors(after))
    if len(rows)!=2:
        return None
    r,s = map(int,rows)
    x,y = map(int,cols)
    if abs(x-y)!=1 and (x!=y or abs(r-s)!=1):
        return None
    a,b = int(after[r,x]),int(after[s,y])
    if pair is not None and (min(a,b),max(a,b))!=pair:
        return None
    return (r,x,a),(s,y,b)


def _project(board: np.ndarray, colors: Pair, air: tuple[int,int,int,int]) -> Placement | None:
    _,x,dr,dc=air
    y=x+dc
    top=board.shape[0]-1
    free_x=top-int(np.count_nonzero(board[:,x]))
    free_y=top-int(np.count_nonzero(board[:,y]))
    if dc==0:
        if dr<0:
            free_y-=1
        else:
            free_x-=1
    if min(free_x,free_y)<0:
        return None
    first, second = (free_x, x, colors[0]), (free_y, y, colors[1])
    return (first, second) if first < second else (second, first)


def _unchanged_columns(before: np.ndarray, after: np.ndarray, pair: Pair) -> Placement | None:
    additions = (before==0) & _colors(after)
    unchanged = np.all((before==0) | (before==after), axis=0)
    candidates = [(int(y),int(x),int(after[y,x])) for y,x in np.argwhere(additions & unchanged)]
    possible = []
    for a,b in combinations(candidates, 2):
        r,x,c = a
        s,y,d = b
        if tuple(sorted((c,d)))!=pair:
            continue
        if x==y and s-r==1 and additions[:,x].sum()==2:
            possible.append((a,b))
        elif abs(x-y)==1 and additions[:,(x,y)].sum()==2:
            possible.append((a,b))
    return possible[0] if len(possible)==1 else None


def _lowest_adjacent_additions(before: np.ndarray, after: np.ndarray, pair: Pair) -> Placement | None:
    """演出が升の上に重なっても、各列で元の盤に接する増分を調べる。"""
    unchanged = np.all((before == 0) | (before == after), axis=0)
    columns: dict[int, Cell] = {}
    for x in np.flatnonzero(unchanged):
        occupied = np.flatnonzero((before[:, x] == 0) & _colors(after[:, x]))
        if occupied.size:
            y = int(occupied[-1])
            columns[int(x)] = (y, int(x), int(after[y, x]))
    matches = [
        (left, right) if left < right else (right, left)
        for x, left in columns.items()
        if (right := columns.get(x + 1)) is not None
        and tuple(sorted((left[2], right[2]))) == pair
    ]
    return matches[0] if len(matches) == 1 else None


def _covered_vertical_contact(before: np.ndarray, after: np.ndarray,
                              confirmed: np.ndarray, pair: Pair) -> bool:
    if pair[0] == pair[1]:
        return False
    unchanged = np.all((before == 0) | (before == after), axis=0)
    for x in np.flatnonzero(unchanged):
        occupied = np.flatnonzero(before[:, x])
        bottom = int(occupied[0]) if occupied.size else before.shape[0]
        upper = bottom - 2
        if upper <= HIDDEN_ROWS or np.any(confirmed[upper:bottom, x]):
            continue
        colors = tuple(sorted(after[upper:bottom, x].tolist()))
        if colors == pair and after[upper - 1, x] in pair:
            return True
    return False


def _vertical_below_hidden(before: np.ndarray, after: np.ndarray, pair: Pair) -> Placement | None:
    """隠し段の推定値を除き、確定していた列の上に増えた縦組を探す。"""
    top = HIDDEN_ROWS
    bottom = top + 2
    unchanged = np.all(before[bottom:] == after[bottom:], axis=0)
    empty = ~before[:bottom].any(axis=0)
    supported = (before[bottom] > 0) & (before[bottom] <= COLOR_OJAMA)
    columns = np.flatnonzero(unchanged & empty & supported & (after[top - 1] != 0))
    hits = []
    for column in columns:
        x = int(column)
        upper, lower = map(int, after[top:bottom, x])
        if x != DEATH_COL and tuple(sorted((upper, lower))) == pair:
            hits.append(((top, x, upper), (top + 1, x, lower)))
    return hits[0] if len(hits) == 1 else None


@dataclass
class _Side:
    phase: int | None = None
    phase_since: float = 0.
    phase_started_on_stable_board: bool = False
    count: int | None = None
    queue: Pair | None = None
    next_queue: tuple[Pair, float] | None = None
    landed_at: float | None = None
    landed_floor: np.ndarray | None = None
    pair: Pair | None = None
    base: np.ndarray | None = None
    confirmed_base: np.ndarray | None = None
    recovery_confirmed_base: np.ndarray | None = None
    flight: np.ndarray | None = None
    flying_at: float | None = None
    falling_at: float | None = None
    projected: set[Placement] = field(default_factory=set)
    receipt: tuple[float, Pair] | None = None
    pending: tuple[Placement, float] | None = None
    last_contact_read: tuple[Placement, float] | None = None
    pending_score: int | None = None
    cue_at: float | None = None
    cue_value: int | None = None
    waiting_base: tuple[Pair, np.ndarray, float] | None = None
    waiting_contact: tuple[Placement, float] | None = None
    waiting_landing: tuple[Pair, Placement, float] | None = None
    was_chain: bool = False
    chain_score: int | None = None
    late_opening_base: np.ndarray | None = None
    last_contact: Placement | None = None
    contact_empty_since: float | None = None
    empty_read: tuple[np.ndarray, float] | None = None
    vacated: np.ndarray | None = None
    airborne_contact: Placement | None = None
    projected_contact: tuple[Placement, int | None] | None = None
    split_pivot: tuple[Cell, float] | None = None
    hidden_candidate: tuple[Cell, float] | None = None
    contact_uncertain: bool = False
    top_contact_score: int | None = None
    disputed_top: tuple[Placement, int] | None = None
    disputed_top_changed: bool = False
    disputed_top_seen_at: float | None = None
    covered_score: tuple[int, float] | None = None
    covered_contact: tuple[Placement, float] | None = None
    paused: bool = False
    resumed: tuple[float, int] | None = None

    def reanchor(self, value: int, key: Pair | None, seed: int | None, floor: np.ndarray,
                 confirmed: np.ndarray | None, stamp: float, player: SideResult | None = None) -> None:
        if seed is not None and value<len(seed_rows()[seed]):
            a,b=divmod(int(seed_rows()[seed,value]),ABS_BASE)
            self.pair=min(a,b),max(a,b)
        else:
            self.pair=None
        opening = self.phase is None and self.count==value==0
        self.base = np.zeros_like(floor) if opening else floor
        self.confirmed_base = (confirmed if not opening and confirmed is not None
                               and not np.any(_colors(floor) & (floor!=confirmed)) else None)
        # 読みが食い違う時の確定盤は、後で両方の升が一致した時だけ使う。
        self.recovery_confirmed_base = confirmed if not opening and self.confirmed_base is None else None
        self.count = max(value, self.count) if self.count is not None else value
        self.phase,self.phase_since=value,stamp
        self.phase_started_on_stable_board = player is not None and player.state == BoardState.STABLE
        self.queue=key
        self.next_queue=None
        self.flight=None
        self.flying_at=self.falling_at=self.cue_at=None
        self.cue_value=None
        self.pending,self.receipt=None,None
        self.last_contact_read=None
        self.pending_score=None
        self.projected.clear()
        self.paused=False
        self.waiting_base=self.waiting_contact=None
        self.waiting_landing=None
        self.chain_score=None
        self.late_opening_base=None
        self.empty_read=self.vacated=None
        self.airborne_contact=None
        self.projected_contact=None
        self.split_pivot=None
        self.hidden_candidate=None
        self.contact_uncertain=False
        self.reset_disputed_top()
        self.covered_score = self.covered_contact = None

    def recover(self, hint: int | None, candidate: int | None, seed: int | None,
                key: Pair | None, stamp: float) -> int | None:
        if seed is None and self.count is not None and hint is not None and hint>self.count and not self.paused:
            return None
        if key is None or seed is None:
            return hint
        row=seed_rows()[seed]
        if hint is not None:
            first=hint+FIRST_NEXT_INDEX
            if tuple(row[first:first+2])==key:
                return hint
        position=self._near_position(row,key,stamp,candidate)
        if position is None:
            self.cue_at=self.cue_value=None
        else:
            follows=(position==self.cue_value and self.cue_at is not None
                     and 0<stamp-self.cue_at<=OBSERVATION_GAP_SEC)
            if self.count==position or follows:
                return position
            self.cue_at,self.cue_value=stamp,position
        return hint

    def _near_position(self, row: np.ndarray, key: Pair, stamp: float, candidate: int | None) -> int | None:
        if self.phase is None or self.paused:
            if candidate is not None and (self.count is None or candidate>=self.count):
                i=candidate+FIRST_NEXT_INDEX
                return candidate if tuple(row[i:i+2])==key else None
            return None
        first=self.phase+FIRST_NEXT_INDEX
        reach=max(1,int((stamp-self.phase_since)/MIN_PLACEMENT_SEC)+1)
        last=min(len(row)-2,first+reach)
        hits=np.flatnonzero((row[first:last+1]==key[0]) & (row[first+1:last+2]==key[1]))
        if len(hits)==1 and hits[0]>0:
            return self.phase+int(hits[0])
        return None

    def remember_split_pivot(self, raw: np.ndarray, ground: np.ndarray, stamp: float) -> None:
        """片方が支えに着いた同色の組は、もう片方の移動が終わるまで追う。"""
        if self.base is None or self.pair is None or self.pair[0] != self.pair[1]:
            return
        color = self.pair[0]
        additions = (self.base == 0) & (raw == color)
        landed = np.argwhere(additions & (ground == color))
        loose = np.argwhere(additions & (ground == 0))
        if len(landed) != 1 or len(loose) != 1:
            return
        y,x = map(int, landed[0])
        r,c = map(int, loose[0])
        if abs(x - c) == 1 and abs(y - r) <= 1:
            self.split_pivot = (y, x, color), stamp

    def remember_fall(self, raw: np.ndarray, ground: np.ndarray, stamp: float) -> bool:
        if self.pair is None:
            return False
        self.remember_split_pivot(raw, ground, stamp)
        loose = raw[(ground==0) & _colors(raw)]
        if len(loose)>4:
            return False
        shapes=airborne_pairs(raw,self.pair)
        if not shapes and tuple(sorted(loose.tolist()))!=self.pair:
            return False
        self.flight,self.flying_at=ground,stamp
        self.projected={cells for a in shapes if (cells:=_project(ground,self.pair,a)) is not None}
        return True

    def geometry(self, floor: np.ndarray, stamp: float) -> Placement | None:
        for old in (self.flight,self.base,self.confirmed_base):
            if old is not None and (result:=_additions(old,floor,self.pair)) is not None:
                return result
        if self.flying_at is None or stamp-self.flying_at>RECENT_FALL_SEC:
            return None
        hits = {p for p in self.projected if all(floor[y,x]==c for y,x,c in p)}
        return hits.pop() if len(hits)==1 else None

    def remember_empty(self, raw: np.ndarray, confirmed: np.ndarray | None, stamp: float) -> None:
        """一度の読み落としで手番開始時の升を空きにしない。"""
        if self.pair is None:
            return
        previous = self.empty_read
        empty = raw == 0
        if confirmed is not None:
            empty &= confirmed == 0
        if previous is not None and 0 < stamp - previous[1] <= OBSERVATION_GAP_SEC:
            repeated = empty & previous[0]
            self.vacated = repeated if self.vacated is None else self.vacated | repeated
        self.empty_read = empty, stamp

    def contact_after_board_change(self, state: BoardState, floor: np.ndarray,
                                   confirmed: np.ndarray | None) -> Placement | None:
        if self.base is None or self.pair is None:
            return None
        if state == BoardState.OJAMA_FALL:
            return _lowest_adjacent_additions(self.base, floor, self.pair)
        if state != BoardState.STABLE or confirmed is None:
            return None
        hits = set()
        for base in (self.base, self.recovery_confirmed_base):
            if base is None:
                continue
            before = np.where(self.vacated, 0, base) if self.vacated is not None else base
            cells = _additions(before, floor, self.pair) or _unchanged_columns(before, floor, self.pair)
            if cells is None:
                cells = _lowest_adjacent_additions(before, floor, self.pair)
            if cells is not None and all(confirmed[y, x] == c for y, x, c in cells):
                hits.add(cells)
        return hits.pop() if len(hits) == 1 else None

    def count_after_hold(self, was_paused: bool, previous_phase: int | None,
                         previous: int | None, current: int | None,
                         player: SideResult, stamp: float) -> int | None:
        obscured = player.score is None or (player.state == BoardState.OJAMA_FALL and previous_phase == previous)
        if was_paused and not self.paused and current is not None and current == previous and obscured:
            self.resumed = stamp, current
        if self.resumed is None or current is None:
            return current
        at, count = self.resumed
        if current != count or stamp - at > RECENT_FALL_SEC:
            self.resumed = None
        elif player.score is None or player.state == BoardState.OJAMA_FALL:
            return None
        return current

    def land(self, stamp: float, cells: Placement | None = None,
             floor: np.ndarray | None = None) -> int:
        assert self.phase is not None
        self.count=self.phase+1
        self.landed_at=stamp
        self.landed_floor=floor
        self.last_contact=cells
        self.reset_disputed_top()
        self.contact_empty_since=None
        self.pending=None
        self.last_contact_read=None
        self.projected_contact=None
        self.split_pivot=None
        return self.count

    def release_cleared_contact(self, state: BoardState, raw: np.ndarray, confirmed: np.ndarray | None,
                                stamp: float) -> None:
        if self.last_contact is None or self.paused:
            return
        chain = state in (BoardState.CHAIN, BoardState.GRAVITY_SETTLE)
        empty = all(raw[y, x] == 0 and (chain or (confirmed is not None and confirmed[y, x] == 0))
                    for y, x, _ in self.last_contact)
        first = self.contact_empty_since
        if not empty:
            self.contact_empty_since = None
        elif first is None or stamp - first > OBSERVATION_GAP_SEC:
            self.contact_empty_since = stamp
        elif stamp - first >= CONTACT_CONFIRM_SEC - TIME_EPSILON:
            self.last_contact = None
            self.contact_empty_since = None

    def next_turn(self, key: Pair | None, seed: int | None, stamp: float) -> bool:
        if key is None or self.count is None or self.landed_at is None:
            return False
        if seed is not None:
            row=seed_rows()[seed]
            p=self.count+FIRST_NEXT_INDEX
            shifted = key!=tuple(row[p-1:p+1]) and tuple(row[p:p+2])==key
        else:
            shifted = self.queue is not None and key!=self.queue and self.queue[1]==key[0]
        if not shifted:
            self.next_queue=None
            return False
        cue=self.next_queue
        if cue is not None and cue[0]==key and 0<stamp-cue[1]<=OBSERVATION_GAP_SEC:
            return True
        self.next_queue=key,stamp
        return False

    def repeated_next(self, seed: int | None) -> int | None:
        if seed is None:
            return self.queue[0] if self.queue is not None and self.queue[0] == self.queue[1] else None
        row = seed_rows()[seed]
        n = self.count
        return int(row[n]) if n is not None and n + 1 < len(row) and row[n] == row[n + 1] else None

    def next_fall(self, raw: np.ndarray, floor: np.ndarray, player: SideResult,
                  seed: int | None, stamp: float, repeated_next: int | None = None) -> Pair | None:
        if (self.count is None or self.landed_at is None or player.state!=BoardState.TSUMO_FALL
                or stamp-self.landed_at<MIN_PLACEMENT_SEC):
            return None
        if repeated_next is not None:
            a, b = divmod(repeated_next, ABS_BASE)
            return min(a, b), max(a, b)
        if seed is None:
            return None
        colors=tuple(sorted(raw[(floor==0) & _colors(raw)].tolist()))
        if len(colors)!=2 or not airborne_pairs(raw,colors):
            return None
        row = seed_rows()[seed]
        if self.count>=len(row):
            return None
        expected=tuple(sorted(divmod(int(row[self.count]),ABS_BASE)))
        return colors if colors==expected else None

    def confirm_relative_queue(self, key: Pair, stamp: float) -> None:
        if self.queue==key:
            self.next_queue=None
        elif self.next_queue is not None and self.next_queue[0]==key and 0<stamp-self.next_queue[1]<=OBSERVATION_GAP_SEC:
            self.queue=key
            self.next_queue=None
        else:
            self.next_queue=key,stamp

    def opening_queue_contact(self, player: SideResult, raw: np.ndarray, floor: np.ndarray,
                              key: Pair | None, stamp: float) -> Pair | None:
        """開幕の予告が据え置かれた間も、先頭の予告と揃う接地を拾う。"""
        prior = self.landed_floor
        if (self.phase != 0 or self.landed_at is None or key is None or key != self.queue
                or prior is None or np.count_nonzero(_colors(prior)) != 2
                or stamp - self.landed_at < MIN_PLACEMENT_SEC
                or player.state not in (BoardState.TSUMO_FALL, BoardState.STABLE)
                or player.score is None or not 0 < player.score < MIN_CHAIN_SCORE
                or not np.array_equal(raw, floor) or np.any((prior != 0) & (prior != floor))):
            return None
        a, b = divmod(key[0], ABS_BASE)
        pair = min(a, b), max(a, b)
        return pair if _additions(prior, floor, pair) is not None else None

    def rearm(self, player: SideResult, raw: np.ndarray, floor: np.ndarray, confirmed: np.ndarray | None,
              key: Pair | None, seed: int | None, stamp: float, *, recover_contacts: bool = False) -> bool:
        assert self.count is not None
        shifted=self.next_turn(key,seed,stamp)
        repeated_next = self.repeated_next(seed)
        airborne_pair=self.next_fall(raw,floor,player,seed,stamp,repeated_next) if not shifted else None
        prior=self.late_opening_base
        contact = (prior is not None and self.landed_at is not None and stamp-self.landed_at>=MIN_PLACEMENT_SEC
                   and _additions(prior,floor,None) is not None)
        opening_pair = (self.opening_queue_contact(player, raw, floor, key, stamp)
                        if recover_contacts and seed is None and not shifted and airborne_pair is None else None)
        if not shifted and airborne_pair is None and opening_pair is None and not contact:
            return False
        self.reanchor(self.count,key if airborne_pair is None else None,seed,floor,confirmed,stamp,player)
        if airborne_pair is not None:
            self.pair=airborne_pair
            if repeated_next is not None and self.landed_floor is not None:
                self.base=self.landed_floor
                self.confirmed_base=self.recovery_confirmed_base=None
        elif opening_pair is not None:
            self.pair=opening_pair
            self.base=self.landed_floor
            self.confirmed_base=self.recovery_confirmed_base=None
        elif contact:
            self.base=prior
            self.confirmed_base=None
            self.recovery_confirmed_base=None
        return True

    def settled_receipt(self, state: BoardState, floor: np.ndarray,
                        confirmed: np.ndarray | None, stamp: float) -> bool:
        if self.base is None or self.receipt is None or state!=BoardState.STABLE:
            return False
        at,_=self.receipt
        if (stamp-at < CONTACT_CONFIRM_SEC-TIME_EPSILON or stamp-at>RECENT_FALL_SEC
                or at-self.phase_since < MIN_PLACEMENT_SEC):
            return False
        if confirmed is None:
            return False
        baseline = self.flight if self.flight is not None else self.base
        cells = _additions(baseline,confirmed,self.pair)
        return cells is not None and all(floor[y,x]==c for y,x,c in cells)

    def observe_unanchored(self, key: Pair | None, floor: np.ndarray, confirmed: np.ndarray | None,
                           state: BoardState, stamp: float) -> Placement | None:
        saved = self.waiting_base
        if key is None or state in (BoardState.CHAIN, BoardState.GRAVITY_SETTLE, BoardState.OJAMA_FALL):
            self.waiting_base=self.waiting_contact=None
            return None
        if saved is None or saved[0]!=key or stamp-saved[2]>OBSERVATION_GAP_SEC:
            self.waiting_base=key,floor,stamp
            self.waiting_contact=None
            return None
        self.waiting_base=key,saved[1],stamp
        cells = _additions(saved[1],floor,None)
        if cells is None or confirmed is None or any(confirmed[y,x]!=c for y,x,c in cells):
            self.waiting_contact=None
            return None
        if self.waiting_contact is not None and self.waiting_contact[0]==cells:
            lapse = stamp-self.waiting_contact[1]
            if state==BoardState.STABLE and lapse>=CONTACT_CONFIRM_SEC-TIME_EPSILON:
                return cells
        else:
            self.waiting_contact=cells,stamp
        return None

    def remember_unanchored_landing(self, key: Pair | None, cells: Placement | None, stamp: float) -> None:
        if self.waiting_landing is not None:
            saved_key, _, at = self.waiting_landing
            if saved_key != key or stamp - at > UNANCHORED_CONTACT_SEC:
                self.waiting_landing = None
        if key is None or cells is None or self.receipt is None:
            return
        at, pair = self.receipt
        if 0 <= stamp - at <= OBSERVATION_GAP_SEC and pair == tuple(sorted(c for _, _, c in cells)):
            self.waiting_landing = key, cells, at

    def recover_unanchored_landing(self, key: Pair | None, value: int, seed: int | None,
                                   floor: np.ndarray, confirmed: np.ndarray | None) -> Placement | None:
        if (self.waiting_landing is None or key is None or key[0] == key[1] or value <= 0
                or seed is None or confirmed is None):
            return None
        saved_key, cells, _ = self.waiting_landing
        row = seed_rows()[seed]
        start = value + FIRST_NEXT_INDEX
        if saved_key != key or key != tuple(row[start:start + 2]) or value >= len(row):
            return None
        colors = tuple(sorted(c for _, _, c in cells))
        expected = tuple(sorted(divmod(int(row[value]), ABS_BASE)))
        prior = tuple(sorted(divmod(int(row[value - 1]), ABS_BASE)))
        if colors == expected != prior and all(floor[y, x] == confirmed[y, x] == c for y, x, c in cells):
            return cells
        return None

    def anchor(self, value: int, key: Pair | None, seed: int | None, floor: np.ndarray,
               confirmed: np.ndarray | None, stamp: float, player: SideResult,
               contact: Placement | None) -> int | None:
        if self.count is None and self.phase is None and contact is None:
            contact = self.recover_unanchored_landing(key, value, seed, floor, confirmed)
        self.reanchor(value, key, seed, floor, confirmed, stamp, player)
        if contact is not None and seed is not None and self.pair == tuple(sorted(c for _, _, c in contact)):
            start = value + FIRST_NEXT_INDEX
            if key == tuple(seed_rows()[seed, start:start + 2]):
                return self.land(stamp, contact, floor)
        return self.count

    def top_pair_on_uncertain_board(self, floor: np.ndarray, confirmed: np.ndarray | None) -> bool:
        """前の盤が確定していなければ、最上段の一部の読み直しとは区別できない。"""
        if self.base is None or self.confirmed_base is not None or confirmed is None or self.pair is None:
            return False
        y = HIDDEN_ROWS
        for x in range(floor.shape[1]):
            cells = floor[y:y + 2, x]
            if (tuple(sorted(cells.tolist())) == self.pair
                    and np.array_equal(cells, confirmed[y:y + 2, x])
                    and not np.array_equal(cells, self.base[y:y + 2, x])
                    and floor[y + 2, x] != 0
                    and np.array_equal(floor[y + 2:, x], self.base[y + 2:, x])):
                return True
        return False

    def reset_disputed_top(self) -> None:
        self.top_contact_score = None
        self.disputed_top = None
        self.disputed_top_changed = False
        self.disputed_top_seen_at = None

    def recovered_top_contact(self, player: SideResult, floor: np.ndarray, confirmed: np.ndarray | None,
                              stamp: float) -> Placement | None:
        """保留した組が動いてから、同じ位置に戻って支持されたことを確かめる。"""
        if self.top_contact_score is not None and player.score is not None and player.score > self.top_contact_score:
            self.top_contact_score = None
            self.contact_uncertain = False
        if self.disputed_top is None:
            return None
        cells, score = self.disputed_top
        visible = all(floor[y, x] == color for y, x, color in cells)
        if not visible and player.state in (BoardState.STABLE, BoardState.TSUMO_FALL):
            self.disputed_top_changed = True
        if (not visible or not self.disputed_top_changed or player.score is None or player.score <= score
                or confirmed is None or any(confirmed[y, x] != color for y, x, color in cells)):
            return None
        first = self.disputed_top_seen_at
        if first is not None and CONTACT_CONFIRM_SEC - TIME_EPSILON <= stamp - first <= OBSERVATION_GAP_SEC:
            return cells
        self.disputed_top_seen_at = stamp
        return None

    def contact_still_uncertain(self, player: SideResult, raw: np.ndarray, stamp: float) -> bool:
        garbage = player.state == BoardState.OJAMA_FALL
        if garbage and self.cue_at == stamp and self.cue_value is not None and self.count is not None:
            if self.cue_value > self.count:
                return True
        score_changed = (self.pending is not None and self.pending_score is not None and player.score is not None
                         and player.score > self.pending_score)
        if not garbage and (player.state != BoardState.STABLE or not score_changed):
            return False
        if self.last_contact_read is None:
            return False
        cells, first = self.last_contact_read
        if not 0 <= stamp - first <= OBSERVATION_GAP_SEC:
            return False
        readings = tuple(int(raw[y, x]) for y, x, _ in cells)
        colors = tuple(color for _, _, color in cells)
        masked = (COLOR_UNKNOWN, COLOR_OJAMA) if garbage else (0, COLOR_UNKNOWN, COLOR_OJAMA)
        return (any(value == color for value, color in zip(readings, colors, strict=True))
                and all(value == color or value in masked for value, color in zip(readings, colors, strict=True)))

    def pending_confirmed(self, player: SideResult, raw: np.ndarray, confirmed: np.ndarray | None,
                          stamp: float) -> Placement | None:
        if self.pending is None or confirmed is None or player.state != BoardState.STABLE:
            return None
        cells, at = self.pending
        if (CONTACT_CONFIRM_SEC - TIME_EPSILON <= stamp - at <= OBSERVATION_GAP_SEC
                and all(confirmed[y, x] == c and raw[y, x] in (c, COLOR_UNKNOWN) for y, x, c in cells)):
            return cells
        return None

    def confirmed_chain(self, player: SideResult, stamp: float) -> bool:
        event = player.chain_event
        if event is None or not self.phase_since+MIN_PLACEMENT_SEC<=event.trigger_sec<=stamp+TIME_EPSILON:
            return False
        if not event.score_estimated and event.chain_count>0 and event.total_erased>0:
            return True
        return (self.chain_score is not None and player.score is not None
                and player.score-self.chain_score>=MIN_CHAIN_SCORE)

    def conflicting_receipt(self, at: float, cells: Placement, player: SideResult,
                            floor: np.ndarray) -> bool:
        if (self.receipt is None or self.pair is None or self.falling_at is None
                or player.score is None
                or player.score != self.pending_score or player.state != BoardState.STABLE):
            return False
        (y, left, _), (other_y, right, _) = cells
        # 上部で同じ高さの支えに乗った横組は、落下を終える前にも一時的に見える。
        upper_limit = HIDDEN_ROWS + (floor.shape[0] - HIDDEN_ROWS) // 3
        if (y != other_y or left == right or y >= upper_limit
                or (y > HIDDEN_ROWS and floor[y + 1, left] != floor[y + 1, right])):
            return False
        receipt_at, colors = self.receipt
        fresh = receipt_at >= at - CONTACT_CONFIRM_SEC - TIME_EPSILON
        if y == HIDDEN_ROWS and colors != self.pair:
            if fresh and self.falling_at + MOVING_CONTACT_CONFIRM_SEC + TIME_EPSILON >= at:
                self.top_contact_score = player.score
                self.disputed_top = cells, player.score
                self.disputed_top_changed = False
                self.disputed_top_seen_at = None
                return True
            return False
        return fresh and self.falling_at >= at and set(colors).isdisjoint(self.pair)

    def upper_contact_unproven(self, cells: Placement, stamp: float) -> bool:
        """落下の記録と合わない最上段の縦組は、おじゃまの演出中に確定しない。"""
        if (cells[0][0] > HIDDEN_ROWS or cells[0][1] != cells[1][1] or self.receipt is None
                or self.falling_at is None or self.pair is None):
            return False
        at, pair = self.receipt
        return stamp - at > RECENT_FALL_SEC and set(pair).isdisjoint(self.pair)

    def conflicts_with_fall(self, cells: Placement, at: float, score: int | None) -> bool:
        """片方が支えに着いてから回せる間は、縦組の読みが続いても保留する。"""
        if self.projected_contact is not None:
            previous, before = self.projected_contact
            if previous == cells and before == score and cells not in self.projected:
                return True
            self.projected_contact = None
        saw_pivot = (self.flying_at is not None and 0 <= at - self.flying_at <= RECENT_FALL_SEC
                     and any(p[0][0] == p[1][0] and len(set(p) & set(cells)) == 1 for p in self.projected))
        if (self.falling_at is not None and self.falling_at >= at and score == self.pending_score
                and cells[0][1] == cells[1][1] and cells not in self.projected
                and (saw_pivot or self.split_receipt_disagrees(cells, at))):
            self.projected_contact = cells, score
            return True
        return False

    def split_receipt_disagrees(self, cells: Placement, at: float) -> bool:
        if self.split_pivot is None:
            return False
        pivot, seen_at = self.split_pivot
        return (pivot in cells and 0 <= at - seen_at <= OBSERVATION_GAP_SEC
                and self.fall_receipt_disagrees(at))

    def fall_receipt_disagrees(self, at: float) -> bool:
        if self.pair is None or self.receipt is None or self.pair[0] != self.pair[1]:
            return False
        observed_at, colors = self.receipt
        return (observed_at >= at - CONTACT_CONFIRM_SEC - TIME_EPSILON
                and colors != self.pair and self.pair[0] in colors)

    def already_present(self, cells: Placement) -> bool:
        base = self.confirmed_base if self.confirmed_base is not None else self.recovery_confirmed_base
        return self.phase_started_on_stable_board and base is not None and all(
            base[y, x] == c and (self.vacated is None or not self.vacated[y, x])
            for y, x, c in cells
        )

    def contact_with_airborne_pair(self, cells: Placement, confirmed: np.ndarray | None,
                                   airborne: bool) -> bool:
        if airborne and confirmed is not None and all(confirmed[y, x] == 0 for y, x, _ in cells):
            self.airborne_contact = cells
        if self.airborne_contact != cells:
            return False
        return confirmed is None or any(confirmed[y, x] != c for y, x, c in cells)

    def incomplete_top_contact(self, floor: np.ndarray, confirmed: np.ndarray | None,
                               stamp: float) -> bool:
        prior = self.hidden_candidate
        self.hidden_candidate = None
        if self.base is None or self.pair is None or self.pair[0] == self.pair[1] or confirmed is None:
            return False
        expected = (floor == self.pair[0]) | (floor == self.pair[1])
        new_cells = (self.base == 0) & expected
        if not np.any(new_cells[HIDDEN_ROWS]):
            return False
        additions = np.argwhere(new_cells)
        if len(additions) != 1:
            return False
        y, x = map(int, additions[0])
        if y != HIDDEN_ROWS or confirmed[y, x] != floor[y, x]:
            return False
        cell = (y, x, int(floor[y, x]))
        self.hidden_candidate = cell, stamp
        return prior is not None and prior[0] == cell and 0 < stamp - prior[1] <= OBSERVATION_GAP_SEC

    def confirm_contact(self, cells: Placement, player: SideResult, floor: np.ndarray,
                        stamp: float, noisy: bool) -> int | None:
        if self.pending is not None and self.pending[0] == cells:
            at = self.pending[1]
            lapse = stamp - at
            moving = noisy or player.state in (BoardState.CHAIN, BoardState.GRAVITY_SETTLE, BoardState.MENU)
            moving |= self.falling_at is not None and self.falling_at >= at
            minimum = MOVING_CONTACT_CONFIRM_SEC if moving else CONTACT_CONFIRM_SEC
            if (minimum - TIME_EPSILON <= lapse <= OBSERVATION_GAP_SEC
                    and player.state != BoardState.TSUMO_FALL):
                if self.conflicts_with_fall(cells, at, player.score):
                    return None
                if player.state == BoardState.OJAMA_FALL and self.upper_contact_unproven(cells, stamp):
                    self.contact_uncertain = True
                    self.pending = None
                    return None
                if self.conflicting_receipt(at, cells, player,floor):
                    self.contact_uncertain = True
                    self.pending = None
                    return None
                if self.phase == 0 and player.state == BoardState.MENU:
                    self.late_opening_base = floor
                return self.land(stamp, cells, floor)
            if lapse <= OBSERVATION_GAP_SEC:
                return None
        self.last_contact_read = cells, stamp
        self.pending = cells, stamp
        self.pending_score = player.score
        return None

    def opening_ground_contact(self, player: SideResult, raw: np.ndarray, floor: np.ndarray,
                               stamp: float) -> int:
        """試合開始時の空盤に、ほかの色が混ざらず同じ組が残っているか確かめる。"""
        if (self.base is None or self.base.any() or player.score is None
                or not 0 < player.score < MIN_CHAIN_SCORE or player.chain_event is not None
                or player.next_slide_motion or not np.array_equal(raw, floor)):
            self.pending = None
            return 0
        cells = _additions(self.base, floor, self.pair)
        if cells is None or not all(y == floor.shape[0] - 1 for y, _, _ in cells):
            self.pending = None
            return 0
        prior = self.pending
        if (prior is not None and prior[0] == cells and self.pending_score == player.score
                and self.last_contact_read is not None
                and 0 < stamp - self.last_contact_read[1] <= OBSERVATION_GAP_SEC):
            if stamp - prior[1] >= OPENING_FLOOR_CONFIRM_SEC - TIME_EPSILON:
                return self.land(stamp, cells, floor)
        else:
            self.pending = cells, stamp
            self.pending_score = player.score
        self.last_contact_read = cells, stamp
        return 0

    def covered_contact_confirmed(self, cells: Placement | None, score: int, stamp: float) -> bool:
        prior = self.covered_contact
        if self.covered_score is None or self.covered_score[0] != score:
            self.covered_score = score, stamp
        self.covered_contact = (cells, stamp) if cells is not None else None
        return (cells is not None and prior is not None and prior[0] == cells
                and CONTACT_CONFIRM_SEC - TIME_EPSILON <= stamp - prior[1] <= MOVING_CONTACT_CONFIRM_SEC + TIME_EPSILON
                and stamp - self.covered_score[1] >= OCCLUDED_DROP_SETTLE_SEC - TIME_EPSILON)

    def covered_vertical_landing(self, player: SideResult, floor: np.ndarray, stamp: float) -> int | None:
        if (player.state != BoardState.OJAMA_FALL or player.score is None or player.next_slide_motion
                or not self.phase_started_on_stable_board or self.base is None or self.pair is None
                or self.pair[0] == self.pair[1]):
            self.covered_score = self.covered_contact = None
            return None
        cells = _vertical_below_hidden(self.base, floor, self.pair)
        if cells is not None and (self.already_present(cells) or self.upper_contact_unproven(cells, stamp)):
            cells = None
        return self.land(stamp, cells, floor) if self.covered_contact_confirmed(cells, player.score, stamp) else None

    def covered_empty_floor(self, player: SideResult, floor: np.ndarray, stamp: float) -> int | None:
        """連鎖後の空盤に落下した縦組を、覆われていない床で確認する。"""
        if (self.base is None or self.base.any() or not self.phase or player.score is None
                or player.next_slide_motion or self.falling_at is None
                or stamp - self.falling_at > RECENT_FALL_SEC + TIME_EPSILON):
            self.covered_score = self.covered_contact = None
            return None
        cells = _additions(self.base, floor, None)
        if (cells is None or cells[0][1] != cells[1][1] or cells[1][0] != floor.shape[0] - 1
                or np.count_nonzero(floor) != len(cells)):
            cells = None
        return self.land(stamp, cells, floor) if self.covered_contact_confirmed(cells, player.score, stamp) else None

    def observe(self, player: SideResult, preview: int | None, seed: int | None, stamp: float,
                candidate: int | None = None, *, recover_contacts: bool = False) -> int | None:
        if player.raw_cnn_board is None:
            return None
        raw,floor,confirmed = _grounded_observations(player)
        self.release_cleared_contact(player.state,raw,confirmed,stamp)
        key = _key(player)
        contact = self.observe_unanchored(key,floor,confirmed,player.state,stamp) if self.paused or self.phase is None else None
        if self.count is None and self.phase is None:
            self.remember_unanchored_landing(key, contact, stamp)
        value=self.recover(preview,candidate,seed,key,stamp)
        chain=player.state in (BoardState.CHAIN,BoardState.GRAVITY_SETTLE)
        new_chain=player.state==BoardState.CHAIN and not self.was_chain
        self.was_chain=chain
        if value is not None and (self.phase is None or self.phase<value):
            return self.anchor(value, key, seed, floor, confirmed, stamp, player, contact)
        if self.paused and value==self.phase and key is not None:
            self.paused=False
        if self.paused or self.count is None or self.phase is None:
            return None
        waiting_for_game = player.state==BoardState.MENU and (player.score is None or player.score<=0 or key is None)
        if self.phase==self.count==0 and (chain or waiting_for_game):
            if recover_contacts and chain:
                return self.opening_ground_contact(player, raw, floor, stamp)
            self.pending=None
            return 0
        if self.count>self.phase:
            if not self.rearm(player,raw,floor,confirmed,key,seed,stamp,recover_contacts=recover_contacts):
                return self.count
        elif key is not None and value==self.phase and self.queue is None:
            self.queue=key
        elif seed is None and key is not None:
            self.confirm_relative_queue(key,stamp)
        if player.state==BoardState.OJAMA_FALL:
            if self.pending is not None and stamp-self.pending[1]<=OBSERVATION_GAP_SEC:
                cells,at=self.pending
                if self.geometry(floor,stamp)==cells and cells!=self.last_contact:
                    if stamp-at>=CONTACT_CONFIRM_SEC-TIME_EPSILON and not self.upper_contact_unproven(cells, stamp):
                        return self.land(stamp,cells,floor)
            if self.pair is None:
                self.pending=None
                if recover_contacts and (covered := self.covered_empty_floor(player, floor, stamp)) is not None:
                    return covered
                return self.count
        if player.state==BoardState.TSUMO_FALL:
            self.falling_at=stamp
        airborne=self.remember_fall(raw,floor,stamp)
        self.remember_empty(raw,confirmed,stamp)
        return self.contact(player,raw,floor,confirmed,stamp,new_chain,airborne,recover_contacts=recover_contacts)

    def contact(self, player: SideResult, raw: np.ndarray, floor: np.ndarray, confirmed: np.ndarray | None,
                stamp: float, new_chain: bool, airborne: bool, *, recover_contacts: bool = False) -> int | None:
        if new_chain or player.state not in (BoardState.CHAIN, BoardState.GRAVITY_SETTLE):
            self.chain_score=player.score if new_chain else None
        if new_chain:
            self.last_contact=None
        restored = self.recovered_top_contact(player, floor, confirmed, stamp)
        if restored is not None:
            return self.land(stamp, restored, floor)
        if self.contact_uncertain and (self.receipt is None or self.receipt[1] != self.pair):
            return self.land(stamp) if self.confirmed_chain(player,stamp) else None
        self.contact_uncertain=False
        cells=self.geometry(floor,stamp)
        noisy = cells is None and player.state==BoardState.OJAMA_FALL and self.pair is not None and self.base is not None
        if noisy:
            cells = _unchanged_columns(self.base,floor,self.pair)
        if cells is None:
            cells = self.contact_after_board_change(player.state,floor,confirmed)
        if cells is not None and (cells==self.last_contact or self.already_present(cells)):
            self.pending=None
            cells=None
        if cells is not None:
            self.covered_contact = self.covered_score = None
            self.hidden_candidate=None
            if self.contact_with_airborne_pair(cells,confirmed,airborne):
                self.pending=None
                return None
            return self.confirm_contact(cells,player,floor,stamp,noisy)
        if recover_contacts:
            covered = self.covered_vertical_landing(player, floor, stamp)
            if covered is not None:
                return covered
        prior_contact = self.pending is not None or self.flying_at is not None or self.receipt is not None
        pending = self.pending_confirmed(player, raw, confirmed, stamp)
        if pending is not None:
            return self.land(stamp, pending, floor)
        unresolved = self.contact_still_uncertain(player, raw, stamp)
        self.pending=None
        if new_chain and prior_contact and stamp-self.phase_since>=MIN_PLACEMENT_SEC:
            return self.land(stamp)
        if self.confirmed_chain(player,stamp):
            return self.land(stamp)
        if not airborne and self.settled_receipt(player.state,floor,confirmed,stamp):
            return self.land(stamp)
        if (noisy and self.confirmed_base is not None and confirmed is not None and self.pair is not None
                and _covered_vertical_contact(self.confirmed_base, floor, confirmed, self.pair)):
            return None
        if player.state==BoardState.STABLE and not airborne and self.incomplete_top_contact(floor,confirmed,stamp):
            return None
        if player.state in (BoardState.STABLE, BoardState.OJAMA_FALL) and self.top_pair_on_uncertain_board(floor, confirmed):
            return None
        if new_chain and player.chain_event is None and stamp - self.phase_since >= MIN_PLACEMENT_SEC:
            return None
        return None if player.next_slide_motion or unresolved else self.count


class SettledTsumoCount:
    def __init__(self) -> None:
        self.sides=(_Side(),_Side())
        self._preview=PreviewCount()
        self._seed: int | None=None
        self._opening=False
        self._preplay=False
        self._ended=False

    def start(self) -> None:
        self.sides=(_Side(count=0),_Side(count=0))
        self._preview=PreviewCount(started=True)
        self._seed=None
        self._opening=True
        self._preplay=self._ended=False

    def hold(self) -> None:
        for side in self.sides:
            side.paused=True
            side.resumed=None
            side.contact_empty_since=None
            side.pending=None
            side.last_contact_read=None
            side.pending_score=None
            side.receipt=None
            side.chain_score=None
            side.waiting_base=side.waiting_contact=None
            side.waiting_landing=None
            side.empty_read=side.vacated=None
            side.airborne_contact=None
            side.projected_contact=None
            side.split_pivot=None
            side.hidden_candidate=None
            side.contact_uncertain=False
            side.reset_disputed_top()
            side.landed_floor=None

    def settled(self, side: str, stamp: float, colors: Pair | None = None) -> None:
        if colors is not None:
            self.sides[0 if side=='1P' else 1].receipt=stamp,(min(colors),max(colors))

    def observe(self, result: PipelineResult, helper: PreviewCount | None = None) -> Counts:
        from src.phase_j.live_chain_regen import enabled as regen_carry_enabled

        players=(result.p1,result.p2)
        if not result.is_match_active or result.match_end_locked:
            if result.match_end_locked:
                self._ended=True
                self.hold()
            may_start=self._ended or all(side.count is None for side in self.sides)
            if may_start and all(p.score==0 and p.raw_cnn_board is not None and not p.raw_cnn_board._grid.any() for p in players):
                self._preplay=True
            return None,None
        if self._preplay:
            self.start()
        if helper is None:
            self._preview.update(result)
            helper=self._preview
        if self._seed is not None and helper.seed is not None and self._seed!=helper.seed:
            return None,None
        self._seed=helper.seed if helper.seed is not None else self._seed
        values = []
        for side, player, hint in zip(self.sides, players, helper.sides, strict=True):
            value = hint.value
            if (value is None and self._opening and side.count==0 and not side.paused
                    and player.score==0 and player.raw_cnn_board is not None and not player.raw_cnn_board._grid.any()):
                value = 0
            was_paused, before_phase, before = side.paused, side.phase, side.count
            current = side.observe(player, value, self._seed, result.time_sec, hint.candidate_position,
                                   recover_contacts=regen_carry_enabled())
            values.append(side.count_after_hold(was_paused, before_phase, before, current, player, result.time_sec))
        return values[0],values[1]

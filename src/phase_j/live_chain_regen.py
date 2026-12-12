"""入力再検証をまたぐ連鎖通知を、同じ側の観測でつなぐ。"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field, replace
import os
from typing import TYPE_CHECKING, Any

from src.board_state_machine import BoardState
from src.chain_continuity import MAX_READ_DIFFERENCES, pair
from src.chain_detector import CHAIN_MECHANISM_FORMULA_READ, ChainEvent
from src.formula_plausibility import MIN_GROUP, SCORE_PER_PUYO, possible_stages
from src.score_ocr import FORMULA_NEW_SESSION_MIN_GAP_SEC, FORMULA_SESSION_RESET_SEC, FORMULA_STEP_CONFIRM_FRAMES

from .live_score_box import nearby_formula
from .live_source import RECOGNITION_HZ
from .live_verify_split import DETAIL_KEY, SOFT_HOLD_MAX_SEC, STAGE_SCORE

if TYPE_CHECKING:
    from src.board import Board
    from src.recognition_pipeline import PipelineResult, RecognitionPipeline, SideResult
    from src.score_ocr import ScoreOcr, Side
    from .live_source import CapturedFrame


FLAG_ENV = 'PUYO_LIVE_CHAIN_REGEN_CARRY'
# 長い再検証の直後は 1 段分の幕間が抜けうる。現在の認識の 2 秒より少し長く待つ。
RECHECK_SEC = 3.5
MIN_UNCHANGED_COLUMNS = 2
MIN_PUYO_COLOR, MAX_PUYO_COLOR = 1, 5
# 入力保留中はカメラの読み直しで待つため、観測間に入力時刻の飛びが出る。
MAX_HELD_FRAME_STEP = 3


def enabled() -> bool:
    return os.environ.get(FLAG_ENV, '0') == '1'


def _queue(side: SideResult) -> tuple[int, ...]:
    front, back = pair(side.next_pair), pair(side.dnext_pair)
    return front + back if front and back else ()


def _columns(board: Board) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(cell) for cell in column
                       if MIN_PUYO_COLOR <= cell <= MAX_PUYO_COLOR)
                 for column in board._grid[:0:-1].T)


def _unmatched(before: tuple[int, ...], after: tuple[int, ...]) -> int:
    """重力で並び順は変わらない。消えたぷよを除いて一致しない現在の色を数える。"""
    matches = [0] * (len(after) + 1)
    for old in before:
        preceding = 0
        for i, color in enumerate(after, 1):
            prior = matches[i]
            matches[i] = preceding + 1 if color == old else max(prior, matches[i - 1])
            preceding = prior
    return len(after) - matches[-1]


def _boards_agree(before: Board, after: Board) -> bool:
    columns = tuple(zip(_columns(before), _columns(after), strict=True))
    anchors = [old for old, new in columns if old and old == new]
    return (len(anchors) >= MIN_UNCHANGED_COLUMNS
            and sum(map(len, anchors)) >= MIN_GROUP
            and sum(_unmatched(old, new) for old, new in columns) <= MAX_READ_DIFFERENCES)


def _missing_erased(points: int, stage: int, board: Board) -> int | None:
    plausible = []
    for count in range(MIN_GROUP, board._grid[1:].size + 1):
        left = count * SCORE_PER_PUYO
        right, remainder = divmod(points, left)
        if not remainder and stage in possible_stages(left, right):
            plausible.append(count)
    return plausible[0] if len(plausible) == 1 else None


def _snapshot_ocr(ocr: ScoreOcr) -> ScoreOcr:
    reader = copy(ocr)
    reader._region_offsets = ocr._region_offsets.copy()
    alignment = getattr(ocr, '_auto_align', None)
    if alignment is not None:
        fixed = type(alignment)()
        for side, state in alignment.sides.items():
            fixed.sides[side].transform = state.transform
        reader._auto_align = fixed
    return reader


@dataclass
class _Confirmation:
    frame: int = -1
    first_frame: int = -1
    value: tuple[int, ...] = ()
    count: int = 0

    def observe(self, frame: int, value: tuple[int, ...], max_step: int = 1) -> bool:
        if 0 < frame - self.frame <= max_step and value == self.value:
            self.count += 1
        else:
            self.first_frame, self.count = frame, 1
        self.frame, self.value = frame, value
        return self.count >= FORMULA_STEP_CONFIRM_FRAMES


@dataclass
class _Continuation:
    event: ChainEvent
    old_board: Board
    queue: tuple[int, ...]
    reader: ScoreOcr
    last_formula: tuple[int, int]
    confirmed_at: float
    score_after: int
    erased: int
    same_step_allowed: bool
    joined: bool = False
    score_seen: int | None = None
    closed: bool = False
    formula: _Confirmation = field(default_factory=_Confirmation)
    score: _Confirmation = field(default_factory=_Confirmation)

    def observe_score(self, number: int, frame: int) -> None:
        if self.score.observe(frame, (number,)):
            self.score_seen = number
            if number == self.score_after:
                self.same_step_allowed = False
            floor = self.score_after - (self.last_formula[0] * self.last_formula[1]
                                        if self.same_step_allowed else 0)
            self.closed = number < floor

    def step(self, left: int, right: int) -> tuple[int, int, int] | None:
        current = self.event.chain_count
        stages = possible_stages(left, right)
        if ((left, right) == self.last_formula and current in stages
                and self.same_step_allowed and self.score_seen is None):
            return current, 0, 0
        gap = 0 if self.score_seen is None else self.score_seen - self.score_after
        if current + 1 in stages and gap == 0:
            return current + 1, left * right, left // SCORE_PER_PUYO
        if current + 2 in stages and gap > 0:
            lost = _missing_erased(gap, current + 1, self.old_board)
            if lost is not None:
                return current + 2, gap + left * right, lost + left // SCORE_PER_PUYO
        return None

    def advance(self, side: SideResult, frame: CapturedFrame) -> ChainEvent | None:
        now = frame.media_sec
        window = FORMULA_SESSION_RESET_SEC if self.joined else RECHECK_SEC
        queue = _queue(side)
        self.closed = now - self.confirmed_at > window or bool(queue and queue != self.queue)
        if self.closed or not queue:
            return None
        name = side.side
        number, _, labels, confs = self.reader.read_side_detail(frame.image, name)
        if number is not None:
            self.observe_score(number, frame.index)
            return self.fragment(side) if not self.closed else None
        reading = self.reader.read_formula_side(frame.image, name, labels, confs)
        if not reading.valid or reading.left is None or reading.right is None:
            return self.fragment(side)
        terms = (reading.left, reading.right)
        if not self.formula.observe(frame.index, terms):
            return self.fragment(side)
        step = self.step(*terms)
        if step is None:
            self.closed = True
            return None
        if not self.joined and (side.raw_cnn_board is None or not _boards_agree(self.old_board, side.raw_cnn_board)):
            return None
        return self.join(step, terms, now)

    def join(self, step: tuple[int, int, int], terms: tuple[int, int], now: float) -> ChainEvent:
        stage, points, erased = step
        power = self.event.base_score + points
        self.erased += erased
        self.event = replace(self.event, end_sec=now, chain_count=stage, total_erased=self.erased,
                             base_score=power, total_score=power, score_estimated=False)
        self.last_formula, self.confirmed_at = terms, now
        self.score_after += points
        self.score_seen, self.same_step_allowed, self.joined = None, True, True
        return self.event

    def fragment(self, side: SideResult) -> ChainEvent | None:
        event = side.chain_event
        if self.joined and event is not None and event.chain_count <= self.event.chain_count and (
            self.score_seen is None or self.score_seen == self.score_after
        ):
            return self.event
        return None


def _capture(pipe: RecognitionPipeline, side: SideResult, name: Side, now: float) -> _Continuation | None:
    event, board, queue = side.chain_event, side.raw_cnn_board, _queue(side)
    if event is None or event.mechanism != CHAIN_MECHANISM_FORMULA_READ or board is None or not queue:
        return None
    accum = getattr(pipe, f'_formula_accum_{name.lower()}')
    tracker = getattr(pipe, f'_score_tracker_{name.lower()}')
    score = tracker.last_score if tracker is not None else None
    ocr = pipe._score_ocr
    if (accum is None or not accum.steps or accum.last_valid_t is None or ocr is None or score is None
            or accum._placed_after_step or now - accum.last_valid_t > FORMULA_SESSION_RESET_SEC
            or accum.total_power != event.base_score):
        return None
    last = accum.steps[-1]
    if event.chain_count not in possible_stages(last.left, last.right):
        return None
    ongoing = not accum._saw_interlude
    erased = sum(step.left // SCORE_PER_PUYO for step in accum.steps)
    return _Continuation(event, board.copy(), queue, _snapshot_ocr(ocr), (last.left, last.right), now,
                         score + (last.product if ongoing else 0), erased, ongoing)


@dataclass
class _HeldChain:
    """得点欄の読めない側を、保留中の式・予告と復帰後の盤で確認する。"""

    side: Side
    reader: ScoreOcr
    detector: Any
    before: Board
    queue: tuple[int, ...]
    started_at: float
    capture_at: float
    confirmed_at: float
    event: ChainEvent | None
    last_terms: tuple[int, int] | None
    erased: int
    hold_erased: int = 0
    seen: bool = False
    reset: bool = False
    joined: bool = False
    closed: bool = False
    formula: _Confirmation = field(default_factory=_Confirmation)

    def observe_hold(self, image: Any, captured: float) -> None:
        now = self.started_at + captured - self.capture_at
        if now - self.started_at > SOFT_HOLD_MAX_SEC:
            self.closed = True
        if not self.closed:
            self.observe(image, round(now * RECOGNITION_HZ), now)

    def observe(self, image: Any, index: int, now: float) -> bool:
        if now - self.confirmed_at > FORMULA_SESSION_RESET_SEC and self.event is not None:
            self.closed = True
            return False
        reading = self.reader.read_formula_side(image, self.side)
        terms = (reading.left, reading.right) if reading.valid else None
        if terms is None or not possible_stages(*terms):
            terms = nearby_formula(self.reader, image, self.side, self.reader._region_offsets[self.side])
        if terms is None:
            self.formula = _Confirmation()
            return False
        if not self.formula.observe(index, terms, MAX_HELD_FRAME_STEP):
            return False
        stage = self.event.chain_count if self.event is not None else 0
        repeat = terms == self.last_terms
        if repeat and now - self.confirmed_at < FORMULA_NEW_SESSION_MIN_GAP_SEC:
            self.seen, self.confirmed_at = True, now
            return True
        stages = possible_stages(*terms)
        if not repeat and (stage + 1 not in stages or stage in stages or (not stage and stages != {1})):
            self.closed = True
            return False
        pair_result = self.detector.detect_both(image)
        preview = _queue(pair_result.p1 if self.side == '1P' else pair_result.p2)
        if not preview:
            return False
        if preview != self.queue and (stage or self.queue[2:] != preview[:2]):
            self.closed = True
            return False
        self.queue = preview
        if repeat:
            self.seen, self.confirmed_at = True, now
        else:
            self.add(stage + 1, terms, now)
        return True

    def add(self, stage: int, terms: tuple[int, int], now: float) -> None:
        count = terms[0] // SCORE_PER_PUYO
        points = terms[0] * terms[1]
        self.erased += count
        self.hold_erased += count
        first = self.formula.first_frame
        if self.event is None:
            self.event = ChainEvent(first / RECOGNITION_HZ, now, self.before, stage, self.erased,
                                    points, points, 0, 0, 0, False, CHAIN_MECHANISM_FORMULA_READ)
        else:
            power = self.event.base_score + points
            self.event = replace(self.event, end_sec=now, chain_count=stage, total_erased=self.erased,
                                 total_score=power, base_score=power, score_estimated=False)
        self.last_terms, self.confirmed_at, self.seen = terms, now, True

    def board_agrees(self, board: Board) -> bool:
        if self.last_terms is None:
            return False
        # 式が出た直後には、その段で消えるぷよがまだ盤に写る。
        erased_before = self.hold_erased - self.last_terms[0] // SCORE_PER_PUYO
        minimum = max(0, erased_before - MAX_READ_DIFFERENCES)
        if minimum == 0 and _boards_agree(self.before, board):
            return True
        columns = tuple(zip(_columns(self.before), _columns(board), strict=True))
        added = sum(_unmatched(old, new) for old, new in columns)
        removed = sum(_unmatched(new, old) for old, new in columns)
        return added <= MAX_READ_DIFFERENCES and removed >= max(MIN_GROUP, minimum)

    def resume(self, side: SideResult, frame: CapturedFrame) -> ChainEvent | None:
        if self.closed or not self.reset:
            self.closed = True
            return None
        preview = _queue(side)
        if not preview:
            return None
        # 復帰時だけ、連鎖後のNEXT繰上がりを一度許す。後続の発火には引き継がない。
        promoted = preview != self.queue and self.queue[2:] == preview[:2] and not self.joined
        if preview != self.queue and not promoted:
            self.closed = True
            return None
        reading = False if promoted else self.observe(frame.image, frame.index, frame.media_sec)
        if self.closed or not self.seen or self.event is None:
            return None
        if not self.joined:
            if side.raw_cnn_board is None or not self.board_agrees(side.raw_cnn_board):
                return None
            self.joined = True
            self.closed = promoted
            return self.event
        fragment = side.chain_event
        if reading or (fragment is not None and fragment.chain_count <= self.event.chain_count):
            return self.event
        return None


def _capture_held(pipe: RecognitionPipeline, name: Side, prior: PipelineResult,
                  captured_at: float) -> _HeldChain | None:
    side = prior.p1 if name == '1P' else prior.p2
    board, queue = side.raw_cnn_board, _queue(side)
    ocr, detector = pipe._score_ocr, pipe._next_detector
    if board is None or not queue or ocr is None or detector is None:
        return None
    event = side.chain_event
    formula, erased = None, 0
    if event is not None:
        accum = getattr(pipe, f'_formula_accum_{name.lower()}')
        if (event.mechanism != CHAIN_MECHANISM_FORMULA_READ or accum is None or not accum.steps
                or accum._placed_after_step or accum.total_power != event.base_score
                or accum.last_valid_t is None or prior.time_sec - accum.last_valid_t > FORMULA_SESSION_RESET_SEC):
            return None
        last = accum.steps[-1]
        formula = (last.left, last.right)
        if event.chain_count not in possible_stages(*formula):
            return None
        erased = sum(step.left // SCORE_PER_PUYO for step in accum.steps)
    return _HeldChain(name, _snapshot_ocr(ocr), detector, board.copy(), queue, prior.time_sec,
                      captured_at, prior.time_sec, event, formula, erased)


def _opening(result: PipelineResult, previous: PipelineResult | None) -> bool:
    if result.is_match_active or result.match_end_locked:
        return False
    if result.p1.score == result.p2.score == 0:
        return True
    return bool(previous is not None and previous.frame_idx + 1 == result.frame_idx
                and not previous.is_match_active and previous.p1.score == previous.p2.score == 0)


class LiveChainRegenCarry:
    def __init__(self) -> None:
        self.last: PipelineResult | None = None
        self.captured_at: float | None = None
        self.held: _HeldChain | None = None
        self.pending: dict[str, _Continuation] = {}

    def clear(self) -> None:
        self.last = None
        self.captured_at = None
        self.held = None
        self.pending.clear()

    def observe_hold(self, pipe: RecognitionPipeline, diagnostics: dict[str, Any],
                     sample: tuple[Any, float] | None) -> None:
        failure = diagnostics.get(DETAIL_KEY) or {}
        if sample is None or not diagnostics.get('transport_ready') or failure.get('stage') != STAGE_SCORE:
            self.held = None
            return
        name = failure.get('side')
        if name not in ('1P', '2P'):
            self.held = None
            return
        if self.held is not None and self.held.side != name:
            self.held = None
        if self.held is None and self.last is not None and self.captured_at is not None:
            if self.last.is_match_active and not self.last.match_end_locked:
                self.held = _capture_held(pipe, name, self.last, self.captured_at)
        if self.held is not None:
            self.held.observe_hold(*sample)

    def hold(self, pipe: RecognitionPipeline, diagnostics: dict[str, Any]) -> None:
        prior = self.last
        self.last = None
        self.pending.clear()
        if self.held is not None:
            self.held.reset = True
        failure = diagnostics.get(DETAIL_KEY) or {}
        if (prior is None or not prior.is_match_active or prior.match_end_locked
                or not diagnostics.get('transport_ready') or failure.get('stage') != STAGE_SCORE):
            return
        # 読取りに失敗した側の得点枠を、復帰の根拠に使わない。
        failed = failure.get('side')
        name: Side
        if failed == '1P':
            name, side = '2P', prior.p2
        elif failed == '2P':
            name, side = '1P', prior.p1
        else:
            return
        saved = _capture(pipe, side, name, prior.time_sec)
        if saved is not None:
            self.pending[name] = saved

    def publish(self, result: PipelineResult, frame: CapturedFrame) -> PipelineResult:
        prior, self.last = self.last, result
        self.captured_at = getattr(frame, 'captured_at', None)
        opening = _opening(result, prior)
        if opening or result.match_end_locked:
            self.pending.clear()
            self.held = None
        sides = [result.p1, result.p2]
        for i, side in enumerate(sides):
            if opening and side.state is BoardState.MENU and side.chain_event is not None:
                sides[i] = replace(side, chain_event=None)
                continue
            if self.held is not None and self.held.side == side.side:
                trail = self.held
                event = trail.resume(side, frame) if result.is_match_active else None
                if trail.closed or frame.media_sec - trail.confirmed_at > FORMULA_SESSION_RESET_SEC:
                    self.held = None
                if event is not None:
                    sides[i] = replace(side, chain_event=event)
            saved = self.pending.get(side.side)
            if saved is None:
                continue
            if result.is_match_active:
                event = saved.advance(side, frame)
                if event is not None:
                    sides[i] = replace(side, chain_event=event)
            if saved.closed or frame.media_sec - saved.confirmed_at > RECHECK_SEC:
                del self.pending[side.side]
        if sides[0] is result.p1 and sides[1] is result.p2:
            return result
        return replace(result, p1=sides[0], p2=sides[1])

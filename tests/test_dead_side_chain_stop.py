"""負けが確定した側の新しい連鎖の記録を止める旗 (W72 の残り、2026-11-23) の試験。"""
from collections import deque
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from src.dead_side_chain_stop import DeadSideChainStop, enabled
from src.phase_j.live_snapshot import HISTORY_FRAMES, LiveSnapshotInputs


@dataclass
class Side:
    chain_event: Any = None
    state: str = 'STABLE'
    raw_cnn_board: Any = None
    cnn_board: Any = None
    prefire_snapshot: Any = None
    midchain_board: Any = None


@dataclass
class Result:
    p1: Side = field(default_factory=Side)
    p2: Side = field(default_factory=Side)
    confirmed_dead_sides: tuple = ()
    terminal_evidence_available: bool = False


def event(trigger: float) -> SimpleNamespace:
    return SimpleNamespace(trigger_sec=trigger, chain_count=1)


def test_blocks_only_events_started_after_death_seen() -> None:
    stop = DeadSideChainStop()
    stop.observe(('2P',), 10.0)
    assert stop.apply('2P', Side(event(10.5))).chain_event is None
    kept = Side(event(9.0))  # 負けが見える前に始まった記録 (負ける直前の本物の連鎖など) は触らない
    assert stop.apply('2P', kept) is kept
    other = Side(event(10.5))  # 勝った側の連鎖はそのまま
    assert stop.apply('1P', other) is other


def test_blocked_event_stays_blocked_after_death_disappears() -> None:
    stop = DeadSideChainStop()
    stop.observe(('2P',), 1.0)
    assert stop.apply('2P', Side(event(7.6))).chain_event is None
    stop.observe((), 8.0)  # ばたんきゅーが消えても、同じ記録は戻さない
    assert stop.apply('2P', Side(event(7.6))).chain_event is None
    fresh = Side(event(12.0))  # 次の試合の新しい記録は出す
    assert stop.apply('2P', fresh) is fresh


def test_death_start_resets_when_hidden() -> None:
    stop = DeadSideChainStop()
    stop.observe(('1P',), 5.0)
    stop.observe((), 6.0)
    stop.observe(('1P',), 40.0)
    kept = Side(event(39.0))
    assert stop.apply('1P', kept) is kept
    assert stop.apply('1P', Side(event(40.0))).chain_event is None


@pytest.mark.parametrize('env, expected', [({}, False), ({'PUYO_DEAD_SIDE_CHAIN_STOP': '1'}, True),
                                           ({'PUYO_CHAIN_CONTINUITY': '1'}, True)])
def test_flag(monkeypatch: pytest.MonkeyPatch, env: dict, expected: bool) -> None:
    monkeypatch.delenv('PUYO_DEAD_SIDE_CHAIN_STOP', raising=False)
    monkeypatch.delenv('PUYO_CHAIN_CONTINUITY', raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert enabled() is expected


def inputs(dead: tuple, stop: DeadSideChainStop | None) -> LiveSnapshotInputs:
    value = object.__new__(LiveSnapshotInputs)
    value.buffers = (deque(maxlen=HISTORY_FRAMES), deque(maxlen=HISTORY_FRAMES))
    value.latest, value.start = [None, None], 0.
    value.reader = SimpleNamespace()
    value.terminal = SimpleNamespace(update=lambda frame, stamp=None: dead)
    value.dead_stop = stop
    value.boundary = lambda result, stamp: None
    value.retain = lambda frame, side, idx, stamp: None
    value.snapshot = lambda idx, trigger: ('snapshot', trigger)
    return value


@pytest.mark.parametrize('stop, expected', [(None, 3.1), (DeadSideChainStop(), None)])
def test_live_update_drops_dead_side_event_only_with_flag(stop: Any, expected: float | None) -> None:
    value = inputs(('2P',), stop)
    value.update(None, Result(p1=Side(event(3.0)), p2=Side(event(2.9))), 2.9)
    out = value.update(None, Result(p1=Side(event(3.0)), p2=Side(event(3.1))), 3.1)
    assert out.confirmed_dead_sides == ('2P',)
    assert out.p1.chain_event.trigger_sec == 3.0 and out.p1.prefire_snapshot == ('snapshot', 3.0)
    got = out.p2.chain_event.trigger_sec if out.p2.chain_event is not None else None
    assert got == expected
    assert (out.p2.prefire_snapshot is None) is (expected is None)

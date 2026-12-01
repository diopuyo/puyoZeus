"""評価の例外を隔離した通知のあと、次の通知の EX 先行要求で止まらないこと (11/21 の全区間の再生で 1,299 秒に停止)。"""
from pathlib import Path

import pytest

from src.phase_j import live_bridge
from src.phase_j.live_eval_supervisor import evaluation_failure
from tests.test_live_24h_early_submit import notices, subject


def bridge_for(b3: object, directory: Path, held: list) -> live_bridge.RecognitionBridge:
    bridge = object.__new__(live_bridge.RecognitionBridge)
    bridge.b3, bridge.meter, bridge.profile, bridge.batch_ready_at = b3, None, [], 0.
    bridge.event_evaluator, bridge.evaluation_directory = None, directory
    bridge.evaluation_hold = lambda notice, game: held.append(notice.frame)
    return bridge


def test_isolated_failure_releases_early_request(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clock, held = [0.], []
    b3 = subject(monkeypatch, True, False, clock)
    bridge = bridge_for(b3, tmp_path, held)
    first, second = notices()[:2]
    iterator = bridge.timed_notice(first)
    assert next(iterator) is first and b3._early_ex_notice is first
    # 評価の本体が b3.update の前で例外 → 隔離 (HOLD) して次の通知へ。
    evaluation_failure(bridge, first, {}, TimeoutError('イベント評価応答なし'))
    next(iterator, None)
    assert held == [0] and b3._early_ex_notice is None and b3.early_ex_abandoned == 1
    clock[0] = second.captured_at
    following = bridge.timed_notice(second)
    assert next(following) is second       # 直す前はここで「EX先行要求の通知が未処理です」
    b3.update(second, None)
    assert b3._early_ex_notice is None
    assert (tmp_path / 'evaluation_errors.jsonl').exists()


def test_failure_after_update_changes_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clock, held = [0.], []
    b3 = subject(monkeypatch, True, False, clock)
    bridge = bridge_for(b3, tmp_path, held)
    first = notices()[0]
    iterator = bridge.timed_notice(first)
    next(iterator)
    b3.update(first, None)
    evaluation_failure(bridge, first, {}, TypeError('update の後の例外'))
    assert held == [0] and not hasattr(b3, 'early_ex_abandoned')


def test_bridge_without_b3_still_holds(tmp_path: Path) -> None:
    held = []
    bridge = bridge_for(None, tmp_path, held)
    evaluation_failure(bridge, notices()[0], {}, TypeError('B3 なし'))
    assert held == [0]

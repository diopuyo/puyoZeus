"""全同点盤面の死亡証明を要求ごとの予算で進める旗 (PUYO_PROOF_BUDGET、既定 OFF) を検証する。"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Callable

import numpy as np
import pytest

from src import exchange_proof_budget as budget_module
from src.board import Board
from src.exchange_death_inputs import hidden_proof
from src.exchange_event_landing import ExchangeLandingProjection
from src.exchange_event_multilanding import cached_proof
from src.exchange_proof_budget import PENDING_REASON

FIXTURE = Path(__file__).parent / 'fixtures' / 'proof_budget_tied268.json'
OLD_KEYS = {'dead', 'reason', 'maximum_score', 'tied_boards', 'checked', 'proofs'}
DEAD_INCOMING = 171   # 上限着弾 2 回で窒息する量 (test_e23 と同じ)
SURVIVE_INCOMING = 30
QUEUE = (1, 2, 3, 4)
OTHER_QUEUE = (2, 1, 3, 4)
THIRD_QUEUE = (3, 3, 1, 2)
CANCEL_SEND = 1000.   # この盤だけ楽観火力で相殺できる (= 死亡にならない) 印
MARK = 5              # 楽観火力を大きくする盤の印の色
STEPS = (21, 21, 17)  # buried(0)・buried(1)・buried(2) の証明の区切りの数 (= 近未来探索の回数)


def no_response(board: Board, queue: np.ndarray, hands: int, elapsed: float) -> float:
    """楽観火力を 0 にし、全配置の検査を残す。印 (MARK) のある盤だけは相殺できるほど大きくする。"""
    return CANCEL_SEND if np.any(board._grid == MARK) else 0.


def buried(column: int, rows: int = 5, color: int = 1) -> list:
    """既定は 1 回は耐え、2 回の上限着弾で窒息する受け盤面 (列ごとに 1 個だけ色を変える)。

    5 段の盤の証明 1 つは近未来探索 17〜21 回・612〜812 ノード、7 段は 1 回で窒息 (1 回・44 ノード)。
    """
    board = Board()
    board._grid[-rows:, :] = 9
    board._grid[-rows-1, column] = color
    return board._grid.tolist()


def stub() -> NS:
    """hidden_proof が使う属性だけを持つ projection。"""
    return NS(multi_landing_cache={}, _optimistic_response=no_response,
              hidden_death=NS(mark_used=lambda *a: None))


def bound(boards: list) -> dict:
    return dict(score=100., options=[dict(board=b) for b in boards])


def run(projection: NS, boards: list, incoming: int = DEAD_INCOMING, queue: tuple = QUEUE) -> dict:
    return hidden_proof(projection, bound(boards), queue, incoming, 1, 0., 2.)


def until_final(projection: NS, boards: list, incoming: int = DEAD_INCOMING) -> tuple[dict, int]:
    """証明中でなくなるまで同じ要求を繰り返す。(最後の結果, 要求の回数)。"""
    for count in range(1, 1000):
        value = run(projection, boards, incoming)
        if not value['budget']['pending']:
            return value, count
    raise AssertionError('終わらない')


THREE = [buried(0), buried(1), buried(2)]


@pytest.fixture
def flag(monkeypatch: pytest.MonkeyPatch) -> Callable[[bool], None]:
    def set_flag(on: bool) -> None:
        monkeypatch.setenv(budget_module.ENV, '1' if on else '0')
    return set_flag


def off_value(flag: Callable[[bool], None], boards: list, incoming: int = DEAD_INCOMING) -> dict:
    flag(False)
    value = run(stub(), boards, incoming)
    flag(True)
    return value


def test_default_is_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """2026-11-25 user 決定で既定 ON。明示の 0 で OFF にできる。"""
    from src.production_config import PROOF_BUDGET_DEFAULT
    monkeypatch.delenv(budget_module.ENV, raising=False)
    assert PROOF_BUDGET_DEFAULT is True and budget_module.enabled()
    monkeypatch.setenv(budget_module.ENV, '0')
    assert not budget_module.enabled()


def as_board(grid: list) -> Board:
    board = Board()
    board._grid = np.asarray(grid, dtype=board._grid.dtype)
    return board


def test_off_keeps_previous_loop(flag: Callable[[bool], None], monkeypatch: pytest.MonkeyPatch) -> None:
    """OFF は従来の cached_proof の繰り返しそのもの (予算の経路を通らず、監査の鍵も増えない)。"""
    flag(False)
    monkeypatch.setattr(budget_module, 'budgeted_proofs', lambda *a: pytest.fail('OFF で予算を使った'))
    projection = stub()
    value = run(projection, THREE)
    expected = [cached_proof(stub(), as_board(b), QUEUE, DEAD_INCOMING, 1, 0., 0) for b in THREE]
    assert set(value) == OLD_KEYS and not hasattr(projection, 'proof_budget_scenes')
    assert value['dead'] and value['checked'] == 3 and value['proofs'] == expected


@pytest.mark.parametrize('incoming,boards', [(DEAD_INCOMING, [buried(0), buried(1)]),
                                             (DEAD_INCOMING, [buried(c, rows=7) for c in range(6)]),
                                             (SURVIVE_INCOMING, [buried(0), buried(1)])])
def test_on_within_budget_matches_off(flag: Callable[[bool], None], incoming: int, boards: list) -> None:
    """同点盤面が少ない普通の場面 (本番の予算の値のまま) は、1 要求で終わり ON と OFF が同じ。"""
    off = off_value(flag, boards, incoming)
    on = run(stub(), boards, incoming)
    assert {k: on[k] for k in OLD_KEYS} == off
    assert on['budget']['pending'] is False and on['budget']['requests'] == 1


def test_resumes_until_all_dead(flag: Callable[[bool], None]) -> None:
    """近未来探索 59 回の場面は、1 要求目は証明中 (dead=False)、2 要求目で続きから進めて死亡。"""
    off = off_value(flag, THREE)
    projection = stub()
    first = run(projection, THREE)
    assert first['dead'] is False and first['budget']['pending'] and first['budget']['proven'] == 2
    assert first['proofs'][-1]['reason'] == PENDING_REASON and first['checked'] == 3
    assert first['budget']['future_calls'] == budget_module.FUTURE_CALL_BUDGET
    second = run(projection, THREE)
    assert second['dead'] is True and second['budget']['pending'] is False
    assert second['budget']['future_calls'] == sum(STEPS) - budget_module.FUTURE_CALL_BUDGET
    assert {k: second[k] for k in OLD_KEYS} == off
    assert run(projection, THREE)['budget']['future_calls'] == 0   # 済んだ場面はもう探索しない


@pytest.mark.parametrize('calls,nodes', [(1, budget_module.NODE_BUDGET), (50, 10)])
def test_interrupted_board_proof_matches_off(flag: Callable[[bool], None], monkeypatch: pytest.MonkeyPatch,
                                             calls: int, nodes: int) -> None:
    """1 区切りずつ (回数でもノードでも) 止めて続けても、盤ごとの証明の中身は OFF と同じ。"""
    off = off_value(flag, THREE)
    monkeypatch.setattr(budget_module, 'FUTURE_CALL_BUDGET', calls)
    monkeypatch.setattr(budget_module, 'NODE_BUDGET', nodes)
    value, count = until_final(stub(), THREE)
    assert {k: value[k] for k in OLD_KEYS} == off and count == sum(STEPS)


def test_survivor_found_later_confirms_not_dead(flag: Callable[[bool], None],
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """2 要求目で生き残る盤が見つかったら、その時点で dead=False と確定する (OFF と同じ)。"""
    boards = [buried(0), buried(1), buried(2, color=MARK)]
    off = off_value(flag, boards)
    monkeypatch.setattr(budget_module, 'FUTURE_CALL_BUDGET', 30)
    projection = stub()
    assert run(projection, boards)['budget']['pending']
    value = run(projection, boards)
    assert value['budget']['pending'] is False and value['dead'] is False
    assert {k: value[k] for k in OLD_KEYS} == off and off['proofs'][-1]['reason'] == 'optimistic_cancel'


def test_proof_node_limit_keeps_its_own_reason(flag: Callable[[bool], None]) -> None:
    """証明 1 つの上限 (旗 OFF と同じ) で切れた時は、その理由のまま確定する。"""
    flag(False)
    off = run(NS(**vars(stub()), multilanding_node_limit=5), [buried(0)])
    flag(True)
    on = run(NS(**vars(stub()), multilanding_node_limit=5), [buried(0)])
    assert {k: on[k] for k in OLD_KEYS} == off and off['proofs'][0]['reason'] == 'node_limit'
    assert on['budget']['pending'] is False


def test_next_jitter_keeps_progress(flag: Callable[[bool], None], monkeypatch: pytest.MonkeyPatch) -> None:
    """NEXT の読み揺れで鍵が変わっても、元の鍵に戻れば続きから進める。"""
    flag(True)
    monkeypatch.setattr(budget_module, 'FUTURE_CALL_BUDGET', 30)
    projection = stub()
    assert run(projection, THREE)['budget']['proven'] == 1
    assert run(projection, THREE, queue=OTHER_QUEUE)['budget']['requests'] == 1
    back = run(projection, THREE)
    assert back['budget']['requests'] == 2 and back['dead'] is True


def test_scene_limit_evicts_oldest(flag: Callable[[bool], None], monkeypatch: pytest.MonkeyPatch) -> None:
    flag(True)
    monkeypatch.setattr(budget_module, 'SCENE_LIMIT', 2)
    projection = stub()
    for queue in (QUEUE, OTHER_QUEUE, THIRD_QUEUE):
        run(projection, THREE, queue=queue)
    assert len(projection.proof_budget_scenes.scenes) == 2
    assert run(projection, THREE)['budget']['requests'] == 1   # 一番古い場面は捨てて最初から


def test_stored_proof_limit_evicts_oldest(flag: Callable[[bool], None], monkeypatch: pytest.MonkeyPatch) -> None:
    flag(True)
    monkeypatch.setattr(budget_module, 'STORED_PROOF_LIMIT', 3)
    projection = stub()
    run(projection, THREE)
    run(projection, THREE, queue=OTHER_QUEUE)
    scenes = projection.proof_budget_scenes.scenes
    assert len(scenes) == 1 and sum(len(s.results) for s in scenes.values()) <= 3


def test_match_change_clears_progress(flag: Callable[[bool], None]) -> None:
    flag(True)
    projection = NS(**vars(stub()), identity=(1, 4))
    assert run(projection, THREE)['budget']['pending']
    projection.identity = (1, 5)                     # 同じ試合の別の交換は残す
    assert run(projection, THREE)['dead'] is True
    projection.identity = (2, 1)                     # 試合が変わったら捨てる
    assert run(projection, THREE)['budget']['requests'] == 1


def test_same_request_sequence_same_results(flag: Callable[[bool], None], monkeypatch: pytest.MonkeyPatch) -> None:
    """結果は要求の列だけで決まる (journal を流し直しても同じ)。"""
    flag(True)
    monkeypatch.setattr(budget_module, 'FUTURE_CALL_BUDGET', 20)
    sequence = [QUEUE, OTHER_QUEUE, QUEUE, QUEUE, THIRD_QUEUE, OTHER_QUEUE, QUEUE, OTHER_QUEUE]
    outputs = [[run(projection, THREE, queue=q) for q in sequence] for projection in (stub(), stub())]
    assert outputs[0] == outputs[1]


def tied268() -> tuple[list, dict]:
    data = json.loads(FIXTURE.read_text(encoding='utf-8'))
    options = []
    for values in data['values']:
        grid = np.array(data['base'])
        for (row, col), value in zip(data['cells'], values):
            grid[row, col] = value
        options.append(dict(board=grid.tolist()))
    return options, data


def test_tied268_scene_progresses_within_budget(flag: Callable[[bool], None]) -> None:
    """11/20 の配信の第 21 試合 (同点盤面 268 個・全部死亡): 1 要求は予算の中で止め、次の要求で続ける。"""
    flag(True)
    options, data = tied268()
    projection = ExchangeLandingProjection()
    proven = []
    for stamp in (1300., 1300.03):
        value = hidden_proof(projection, dict(score=5760., prefire=True, options=options,
                                              audit=dict(used=False, uses=0)),
                             tuple(data['queue']), data['incoming'], data['hands'], data['elapsed'], stamp)
        used = value['budget']
        assert value['dead'] is False and used['pending'] and value['tied_boards'] == 268
        assert used['future_calls'] <= used['future_call_limit']
        assert all(p['dead'] for p in value['proofs'][:-1]) and value['proofs'][-1]['reason'] == PENDING_REASON
        proven.append(used['proven'])
    assert proven == [5, 11]


@pytest.mark.parametrize('carry', [False, True])
def test_increased_incoming_uses_only_finished_boards(monkeypatch: pytest.MonkeyPatch, carry: bool) -> None:
    monkeypatch.setenv(budget_module.ENV, '1')
    monkeypatch.setenv(budget_module.CARRY_ENV, str(int(carry)))
    monkeypatch.setattr(budget_module, 'FUTURE_CALL_BUDGET', STEPS[0] + 1)
    projection = stub()
    first = run(projection, THREE)
    assert first['budget']['pending'] and first['budget']['proven'] == 1
    more = run(projection, THREE, DEAD_INCOMING + 1)
    assert more['budget']['pending'] and more['budget']['proven'] == (2 if carry else 1)
    assert more['proofs'][0].get('proven_incoming') == (DEAD_INCOMING if carry else None)


def test_carry_rechecks_survivor_and_lower_incoming(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(budget_module.ENV, '1')
    monkeypatch.setenv(budget_module.CARRY_ENV, '1')
    projection = stub()
    boards = [buried(0), buried(1, color=MARK)]
    small, _ = until_final(projection, boards)
    more, _ = until_final(projection, boards, DEAD_INCOMING + 1)
    assert not small['dead'] and not more['dead']
    assert more['proofs'][0]['proven_incoming'] == DEAD_INCOMING
    assert 'proven_incoming' not in more['proofs'][-1]
    assert more['budget']['future_calls'] > 0
    less, _ = until_final(projection, boards, SURVIVE_INCOMING)
    assert not less['dead'] and not less['proofs'][0]['dead']
    assert 'proven_incoming' not in less['proofs'][0]


def test_carry_excludes_other_inputs_and_games(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(budget_module.ENV, '1')
    monkeypatch.setenv(budget_module.CARRY_ENV, '1')
    p = stub()
    boards = [buried(0, rows=7)]
    p.identity = (1,)
    assert run(p, boards)['dead']
    higher = DEAD_INCOMING + 1
    assert 'proven_incoming' not in run(p, boards, higher, OTHER_QUEUE)['proofs'][0]
    assert 'proven_incoming' not in run(p, [buried(1, rows=7)], higher)['proofs'][0]
    p.identity = (2,)
    assert 'proven_incoming' not in run(p, boards, higher)['proofs'][0]


@pytest.mark.parametrize('change', ['hands', 'elapsed', 'limit'])
def test_carry_requires_same_search_conditions(monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    from src.scoring import MARGIN_TIME_START_SEC, MARGIN_TIME_DECAY_INTERVAL_SEC
    monkeypatch.setenv(budget_module.ENV, '1')
    monkeypatch.setenv(budget_module.CARRY_ENV, '1')
    p = stub()
    boards = [buried(0, rows=7)]
    assert run(p, boards)['dead']
    if change == 'limit':
        p.multilanding_node_limit = 1
    later = MARGIN_TIME_START_SEC + MARGIN_TIME_DECAY_INTERVAL_SEC
    result = hidden_proof(p, bound(boards), QUEUE, DEAD_INCOMING + 1,
                          2 if change == 'hands' else 1, later if change == 'elapsed' else 0., 2.)
    assert 'proven_incoming' not in result['proofs'][0]
    if change == 'limit':
        assert not result['dead'] and result['proofs'][0]['reason'] == 'node_limit'


def test_weaker_scene_can_overtake_existing_scene(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(budget_module.ENV, '1')
    monkeypatch.setenv(budget_module.CARRY_ENV, '1')
    monkeypatch.setattr(budget_module, 'FUTURE_CALL_BUDGET', STEPS[0] + 1)
    p = stub()
    higher = DEAD_INCOMING + 1
    assert run(p, THREE, higher)['budget']['proven'] == 1
    lower, _ = until_final(p, THREE)
    assert lower['dead']
    result = run(p, THREE, higher)
    assert result['dead'] and result['budget']['future_calls'] == 0
    assert 'proven_incoming' not in result['proofs'][0]
    assert all(r['proven_incoming'] == DEAD_INCOMING for r in result['proofs'][1:])

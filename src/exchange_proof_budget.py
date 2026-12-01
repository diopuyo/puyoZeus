"""最大打ち返しの全同点盤面の死亡証明を、1 要求ごとの決まった予算で少しずつ進める (既定 OFF の旗)。

旗: 環境変数 PUYO_PROOF_BUDGET (既定値の単一の情報源は production_config.PROOF_BUDGET_DEFAULT)。

- 1 要求 (hidden_proof の 1 回の呼び出し) に使える量は、近未来探索 (楽観火力 = _optimistic_response) の
  呼び出し 50 回と探索ノード 5000 個。時間は使わない。
- 使い切ったら、そこまでの進み (証明が済んだ盤の結果と、途中の盤の探索の状態) を場面ごとに覚え、
  その要求は dead=False・「証明中」(budget.pending=True、最後の証明の reason='proof_pending') で返す。
  次の要求で同じ場面なら続きから進める。全部の盤が死亡と証明できた要求で dead=True。生存する盤が
  1 つ見つかったら、その時点で dead=False と確定する (旗 OFF と同じ)。
- 1 つの盤の証明は prove_multilanding と同じ Search.step を同じ順で呼び、frontier の 1 状態ごとの区切りで
  止める。最後まで進めた結果は旗 OFF の証明と同じ (予算の中で終わる場面は ON/OFF で結果が同じ)。
  ノードは区切りで確かめるので、1 要求のノードは最大 5000 + 1 区切り分。
- 場面の鍵は 同点盤面の集合・受け量・手数・キュー・得点換算レート・盤 1 つのノード上限。NEXT の読み揺れで
  鍵が変わっても元の鍵の進みは捨てず、最近の SCENE_LIMIT 場面を LRU で持つ。覚える証明の結果の総数にも
  上限 (STORED_PROOF_LIMIT) を付け、試合が変わったら全部捨てる。
- 結果は要求の列だけで決まる (時間を使わない)。監督側が journal を流し直しても同じ進みになる。

予算の値 (2026-11-21 PC1 Claude、CPU 8〜11 に固定した実測):
- 11/20 の配信の第 21 試合の同点盤面 268 個 (dbg_g21b の proof_args、要求 2160/2206/2297/2298):
  近未来探索 1 回 平均 6.1〜10.0ms、ノード 1 個 平均 19〜30μs。1 要求に 2166〜7089 回・43218〜850925 ノード
  で 14〜60 秒。盤 1 つの証明は 6〜58 回・117〜11539 ノード。
- 本番の出力 (11/20 の配信) の hidden_proof 135 件で、死亡を確定した最も重い普通の場面は第 26 試合の
  同点 5 個 (45 回・515 ノード)。ここを 1 要求で終える切りのよい値として 50 回にした。
- ノードは 5000 個 (約 0.1〜0.15 秒)。1 要求の証明の部分は 0.3〜0.6 秒 (268 個の入力、記憶なし)。
- 評価だけの流し直し (dbg_g21b の 2543 要求、CPU 4〜7): hidden 証明のある 150 要求で最大 0.97 秒・中央 0.07 秒
  (旗 OFF は最大 64 秒)。第 21 試合の 268 個は、場面の 44 要求目 (t=1304.10) で死亡が出る (OFF は t=1300.0)。
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import os
from typing import Any, NamedTuple

import numpy as np

from src.board import Board, COLOR_UNKNOWN
from src.exchange_event_multilanding import (MAX_LANDINGS, PAIR_SIZE, PROOF_CACHE_SIZE, Optimistic,
                                             Search, SearchCutoff, proof_node_limit)
from src.scoring import compute_effective_rate

ENV = 'PUYO_PROOF_BUDGET'
CARRY_ENV = 'PUYO_PROOF_BUDGET_CARRY'
# 1 要求で使える近未来探索の呼び出し回数 (根拠は冒頭の注記)。
FUTURE_CALL_BUDGET = 50
# 1 要求で使える探索ノード数 (区切りで確かめる。根拠は冒頭の注記)。
NODE_BUDGET = 5000
# 進みを覚えておく場面の数 (NEXT の読み揺れで鍵が行き来しても続きから進めるため)。
SCENE_LIMIT = 8
# 覚えておく証明の結果の総数の上限 (旗 OFF の multi_landing_cache と同じ大きさ)。
STORED_PROOF_LIMIT = PROOF_CACHE_SIZE
PENDING_REASON = 'proof_pending'
# hidden_proof は完走後の盤面を使うので、未観測の自側火力 (credit) は常に 0 (旗 OFF の呼び出しと同じ)。
NO_CREDIT = 0
GRID_DTYPE = Board()._grid.dtype


def enabled() -> bool:
    """旗 ON か。環境変数が無ければ production_config の既定値に従う。"""
    from src.production_config import PROOF_BUDGET_DEFAULT
    return os.environ.get(ENV, str(int(PROOF_BUDGET_DEFAULT))) == '1'


def carry_enabled() -> bool:
    return os.environ.get(CARRY_ENV, '0') == '1'


class SceneKey(NamedTuple):
    digest: str
    count: int
    shape: tuple
    dtype: str
    queue: tuple
    incoming: int
    hands: int
    rate: int
    credit: int
    limit: int


@dataclass
class RequestBudget:
    """1 要求で使える量と、使った量。"""
    future_calls: int
    nodes: int
    used_calls: int = 0
    used_nodes: int = 0

    def can_step(self) -> bool:
        """次の区切り (近未来探索 1 回 + その応手検査) を始めてよいか。"""
        return self.used_calls < self.future_calls and self.used_nodes < self.nodes

    def charge(self, calls: int, nodes: int) -> None:
        """使った量を足す。"""
        self.used_calls += calls
        self.used_nodes += nodes


class CountingResponse:
    """近未来探索の呼び出しを数えるだけの包み (結果は変えない)。"""

    def __init__(self, optimistic: Optimistic) -> None:
        self.optimistic, self.calls = optimistic, 0

    def __call__(self, board: Board, queue: np.ndarray, hands: int, elapsed: float) -> float:
        self.calls += 1
        return self.optimistic(board, queue, hands, elapsed)


def _start_check(board: Board, hands: int) -> dict | None:
    """prove_multilanding の入口の検査と同じ (探索しない結果)。"""
    if np.any(board._grid == COLOR_UNKNOWN):
        return dict(dead=False, reason='unknown_board', rounds=[], nodes=0)
    if hands < 1 or board.is_dead():
        return dict(dead=False, reason='invalid_start', rounds=[], nodes=0)
    return None


class BoardProof:
    """1 つの盤の証明を、frontier の 1 状態の区切りで止めて続けられる形にしたもの。

    prove_multilanding の手番のループと同じ Search.step を同じ順で呼ぶ (count_first・締切りは使わない)。
    """

    def __init__(self, board: Board, queue: tuple, incoming: int, hands: int, elapsed: float,
                 optimistic: Optimistic, limit: int) -> None:
        self.queue, self.hands = queue, hands
        self.counter = CountingResponse(optimistic)
        self.search = Search(self.counter, elapsed, limit)
        self.frontier = [(board.copy(), incoming)]
        self.turn = self.pos = self.consumed = 0
        self.rounds: list = []
        self.detail: list = []
        self.next_states: dict = {}
        self.result = _start_check(board, hands)

    def advance(self, budget: RequestBudget) -> dict | None:
        """予算の続く限り進める。終われば結果、予算切れなら None。"""
        while self.result is None:
            if self.pos >= len(self.frontier):
                self._close_turn()
                continue
            if not budget.can_step():
                return None
            calls, nodes = self.counter.calls, self.search.nodes
            try:
                self._step()
            except SearchCutoff as exc:
                self.result = dict(dead=False, reason=str(exc), rounds=self.rounds, nodes=self.search.nodes)
            budget.charge(self.counter.calls - calls, self.search.nodes - nodes)
        return self.result

    def _turn_hands(self) -> int:
        return self.hands if self.turn == 0 else 1

    def _step(self) -> None:
        """frontier の 1 状態の応手を検査する (prove_multilanding の内側のループ 1 回分)。"""
        current, pending = self.frontier[self.pos]
        remaining_queue = () if self.turn > 0 and self.hands > 1 else self.queue[PAIR_SIZE*self.consumed:]
        survivors, row = self.search.step(current, pending, remaining_queue, self._turn_hands(), NO_CREDIT)
        self.detail.append(row)
        for landed, left in survivors:
            if left <= 0:
                self.result = dict(dead=False, reason='surviving_response',
                                   rounds=self.rounds+[self.detail], nodes=self.search.nodes)
                return
            key = landed._grid.tobytes()
            previous = self.next_states.get(key, (None, left))[1]
            self.next_states[key] = (landed, min(previous, left))
        self.pos += 1

    def _close_turn(self) -> None:
        """手番の終わり。全応手が窒息なら死亡、そうでなければ次の着弾へ。"""
        self.rounds.append(self.detail)
        if not self.next_states:
            self.result = dict(dead=True, reason='all_responses_dead', rounds=self.rounds, nodes=self.search.nodes)
            return
        self.frontier, self.consumed = list(self.next_states.values()), self.consumed + self._turn_hands()
        self.turn, self.pos, self.detail, self.next_states = self.turn + 1, 0, [], {}
        if self.turn >= MAX_LANDINGS:
            self.result = dict(dead=False, reason='landing_limit', rounds=self.rounds, nodes=self.search.nodes)


@dataclass
class SceneProgress:
    """1 つの場面の進み。results は証明が済んだ盤の結果 (options の順)。"""
    results: list = field(default_factory=list)
    current: BoardProof | None = None
    final: bool = False
    requests: int = 0
    calls: int = 0
    nodes: int = 0


@dataclass
class SceneStore:
    """場面ごとの進み (LRU)。試合が変わったら全部捨てる。"""
    scenes: OrderedDict = field(default_factory=OrderedDict)
    game: Any = None

    def get(self, key: SceneKey, game: Any) -> SceneProgress:
        """場面の進みを返す (無ければ作る)。古い場面から上限まで捨てる。"""
        if game != self.game:
            self.scenes.clear()
            self.game = game
        scene = self.scenes.get(key)
        if scene is None:
            scene = self.scenes[key] = SceneProgress()
        self.scenes.move_to_end(key)
        if carry_enabled():
            self.carry(key, scene)
        self.trim(key)
        return scene

    def carry(self, key: SceneKey, scene: SceneProgress) -> None:
        """受け量だけが増えた場面へ、全応手の死亡を証明済みの先頭部分だけを移す。

        端数着弾までに全応手で窒息すれば、それ以上の着弾でも窒息する。
        生きて次の手へ進む枝は必ず上限個数を落としており、増量後も同じ盤で残量だけが増える。
        探索中の盤はこの結論が出ていないので、新しい受け量で初めから調べる。
        """
        if scene.final:
            return
        for saved, donor in self.scenes.items():
            other = SceneKey(*saved)  # 以前の版が保存した通常の tuple も読める。
            if other.incoming >= key.incoming or other._replace(incoming=key.incoming) != key:
                continue
            end = len(donor.results)
            if end and not donor.results[-1]['dead']:
                end -= 1  # 生存・打切りで終わった最後の盤は使えない。
            start = len(scene.results)
            if end > start:
                # rounds の受け量は元の証明のまま。再度の引き継ぎでも出所を残す。
                scene.results.extend(dict(r, proven_incoming=r.get('proven_incoming', other.incoming))
                                     for r in donor.results[start:end])
                scene.current = None

    def trim(self, keep: tuple) -> None:
        """場面の数と、覚えている証明の総数の上限を守る (今の場面は残す)。"""
        def stored() -> int:
            return sum(len(s.results) for s in self.scenes.values())
        while len(self.scenes) > 1 and (len(self.scenes) > SCENE_LIMIT or stored() > STORED_PROOF_LIMIT):
            oldest = next(iter(self.scenes))
            if oldest == keep:
                break
            self.scenes.pop(oldest)


def _store(projection: Any) -> SceneStore:
    """projection ごとの場面の記憶 (旗 OFF の multi_landing_cache とは分ける)。"""
    store = getattr(projection, 'proof_budget_scenes', None)
    if store is None:
        store = SceneStore()
        projection.proof_budget_scenes = store
    return store


def _grid(value: dict) -> np.ndarray:
    return np.asarray(value['board'], dtype=GRID_DTYPE)


def scene_key(projection: Any, grids: list, queue: tuple, incoming: int, hands: int,
              elapsed: float) -> SceneKey:
    """場面の鍵。盤 1 つの証明の入力 (proof_key と同じ要素) を、同点盤面の集合でまとめたもの。"""
    digest = hashlib.blake2b(digest_size=16)
    for grid in grids:
        digest.update(grid.tobytes())
    first = grids[0] if grids else np.zeros(0)
    return SceneKey(digest.hexdigest(), len(grids), first.shape, first.dtype.str, queue, incoming, hands,
            compute_effective_rate(elapsed), NO_CREDIT, proof_node_limit(projection))


def _advance_scene(projection: Any, scene: SceneProgress, grids: list, queue: tuple, incoming: int,
                   hands: int, elapsed: float, budget: RequestBudget) -> None:
    """予算の続く限り、盤を順に証明する。生存する盤が見つかるか全部済めば final。"""
    while not scene.final:
        if scene.current is None:
            if len(scene.results) == len(grids):
                scene.final = True
                break
            board = Board()
            board._grid = grids[len(scene.results)].copy()
            scene.current = BoardProof(board, queue, incoming, hands, elapsed,
                                       projection._optimistic_response, proof_node_limit(projection))
        result = scene.current.advance(budget)
        if result is None:
            break
        scene.results.append(result)
        scene.current = None
        scene.final = not result['dead']


def budgeted_proofs(projection: Any, options: list, queue: tuple, incoming: int, hands: int,
                    elapsed: float) -> tuple[list[dict], dict]:
    """同点盤面の証明を、この要求の予算の分だけ続きから進める。(証明の列, 監査)。"""
    grids = [_grid(value) for value in options]
    key = scene_key(projection, grids, queue, incoming, hands, elapsed)
    identity = getattr(projection, 'identity', None)
    store = _store(projection)
    scene = store.get(key, identity[0] if identity else None)
    budget = RequestBudget(FUTURE_CALL_BUDGET, NODE_BUDGET)
    if not scene.final:
        scene.requests += 1
    _advance_scene(projection, scene, grids, queue, incoming, hands, elapsed, budget)
    store.trim(key)
    scene.calls, scene.nodes = scene.calls + budget.used_calls, scene.nodes + budget.used_nodes
    results = list(scene.results)
    if not scene.final:
        partial = scene.current.search.nodes if scene.current is not None else 0
        results.append(dict(dead=False, reason=PENDING_REASON, rounds=[], nodes=partial))
    return results, dict(budget=dict(pending=not scene.final, proven=len(scene.results),
        requests=scene.requests, future_calls=budget.used_calls, nodes=budget.used_nodes,
        total_future_calls=scene.calls, total_nodes=scene.nodes,
        future_call_limit=FUTURE_CALL_BUDGET, node_limit=NODE_BUDGET))

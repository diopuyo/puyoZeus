"""2 本目の発火から、その発火の組を知った EX の結果が届くまで、表示の勝率を前の値のまま保つ (既定 OFF)。

背景 (<work>/claude_jobs/chain_swing_20261125/RESULT.md の案 1 = H):
  両者が連鎖中の勝率の跳ねで一番多い形は「2 本目の発火のコマで EX の鍵が変わり、EX の列 (ex_*・retR_*・xc_*) が
  全部欠測になる → 約 0.5 秒後 (11/20 の配信の再生で最大 1.0 秒) に新しい鍵の結果が届いて値が入る」。
  モデルは欠測の組み合わせで一度答えを出し、到着で答えを変えるので、表示が行って戻る。

やること (表示だけ。モデルの入力・学習の行づくり・live_24h.jsonl の raw_probability は変えない):
  - 今の行の時刻の EX の鍵が「撃ち合い中で、両側の発火を知っている」(key[2] に None が無い) 組に変わったら待ちに入る。
  - 待ちの間は、推論した値の代わりに直前に表示へ渡した値を返す。
  - その鍵で計算された結果を使った予測が出たら (= RESULT.md の「両側の発火を知った結果の初到着」と同じ意味)
    待ちを終え、以後は推論した値をそのまま返す。
  - 上限 MAX_WAIT_SEC を超えたら、結果が無くても保つのをやめて今の値を出す。
  - 片側だけの連鎖・連鎖でない時 (鍵が両側の発火を知らない)・試合の境目・入力の切り替えでは保たない。

状態はこの wrapper が持つ (観測指標は stateless の決まりの外側)。
"""
from __future__ import annotations

import os
from typing import Any

from src.production_config import LIVE_EX_ARRIVAL_HOLD_DEFAULT

ENV = 'PUYO_LIVE_EX_ARRIVAL_HOLD'
# 保っている間の公開の印 (display.status = hold・理由 calculation_pending)。1 を指定した時だけ付ける。
ENV_MARK = 'PUYO_LIVE_EX_ARRIVAL_HOLD_MARK'
# 待ちの上限 (映像の秒)。根拠: 11/20 の配信の全区間の再生 (次の版の候補) で 2 本目の発火から結果の到着までは
# 中央 0.5 秒・最大 1.0 秒 (発火の組 74 個)。最大 1.0 秒に公開の周期 1 回ぶん (0.5 秒) の余裕を足した。
# 0.7.0 相当では 1 秒超が 3 個 (最大 2.87 秒) あり、その時は上限で解けて今と同じ値が出る。
# 評価の鮮度の門 (live_freshness.EVALUATION_FRESHNESS_SEC = 2.0 秒) より短くしてある。
MAX_WAIT_SEC = 1.5
# EX の鍵 (epoch, 試合, 側ごとの連鎖の番号) の中の、側ごとの連鎖の番号の位置。
FIRE_IDS_INDEX = 2
# B3Display.source のうち、モデルの値をそのまま出している物。
MODEL_SOURCES = frozenset({'static', 'exchange'})


def _flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value == '':
        return default
    if value not in ('0', '1'):
        raise ValueError(f'{name} は 0 か 1 です: {value!r}')
    return value == '1'


def enabled() -> bool:
    return _flag(ENV, LIVE_EX_ARRIVAL_HOLD_DEFAULT)


def mark_enabled() -> bool:
    return _flag(ENV_MARK, False)


def fire_pair(key: dict | None) -> tuple | None:
    """鍵が撃ち合い中で両側の発火を知っていれば、その鍵 (発火の組の名札)。そうでなければ None。"""
    if not key or not key.get('fight'):
        return None
    identity = key_identity(key['key'])
    return None if None in identity[FIRE_IDS_INDEX] else identity


def key_identity(key: Any) -> tuple:
    """鍵を比べられる形 (中の並びも tuple) にそろえる。"""
    return (*key[:FIRE_IDS_INDEX], tuple(key[FIRE_IDS_INDEX]))


def key_at(worker: Any, t: float) -> dict:
    """行の時刻の鍵。行時刻の選び方 (row_time) が有効ならその履歴、無ければ最新の鍵。"""
    history = getattr(worker, 'row_time', None)
    if history is not None:
        return history.key_at(t)
    return getattr(worker, 'key', None) or {}


def result_arrived(worker: Any, pair: tuple | None, used: bool) -> bool:
    """この予測が、発火の組 pair の鍵で計算された結果を使ったか。"""
    source = getattr(worker, 'selected_source', None)
    return bool(used and pair is not None and source is not None and key_identity(source['key']) == pair)


class ExArrivalHold:
    """発火の組ごとの待ちの状態と、直前に表示へ渡した値。"""

    def __init__(self, max_wait_sec: float = MAX_WAIT_SEC) -> None:
        self.max_wait_sec = max_wait_sec
        self.reset()

    def reset(self) -> None:
        """試合の境目・入力の切り替えで呼ぶ。前の試合の値を次の試合へ持ち越さない。"""
        self.shown: float | None = None
        self.pair: tuple | None = None
        self.waiting = False
        self.started_t: float | None = None
        self.pending: float | None = None
        self.reason = 'none'

    @property
    def active(self) -> bool:
        """今、表示が前の値のまま保たれているか。"""
        return self.waiting and self.pending is not None

    def project(self, probability: float, pair: tuple | None, arrived: bool, t: float) -> float:
        """推論した値から表示へ渡す値を決める。t は行の映像の時刻。"""
        if pair != self.pair:
            if pair is not None and not self.waiting:
                self.started_t = t
            self.pair, self.waiting = pair, pair is not None
            self.reason = 'waiting' if self.waiting else 'none'
        if self.waiting and arrived:
            self.waiting, self.reason = False, 'arrived'
        elif self.waiting and t - self.started_t > self.max_wait_sec:
            self.waiting, self.reason = False, 'max_wait'
        hold = self.waiting and self.shown is not None
        self.pending = probability if hold else None
        if not hold:
            self.shown = probability
        return self.shown

    def expire(self, t: float) -> float | None:
        """新しい予測が来ないまま上限を超えたら保ちを解き、出すべき今の値を返す。解かなければ None。"""
        if not self.active or t - self.started_t <= self.max_wait_sec:
            return None
        value, self.pending = self.pending, None
        self.waiting, self.reason, self.shown = False, 'max_wait', value
        return value

    def audit(self) -> dict:
        return dict(active=self.active, reason=self.reason, started_t=self.started_t,
                    shown=self.shown, pair=self.pair)


def create(ama: bool) -> ExArrivalHold | None:
    """旗 ON かつ EX を使う時だけ作る。OFF では None で、配信の計算も記録も今と同じ。"""
    return ExArrivalHold() if ama and enabled() else None


def project_prediction(owner: Any, result: dict, used: bool, probability: float) -> tuple[float, dict]:
    """Live24h.predict の最後で呼ぶ。表示へ渡す値と、予測の記録に足す欄を返す。"""
    hold = getattr(owner, 'arrival_hold', None)
    if hold is None:
        return probability, {}
    t = result['t_sec']
    pair = fire_pair(key_at(owner.worker, t))
    shown = hold.project(probability, pair, result_arrived(owner.worker, pair, used), t)
    return shown, dict(shown_probability=shown, arrival_hold=hold.audit())


def release_expired(owner: Any, display: Any) -> None:
    """毎コマの見直しで呼ぶ。上限を超えた保ちを解き、表示の値を今の値に替える。"""
    hold = getattr(owner, 'arrival_hold', None)
    t = getattr(owner, 'media_t', None)
    if hold is None or t is None:
        return
    value = hold.expire(t)
    if value is None:
        return
    display.probability = value
    owner.revision += 1
    owner.write(dict(kind='arrival_hold_release', t_sec=t, reason='max_wait', shown_probability=value))


def mark(owner: Any, row: dict) -> None:
    """保っている間だけ、公開の行に既存の HOLD の印 (calculation_pending) を付ける。値は変えない。"""
    hold = getattr(owner, 'arrival_hold', None)
    if hold is None or not hold.active or not mark_enabled():
        return
    # 決着・死亡の確定など、モデルの値でない表示には印を付けない。
    if row.get('raw_probability') is None or row.get('source') not in MODEL_SOURCES:
        return
    row['hold'] = True
    # 公開の検査 (R12) は HOLD の始まりが今の入力の時刻より後だと不正にする。行の時刻を超えさせない。
    row['hold_media_sec'] = min(hold.started_t, row.get('t_sec', hold.started_t))

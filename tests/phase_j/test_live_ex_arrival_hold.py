"""2 本目の発火から EX の結果の到着まで表示を保つ旗 (PUYO_LIVE_EX_ARRIVAL_HOLD、既定 OFF) の試験。

確かめること: 旗 OFF で今と同じ出力 / 旗 ON で発火の組の結果の到着まで表示が前の値のまま・到着で新しい値 /
上限で解除 / 片側だけの連鎖では保たない / 試合の境目で状態を消す / 公開の DTO が schema に合う。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.phase_j import live_ex_arrival_hold as hold_module
from src.phase_j.live_24h import LEARNING_COLUMNS, Live24h
from src.phase_j.live_ex_arrival_hold import ENV, ENV_MARK, MAX_WAIT_SEC, ExArrivalHold, fire_pair
from src.phase_j.live_publish import initial_snapshot, result_snapshot
from src.phase_j.snapshot_hub import SnapshotHub
from src.phase_j.validator import validate_snapshot

ASSETS = {name: 'test' for name in ('app_build_id', 'recognition_model_hash',
          'recognition_config_hash', 'prediction_model_hash', 'calibration_hash')}
EPOCH, GAME = 1, 0
MISSING_P = .4          # EX の列が全部欠測の時に偽のモデルが返す値
ONE_SIDE = (7, None)    # 1P だけが連鎖中の鍵
BOTH = (7, 8)           # 両側の発火を知った鍵
BOTH_NEXT = (7, 9)      # 2P が次の連鎖を撃った鍵
STEP_SEC = .1
MARGIN_SEC = .05


class Worker:
    """鍵と、その鍵で計算された結果を試験から差し替えられる偽の EX。"""

    def __init__(self) -> None:
        self.key: dict = {}
        self.source: dict | None = None
        self.selected_source: dict | None = None
        self.serial = 0

    def set(self, ids: tuple, value: float | None, fight: bool = True) -> None:
        identity = (EPOCH, GAME, ids)
        self.key = dict(kind='key', key=identity, fight=fight, epoch=EPOCH)
        self.source = None
        if value is not None:
            self.serial += 1
            self.source = dict(key=identity, serial=self.serial, epoch=EPOCH,
                               extra={name: value for name in LEARNING_COLUMNS})

    def held_available(self, now: float, input_t: float,
                       admitted_at: float | None = None) -> tuple[dict | None, str]:
        self.selected_source = self.source
        if self.source is None:
            return None, 'not_ready_or_stale'
        return dict(epoch=EPOCH, serial=self.source['serial'], extra=self.source['extra']), 'available'

    available = held_available

    def poll(self) -> list:
        return []

    def submit(self, packet: dict, epoch: int, captured_at: float) -> None:
        pass

    def take_events(self) -> list:
        return []

    def close(self) -> None:
        pass


def model() -> SimpleNamespace:
    """EX の先頭の列の値をそのまま返し、欠測なら MISSING_P を返す。"""
    def predict(row: dict) -> float:
        value = row[LEARNING_COLUMNS[0]]
        return MISSING_P if math.isnan(value) else value
    return SimpleNamespace(predict_row=predict)


def owner_of(tmp_path: Path, worker: Worker) -> Live24h:
    owner = Live24h(tmp_path, model(), {}, lambda _: worker, use_ama=True, temperature_enabled=False,
                    counter_fire_shift_enabled=False, midgame_board_layer_enabled=False)
    owner.epoch = EPOCH
    return owner


def result(t: float) -> dict:
    return dict(row={'base_column': 2.}, raw_probability=.05, t_sec=t, frame=int(t * 30), epoch=EPOCH)


def frame(t: float, game: int = GAME) -> dict:
    return dict(game_idx=game, t_sec=t, _ex={})


def public_row(owner: Live24h, probability: float, t: float = 10.2) -> dict:
    """B3 の decorate が作る行の、公開に要る欄だけ。"""
    row = dict(frame=1, t_sec=t, game=0, captured_at=1.0, recognized_at=1.1, evaluated_at=1.2,
               queue_depth=0, raw_probability=probability, probability=probability, advantage=20.0,
               source='exchange', capture_gap=False, digest='sha256:test', hold=False)
    owner.decorate(row)
    return row


def predictions(tmp_path: Path) -> list[dict]:
    lines = (tmp_path / 'live_24h.jsonl').read_text(encoding='utf-8').splitlines()
    return [value for value in map(json.loads, lines) if value['kind'] == 'prediction']


# (鍵の連鎖の番号, その鍵の結果の値 (None = まだ届かない), モデルが出す値)
SCENARIO = (
    (ONE_SIDE, .8, .8),      # 片側だけの連鎖。結果あり
    (BOTH, None, MISSING_P),  # 2 本目の発火のコマ。鍵が変わり EX は全部欠測
    (BOTH, None, MISSING_P),  # まだ届かない
    (BOTH, .3, .3),          # 発火の組の結果が届く
    (BOTH, .35, .35),        # 届いた後は推論のまま
)


def run_scenario(tmp_path: Path, worker: Worker) -> tuple[Live24h, list[float]]:
    owner, shown = owner_of(tmp_path, worker), []
    for index, (ids, value, _) in enumerate(SCENARIO):
        worker.set(ids, value)
        t = 10. + index * STEP_SEC
        owner.update(frame(t), EPOCH, t)
        shown.append(owner.predict(result(t)))
    return owner, shown


def test_default_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv(ENV_MARK, raising=False)
    assert hold_module.enabled() is False
    assert hold_module.mark_enabled() is False
    assert hold_module.create(ama=True) is None


def test_flag_off_keeps_current_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, '0')
    owner, shown = run_scenario(tmp_path, Worker())
    assert owner.arrival_hold is None
    assert shown == [model_p for _, _, model_p in SCENARIO]
    row = public_row(owner, shown[-1])
    assert row['hold'] is False and 'hold_media_sec' not in row
    owner.close()
    for record in predictions(tmp_path):
        assert 'arrival_hold' not in record and 'shown_probability' not in record


def test_flag_on_holds_until_pair_result_arrives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, '1')
    owner, shown = run_scenario(tmp_path, Worker())
    assert shown == [.8, .8, .8, .3, .35]
    assert not owner.arrival_hold.active
    owner.close()
    records = predictions(tmp_path)
    # 記録の raw_probability と入力の列は推論のまま。保ちは別の欄に出る。
    assert [r['raw_probability'] for r in records] == [model_p for _, _, model_p in SCENARIO]
    assert [r['arrival_hold']['active'] for r in records] == [False, True, True, False, False]
    assert [r['arrival_hold']['reason'] for r in records] == ['none', 'waiting', 'waiting', 'arrived', 'arrived']
    assert all(math.isnan(records[1]['learning'][name]) for name in LEARNING_COLUMNS)


def test_one_side_chain_and_no_fight_are_not_held(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, '1')
    worker = Worker()
    owner = owner_of(tmp_path, worker)
    worker.set(ONE_SIDE, .8)
    assert owner.predict(result(10.)) == .8
    worker.set((None, 8), None)                 # 片側だけ・結果待ち
    assert owner.predict(result(10.1)) == MISSING_P
    worker.set((None, None), None, fight=False)  # 連鎖でない
    assert owner.predict(result(10.2)) == MISSING_P
    worker.set(BOTH, None, fight=False)          # 鍵に番号が残っていても撃ち合いの外なら待たない
    assert owner.predict(result(10.3)) == MISSING_P
    assert not owner.arrival_hold.active
    owner.close()


def test_max_wait_releases_on_next_prediction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, '1')
    worker = Worker()
    owner = owner_of(tmp_path, worker)
    worker.set(ONE_SIDE, .8)
    owner.predict(result(10.))
    worker.set(BOTH, None)
    assert owner.predict(result(10.1)) == .8
    assert owner.predict(result(10.1 + MAX_WAIT_SEC - MARGIN_SEC)) == .8       # 上限の手前までは保つ
    assert owner.predict(result(10.1 + MAX_WAIT_SEC + MARGIN_SEC)) == MISSING_P  # 超えたら今の値
    assert owner.arrival_hold.reason == 'max_wait'
    assert owner.predict(result(10.3 + MAX_WAIT_SEC)) == MISSING_P  # 同じ発火の組では保ち直さない
    owner.close()


def test_max_wait_releases_without_new_prediction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, '1')
    monkeypatch.setenv(ENV_MARK, '1')
    worker = Worker()
    owner = owner_of(tmp_path, worker)
    worker.set(ONE_SIDE, .8)
    owner.update(frame(10.), EPOCH, 10.)
    owner.predict(result(10.))
    worker.set(BOTH, None)
    display = SimpleNamespace(probability=owner.predict(result(10.1)), failed=False)
    assert display.probability == .8 and public_row(owner, .8)['hold'] is True
    owner.update(frame(10.1 + MAX_WAIT_SEC - MARGIN_SEC), EPOCH, 0.)
    owner.revalidate(display)
    assert display.probability == .8
    revision = owner.revision
    owner.update(frame(10.1 + MAX_WAIT_SEC + MARGIN_SEC), EPOCH, 0.)
    owner.revalidate(display)
    assert display.probability == MISSING_P and owner.revision == revision + 1
    assert public_row(owner, MISSING_P)['hold'] is False
    owner.close()


def test_third_fire_does_not_extend_total_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    hold = ExArrivalHold()
    pair, later = (EPOCH, GAME, BOTH), (EPOCH, GAME, BOTH_NEXT)
    assert hold.project(.8, None, False, 10.) == .8
    assert hold.project(.4, pair, False, 10.1) == .8
    assert hold.project(.5, later, False, 11.) == .8             # 待ちの途中で発火の組が変わる
    assert hold.project(.5, later, False, 10.2 + MAX_WAIT_SEC) == .5  # 上限は最初の待ちから数える


def test_match_boundary_and_input_switch_clear_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, '1')
    worker = Worker()
    owner = owner_of(tmp_path, worker)
    for boundary in (dict(game=GAME + 1, epoch=EPOCH), dict(game=GAME + 1, epoch=EPOCH + 1)):
        worker.set(ONE_SIDE, .8)
        owner.predict(result(10.))
        worker.set(BOTH, None)
        assert owner.predict(result(10.1)) == .8 and owner.arrival_hold.active
        owner.update(frame(10.2, boundary['game']), boundary['epoch'], 0.)
        assert not owner.arrival_hold.active and owner.arrival_hold.shown is None
        # 前の試合の値が無いので、次の試合の最初の予測は待ちの中でも推論のまま出る。
        assert owner.predict(dict(result(10.2), epoch=boundary['epoch'])) == MISSING_P
        owner.arrival_hold.reset()
        owner.epoch, owner.game = EPOCH, GAME
    owner.close()


def test_fire_pair_reads_both_known_key_only() -> None:
    assert fire_pair({}) is None and fire_pair(None) is None
    assert fire_pair(dict(key=(EPOCH, GAME, ONE_SIDE), fight=True)) is None
    assert fire_pair(dict(key=(EPOCH, GAME, BOTH), fight=False)) is None
    assert fire_pair(dict(key=[EPOCH, GAME, list(BOTH)], fight=True)) == (EPOCH, GAME, BOTH)


@pytest.mark.parametrize('mark', ['1', '0'])
def test_held_row_gives_valid_public_dto(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mark: str) -> None:
    monkeypatch.setenv(ENV, '1')
    monkeypatch.setenv(ENV_MARK, mark)
    worker = Worker()
    owner = owner_of(tmp_path, worker)
    worker.set(ONE_SIDE, .8)
    owner.predict(result(10.))
    worker.set(BOTH, None)
    row = public_row(owner, owner.predict(result(10.1)))
    assert row['hold'] is (mark == '1') and row['probability'] == .8
    initial = initial_snapshot(ASSETS)
    snapshot = result_snapshot(initial, row, 1.5, 2, 1.5 if row['hold'] else None)
    report = validate_snapshot(snapshot)
    assert report.is_valid, report
    assert not SnapshotHub(initial).publish(snapshot).fail_closed
    assert snapshot.evaluations['practical']['p1_win_probability'] == .8
    if mark == '1':
        assert snapshot.display['status'] == 'hold'
        assert snapshot.display['primary_hold_reason'] == 'calculation_pending'
        assert snapshot.display['hold_started_ms'] == int(10.1 * 1000)
    else:
        assert snapshot.display['status'] == 'live'
    # 行の時刻が待ちの始まりより前でも (ありえない順でも) 公開の検査を通る。
    early = result_snapshot(initial, public_row(owner, .8, t=10.), 1.5, 3, 1.5 if row['hold'] else None)
    assert validate_snapshot(early).is_valid
    owner.close()


def test_death_display_is_not_marked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, '1')
    monkeypatch.setenv(ENV_MARK, '1')
    worker = Worker()
    owner = owner_of(tmp_path, worker)
    worker.set(ONE_SIDE, .8)
    owner.predict(result(10.))
    worker.set(BOTH, None)
    owner.predict(result(10.1))
    row = dict(raw_probability=1., source='confirmed_death', hold=False)
    owner.decorate(row)
    assert row['hold'] is False
    owner.close()

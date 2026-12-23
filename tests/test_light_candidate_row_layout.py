"""隠し段の候補の行は、基準の行 (子 process が作った行) と同じ列の組で作る (2026-12-12 PC1)。

0.7.2 の組み立て (段 2e) の実時間で、video_c134_01 の 46.3〜48.4 秒に勝率が約 2 秒消えた
(b3_updates.jsonl の error が KeyError: 'sl_inflight_p1')。勝率のモデル (X2D・C2) は sl_inflight と
正味の予告の列を使う。本体の process は列の仕様 (b3_column_spec) を起動の設定 (PUYO_B3_M3=1) より前に
読み込むので、仕様の表にこれらの列が無い。子 process (AsyncB3) は設定の後に読み込むので、基準の行には列がある。
隠し段の候補ごとの行は本体の process で作り直す (live_light_probability.candidate_row) ため、列が欠けて
候補の推論が全部 KeyError で落ち、候補の平均 (光の直し) は 1 度も動いていなかった。
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src import b3_column_spec
from src.b3_net_ledger import NET_SWITCH_COLUMN
from src.phase_j import live_light_probability as probability
from src.prefire_layer import HAND_INPUT

INFLIGHT = 'sl_inflight_p1'
# 子プロセスが基準の行に付ける候補の文脈2欄と発火前の層の入力は、列の照合から外す。
# 発火前の層は、候補で混ぜた勝率を基準の行 (result['row']) で補正する (live_24h._publish_prediction)。
BASE_ONLY_KEYS = frozenset((probability.CONTEXT, probability.CANDIDATES, HAND_INPUT))
# 候補の連鎖の段ごとの得点 (観測済みの 2 段 + 候補が足す 1 段)
OBSERVED_STEPS = (40, 320)
CANDIDATE_STEPS = (40, 320, 900)
ROW_TIME_SEC = 1.5
ROW_FRAME = 90


def _spec(m3: bool) -> dict[str, object]:
    """m3=True は子 process の仕様 (設定の後に読み込む)、False は本体の process の仕様 (設定の前に読み込む)。"""
    specs = b3_column_spec.build_column_specs(enable_inflight=m3, enable_net_ledger=m3)
    return {c.name: c for c in specs}


def _rows_with_candidate(monkeypatch: pytest.MonkeyPatch) -> tuple[object, dict]:
    """1P が連鎖中で、隠し段の候補が 1 つある状態 (test_live_light_probability と同じ組み方)。"""
    from src.b3_realtime import RealtimeRows
    from src.b3_state import Episode
    from src.b3_timing import TimingTable
    from src.fire_board import ChainForecast, Forecast
    monkeypatch.setenv('PUYO_LIGHT_ROBUST_CELLS', '1')
    rows = RealtimeRows(TimingTable())
    rows.state.t, rows.state.frame, rows.state.av_frame = ROW_TIME_SEC, ROW_FRAME, ROW_TIME_SEC
    side = rows.state.sides[0]
    side.episode = Episode(1., 1., steps=[(1., 4., 40.)])
    side.forecast = ChainForecast()
    board = np.zeros((13, 6), dtype=np.int8)
    side.forecast.fc = Forecast(1., OBSERVED_STEPS[:1], OBSERVED_STEPS, 'refind', board, 1.)
    side._apply_forecast(ROW_TIME_SEC)
    side.episode.update_prediction()
    selected = dict(sides=({'chain_id': 1., 'total': sum(CANDIDATE_STEPS), 'steps': CANDIDATE_STEPS,
                            'final': board.tolist()}, None))
    monkeypatch.setattr(probability, 'scenarios', lambda owners: [selected])
    return rows, selected


def _base_and_derived(monkeypatch: pytest.MonkeyPatch, m3: bool) -> tuple[dict, dict]:
    rows, selected = _rows_with_candidate(monkeypatch)
    monkeypatch.setattr(b3_column_spec, 'SPEC_BY_NAME', _spec(m3))
    base = rows.build()   # 子 process (AsyncB3) の行
    assert (INFLIGHT in base, NET_SWITCH_COLUMN in base) == (m3, m3), '前提: 子 process の仕様どおりの列'
    assert probability.CONTEXT in base, '前提: 候補の文脈が付く'
    monkeypatch.setattr(b3_column_spec, 'SPEC_BY_NAME', _spec(False))   # 本体の process の仕様
    [derived] = probability.prepared_rows(SimpleNamespace(), base, [selected])
    assert derived is not None, '前提: 候補は観測と矛盾しない'
    return base, derived


@pytest.mark.parametrize('m3', [True, False])
def test_candidate_row_has_the_same_columns_as_the_base_row(monkeypatch: pytest.MonkeyPatch, m3: bool) -> None:
    base, derived = _base_and_derived(monkeypatch, m3)
    assert set(derived) == set(base) - BASE_ONLY_KEYS
    assert derived['chain_pred_l_p1'] == len(CANDIDATE_STEPS), '候補の連鎖で作り直している'


def test_candidate_inference_does_not_fail_on_model_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    """モデルの列を名前で引く推論 (RowPredictor と同じ) が、候補の行で落ちずに候補の平均を返す。"""
    base, _ = _base_and_derived(monkeypatch, True)
    model_columns = (INFLIGHT, 'sl_inflight_p2', NET_SWITCH_COLUMN, 'chain_pred_l_p1')

    def infer_single(row: dict, values: dict) -> float:
        for name in model_columns:
            row[name]   # 欠けていれば KeyError (本番の推論と同じ)
        return row['chain_pred_l_p1'] / 10

    owner = SimpleNamespace(infer_single=infer_single)
    scenario = dict(base[probability.CANDIDATES][0], weight=1., retained_mass=1., values={})
    value = probability.weighted_infer(owner, base, {probability.SCENARIOS: [scenario]})
    assert value == pytest.approx(len(CANDIDATE_STEPS) / 10)
    assert owner.light_audit['reason'] == 'posterior_mean'

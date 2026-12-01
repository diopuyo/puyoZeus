"""式の枠の中の状態に旗で欄が足されても、公開の表は schema の欄だけで出続ける (11/25 の OBS の確かめの不具合)。

PUYO_SCORE_ROI_DIGIT_WARMUP=1 で status() に digit_samples が足され、それが display.score_roi_alignment へ
そのまま写って schema 違反 → 公開が fail closed → 配信 worker が例外で止まり、勝率が一度も出なかった。
"""
from __future__ import annotations

import json
import time
from urllib.request import urlopen

import pytest

from src.phase_j.live_publish import LivePublisher, initial_snapshot, result_snapshot
from src.phase_j.snapshot_hub import SnapshotHub
from src.phase_j.validator import validate_snapshot
from src.score_roi_alignment import DIGIT_WARMUP_ENV, ScoreRoiAlignment

ASSETS = {name: 'test' for name in ('app_build_id', 'recognition_model_hash',
          'recognition_config_hash', 'prediction_model_hash', 'calibration_hash')}
SNAPSHOTS_TO_READ = 3
SSE_TIMEOUT_SEC = 3
# docs/schemas/puyo_overlay_snapshot_v1.schema.json の display.score_roi_alignment.<side>
SCHEMA_KEYS = ('ready', 'samples', 'offset')


@pytest.fixture
def digit_status(monkeypatch: pytest.MonkeyPatch) -> dict:
    """旗 ON の本物の status() (digit_samples つき)。"""
    monkeypatch.setenv(DIGIT_WARMUP_ENV, '1')
    status = ScoreRoiAlignment(object()).status()
    assert all('digit_samples' in side for side in status.values())
    return status


def hold_row(alignment: dict, phase: str, now: float) -> dict:
    return dict(frame=10, t_sec=0.3, game=0, captured_at=now, recognized_at=now, evaluated_at=now,
                queue_depth=0, raw_probability=None, hold=True,
                input_calibration=dict(phase=phase, progress=0, epoch=0, score_roi_alignment=alignment))


def test_public_alignment_keeps_only_schema_keys(digit_status: dict) -> None:
    from src.phase_j.live_publish import public_score_roi_alignment
    public = public_score_roi_alignment(digit_status)
    assert set(public) == {'1P', '2P'}
    assert all(tuple(side) == SCHEMA_KEYS for side in public.values())
    assert 'digit_samples' in digit_status['1P']  # 中の状態は変えない


@pytest.mark.parametrize('phase', ['verifying', 'calibrating', 'ready'])
def test_digit_warmup_status_gives_valid_dto(digit_status: dict, phase: str) -> None:
    initial = initial_snapshot(ASSETS)
    now = time.perf_counter()
    snapshot = result_snapshot(initial, hold_row(digit_status, phase, now), now, 2, now)
    report = validate_snapshot(snapshot)
    assert report.is_valid, report
    assert not SnapshotHub(initial).publish(snapshot).fail_closed


def test_publisher_keeps_publishing_with_digit_warmup_status(digit_status: dict) -> None:
    """配信の入口と同じく、入力の較正の通知 (alignment つき) から SSE が出続け、close も失敗しない。"""
    publisher = LivePublisher(ASSETS, '127.0.0.1', 0, evaluation_driven=True)
    publisher.input_pending(dict(phase='verifying', progress=0, epoch=0,
                                 score_roi_alignment=digit_status, at=time.perf_counter()))
    publisher.start()
    try:
        url = 'http://%s:%s/events' % publisher.server.address()
        with urlopen(url, timeout=SSE_TIMEOUT_SEC) as response:
            snapshots = []
            while len(snapshots) < SNAPSHOTS_TO_READ:
                line = response.readline().decode()
                if line.startswith('data: '):
                    snapshots.append(json.loads(line[6:]))
        assert len({s['identity']['stream_seq'] for s in snapshots}) == SNAPSHOTS_TO_READ
        assert all(s['display']['input_status'] == 'verifying' for s in snapshots)
        assert all(tuple(s['display']['score_roi_alignment']['2P']) == SCHEMA_KEYS
                   for s in snapshots)
        assert publisher.error is None
    finally:
        publisher.close()

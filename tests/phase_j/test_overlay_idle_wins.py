"""確定した試合だけを、配信の開始から一度ずつ数える。"""
from pathlib import Path

import pytest

from src.phase_j.distribution_runtime import DistributionRuntime
from src.phase_j.live_publish import LiveStreamState, initial_snapshot, result_snapshot
from tests.phase_j.test_live_publish import ASSETS, row


def test_count_only_confirmed_matches_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('PUYO_LIVE_SESSION_WINS', '1')
    state = LiveStreamState()
    initial = initial_snapshot(ASSETS)
    events = [(1, 1., 'G_fe'), (1, 1., 'confirmed_death'), (1, 1., 'confirmed_death'),
              (2, 0., 'unavoidable_death'), (2, 0., 'confirmed_death'), (1, 1., 'confirmed_death')]
    expected = [None, (1, 0), (1, 0), (1, 0), (1, 1), (1, 1)]
    for revision, ((game, probability, source), counts) in enumerate(zip(events, expected)):
        data = dict(row(source), game=game, probability=probability, raw_probability=probability)
        state.publish(result_snapshot(initial, data, 1.5, revision, None))
        wins = state.latest().get('session_wins')
        assert wins == (dict(zip(('1P', '2P'), counts)) if counts else None)
    assert LiveStreamState().latest() is None


def test_stream_total_survives_worker_restart(tmp_path: Path) -> None:
    runtime = DistributionRuntime(tmp_path)
    for session, count, expected in [('a', 1, 1), ('a', 2, 2), ('a', 1, 2), ('b', 1, 3)]:
        data = dict(identity=dict(session_id=session), session_wins={'1P': count, '2P': 0})
        assert runtime.with_stream_wins(data)['session_wins'] == {'1P': expected, '2P': 0}

def test_unavailable_practical_without_source_does_not_break_publish(monkeypatch: pytest.MonkeyPatch) -> None:
    """評価なしの公開 (source 無し) でも勝ち数の処理で落ちない (11/28 合流後の KeyError の再発防止)。"""
    from src.phase_j.validator import _unavailable_practical
    monkeypatch.setenv('PUYO_LIVE_SESSION_WINS', '1')
    state = LiveStreamState()
    snapshot = initial_snapshot(ASSETS)
    payload = snapshot.to_mapping()
    payload['evaluations'] = dict(payload['evaluations'], practical=_unavailable_practical())
    assert 'source' not in payload['evaluations']['practical']
    state._record_result(payload)
    state.publish(snapshot)
    assert state.latest().get('session_wins') is None


def test_session_wins_off_keeps_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    """旗 OFF では勝ち数を数えず、公開に session_wins を足さない。"""
    from tests.phase_j.test_live_publish import row as make_row
    monkeypatch.delenv('PUYO_LIVE_SESSION_WINS', raising=False)
    state = LiveStreamState()
    initial = initial_snapshot(ASSETS)
    data = dict(make_row('confirmed_death'), game=1, probability=1., raw_probability=1.)
    state.publish(result_snapshot(initial, data, 1.5, 0, None))
    assert 'session_wins' not in state.latest()

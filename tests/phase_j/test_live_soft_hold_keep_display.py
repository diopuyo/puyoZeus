"""試合中の状態を保つ短い保留の間は、表示を「試合待ち」にせず直前の勝率を出したままにする (2026-12-12 PC1)。

0.7.2 の段 2e の実時間で、試合中に連鎖の演出で盤の外枠の 1 辺が落ちると (video_39_01 の 120.1 秒など)、
保留 (live_verify_soft_hold) で状態は保つのに、表示は「試合待ち」になり勝率が 0.7〜3.1 秒消えた。
旗 PUYO_LIVE_SOFT_HOLD_KEEP_DISPLAY (既定 OFF) が ON の時だけ、DeviceSession は状態を保つ画面の保留の通知に
印 (state_kept) を付け、LivePublisher は印のある通知で表示を変えない。期限切れ・入力の異常は従来どおり。
段 2g (12/12) の直し: 状態を保つどの道 (期限内の保留・期限なしの保持・勝ち負けの演出の保持) にも同じ判定で
印を付ける。失敗の種類では選ばない (外枠 1 辺・得点欄だけ・外枠 2 辺と、種類で選ぶ限り漏れが続いた)。
試合の外・終了の検出の固定・入力の異常には付けない。決着 (片側の死亡の確定) を受け取った後の保留は、
LivePublisher が印を使わず従来どおり扱う (段 2g: 決着直後の保留に印が付き「判定中」が出た)。
印は状態を保つ期限 (8 秒) より短い表示の期限 (DISPLAY_KEEP_MAX_SEC) で外す (段 2h: 決着の行が保留の前に届かない試合で、
試合の後に古い勝率と「判定中」が次の試合まで残った)。
"""
from __future__ import annotations

from pathlib import Path
from queue import Queue
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from src import production_config
from src.phase_j import live_verify_split as split
from src.phase_j.live_device_session import DeviceSession
from src.phase_j.live_publish import LivePublisher
from src.phase_j.live_terminal_hold import TERMINAL_DISPLAY_HOLD_SEC
from tests.phase_j.test_display_completion_publish import candidate
from tests.phase_j.test_live_publish import ASSETS, row
from tests.phase_j.test_live_terminal_hold import probability, publish, publisher, terminal
from tests.phase_j.test_live_verify_soft_hold import INPUT, TRANSIENT, at, hold_times, make_session, trace

FLAG = production_config.LIVE_SOFT_HOLD_KEEP_DISPLAY_ENV
SCREEN = 'no_puyo_screen'
LATE = 0.01   # 保留の期限をわずかに過ぎる秒数
HELD_PROGRESS = 99   # 較正済みの保留の進捗 (ColorWarmup.status は ready 以外で 100 にしない)
READY_PROGRESS = 100
LONGEST_MID_MATCH_HOLD_SEC = 2.94   # 12/12 の 36 走行で、試合中に印の付いた保留の最長 (段 2h の video_39_01 120.34 秒)


def _session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep: str, soft: str = '1') -> DeviceSession:
    """試合中の DeviceSession (前置きの通知は捨てる)。"""
    monkeypatch.setenv(FLAG, keep)
    session = make_session(tmp_path, monkeypatch, soft)
    session.update(1, 0., None)
    trace(session)
    return session


def _holds(session: DeviceSession) -> list[dict[str, Any]]:
    return [body for kind, body in trace(session) if kind == 'hold']


def _status(**extra: Any) -> dict[str, Any]:
    """DeviceSession の通知と同じ形 (較正済みの保留の進捗は 99、ready だけ 100)。"""
    status = {'phase': SCREEN, 'progress': HELD_PROGRESS, 'epoch': 0, 'at': time.perf_counter(), **extra}
    if status['phase'] == 'ready':
        status['progress'] = READY_PROGRESS
    return status


def _published(publisher: LivePublisher, subscription: Queue) -> dict[str, Any]:
    publisher._publish(publisher.latest, 0, None)
    return subscription.get_nowait()


def test_release_env_default_follows_the_distribution_flag() -> None:
    expected = str(int(production_config.DISTRIBUTION_LIVE_SOFT_HOLD_KEEP_DISPLAY))
    assert production_config.RELEASE_LIVE_ENV_DEFAULTS[FLAG] == expected


@pytest.mark.parametrize('keep', ['0', '1'])
def test_kept_state_screen_hold_is_marked_only_when_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         keep: str) -> None:
    session = _session(tmp_path, monkeypatch, keep)
    hold_times(session, TRANSIENT)
    [status] = _holds(session)
    assert status['phase'] == SCREEN
    assert status.get('state_kept', False) is (keep == '1')


def test_hold_after_the_deadline_is_not_marked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [0.0]
    session = at(_session(tmp_path, monkeypatch, '1'), clock)
    session.remember_input_diagnostics(TRANSIENT)
    session.hold(SCREEN)
    clock[0] = split.SOFT_HOLD_MAX_SEC + LATE
    session.hold(SCREEN)
    first, *rest = _holds(session)
    assert first.get('state_kept') is True
    assert rest and all('state_kept' not in status for status in rest)
    assert rest[-1]['phase'] == SCREEN


@pytest.mark.parametrize('soft,diagnostics,phase', [
    ('1', INPUT, SCREEN),                      # 入力の異常は状態を捨てる
    ('0', TRANSIENT, SCREEN),                  # soft hold が OFF なら状態を保たない
    ('1', TRANSIENT, 'overlay_feedback'),      # 映り込みの案内は出す
])
def test_other_holds_are_not_marked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                    soft: str, diagnostics: dict, phase: str) -> None:
    session = _session(tmp_path, monkeypatch, '1', soft)
    hold_times(session, diagnostics, phase=phase)
    holds = _holds(session)
    assert holds and all('state_kept' not in status for status in holds)


@pytest.mark.parametrize('completion_driven', [True, False])
def test_marked_hold_keeps_the_last_value_on_screen(completion_driven: bool) -> None:
    publisher = LivePublisher(ASSETS, '127.0.0.1', 0, completion_driven=completion_driven)
    subscription = publisher.state.subscribe()
    publisher.input_pending(_status(phase='ready'))
    publisher.offer(candidate())
    latest, calibration = publisher.latest, publisher.input_calibration
    publisher.input_pending(_status(state_kept=True))
    assert publisher.latest is latest and publisher.input_calibration == calibration
    assert publisher.input_events[-1]['state_kept'] is True
    snapshot = _published(publisher, subscription)
    assert snapshot['evaluations']['practical']['p1_win_probability'] == latest['raw_probability']
    assert snapshot['display'].get('input_status') in (None, 'ready')
    assert snapshot['display'].get('message') != '試合待ち'


@pytest.mark.parametrize('completion_driven', [True, False])
def test_unmarked_hold_after_a_marked_one_still_says_waiting(completion_driven: bool) -> None:
    """保留の期限切れ (印なし) は、印つきの保留の後でも従来どおり勝率を消して「試合待ち」にする。"""
    publisher = LivePublisher(ASSETS, '127.0.0.1', 0, completion_driven=completion_driven)
    subscription = publisher.state.subscribe()
    publisher.input_pending(_status(phase='ready'))
    publisher.offer(candidate())
    latest = publisher.latest
    publisher.input_pending(_status(state_kept=True))
    publisher.input_pending(_status())
    assert publisher.latest is not latest and publisher.latest['raw_probability'] is None
    snapshot = _published(publisher, subscription)
    assert snapshot['display']['input_status'] == SCREEN
    assert snapshot['display']['message'] == '試合待ち'
    assert snapshot['evaluations']['practical']['p1_win_probability'] is None


def _eligible_holds(session: DeviceSession, diagnostics: dict, count: int = 3) -> None:
    """ゲーム画面らしい時の期限なしの保持 (1fd4b1cf) の道で保留する。update が毎コマ偽に戻す印を立て直す。"""
    session._match_end_hold_eligible = True
    hold_times(session, diagnostics, count=count)


@pytest.mark.parametrize('keep', ['0', '1'])
def test_eligible_hold_in_match_is_marked_only_when_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                        keep: str) -> None:
    """段 2g: 外枠 1 辺の失敗で得点が読めると、この道で印なしの「試合待ち」が出ていた。状態は両方とも保つ。"""
    session = _session(tmp_path, monkeypatch, keep)
    base = session.pipe.reset.call_count
    _eligible_holds(session, TRANSIENT)
    holds = _holds(session)
    assert holds and all(status['phase'] == SCREEN for status in holds)
    assert all(status.get('state_kept', False) is (keep == '1') for status in holds)
    assert session.pipe.reset.call_count == base and session.epoch == 0


def _recheck(session: DeviceSession) -> None:
    """同じ試合の画面の再確認で状態を保つ (カットイン・決着直後の盤の崩落で、失敗は入力の異常の側)。"""
    session._same_match_screen_recheck = lambda phase: True


SCORE_ONLY = {split.KIND_KEY: split.KIND_INPUT, 'transport_ready': True,
              split.DETAIL_KEY: {'stage': split.STAGE_SCORE, 'side': '2P', 'failed_edges': None}}
COLLAPSE = {split.KIND_KEY: split.KIND_INPUT, 'transport_ready': True,
            split.DETAIL_KEY: {'stage': split.STAGE_BORDER, 'side': '2P', 'failed_edges': 3}}
TWO_EDGES = {split.KIND_KEY: split.KIND_INPUT, 'transport_ready': True,
             split.DETAIL_KEY: {'stage': split.STAGE_BORDER, 'side': '2P', 'failed_edges': 2}}
BROKEN = dict(SCORE_ONLY, transport_ready=False)


def _result_animation(session: DeviceSession) -> None:
    session._result_animation = SimpleNamespace(keep=lambda owner, phase: True, started=None)


def _result_animation_locked(session: DeviceSession) -> None:
    _result_animation(session)
    session.pipe._match_end_detector = SimpleNamespace(lock_started_t=1.0)


def _locked(session: DeviceSession) -> None:
    session.pipe._last_match_end_locked = True
    session._match_end_hold_eligible = True


def _eligible(session: DeviceSession) -> None:
    session._match_end_hold_eligible = True


@pytest.mark.parametrize('arrange,diagnostics', [
    (_result_animation_locked, TRANSIENT),      # 勝ち負けの演出の保持で、終了の検出が固定した後
    (_locked, TRANSIENT),                       # 終了の検出が固定した後
    (_locked, COLLAPSE),
    (_eligible, BROKEN),                        # 入力そのものの異常
    (_recheck, BROKEN),
])
def test_end_of_match_holds_keep_state_without_the_mark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         arrange: Any, diagnostics: dict) -> None:
    session = _session(tmp_path, monkeypatch, '1')
    base = session.pipe.reset.call_count
    session.remember_input_diagnostics(diagnostics)
    for _ in range(3):
        arrange(session)
        session.hold(SCREEN)
    holds = _holds(session)
    assert holds and all('state_kept' not in status for status in holds)
    assert session.pipe.reset.call_count == base and session.epoch == 0   # 状態は保ったまま


def test_eligible_hold_out_of_match_is_not_marked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(FLAG, '1')
    session = make_session(tmp_path, monkeypatch, '1', match_active=False)
    session.update(1, 0., None)
    trace(session)
    _eligible_holds(session, TRANSIENT)
    holds = _holds(session)
    assert holds and all('state_kept' not in status for status in holds)


def test_display_deadline_applies_to_eligible_holds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """期限なしの保持は保留の期限を進めないので、表示の期限は別に数える。画面の再確認で起点を消す。"""
    clock = [0.0]
    session = _session(tmp_path, monkeypatch, '1')
    session._display_hold = split.SoftHoldTimer(split.DISPLAY_KEEP_MAX_SEC, clock=lambda: clock[0])
    _eligible_holds(session, TRANSIENT, count=1)
    clock[0] = split.DISPLAY_KEEP_MAX_SEC + LATE
    _eligible_holds(session, TRANSIENT, count=1)
    first, late = _holds(session)
    assert first.get('state_kept') is True and 'state_kept' not in late
    session.update(2, 1., None)                 # 画面を再確認した
    trace(session)
    _eligible_holds(session, TRANSIENT, count=1)
    [again] = _holds(session)
    assert again.get('state_kept') is True and session._display_hold.since == clock[0]


def test_display_deadline_is_shorter_than_the_state_hold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """段 2h: 試合中の印つきの保留は最長 2.94 秒、決着の後の保留は 2.3〜6.4 秒。表示の期限は状態の期限 (8 秒) より短い。"""
    session = _session(tmp_path, monkeypatch, '1')
    assert session._display_hold.limit_sec == split.DISPLAY_KEEP_MAX_SEC
    assert LONGEST_MID_MATCH_HOLD_SEC < split.DISPLAY_KEEP_MAX_SEC < split.SOFT_HOLD_MAX_SEC


def test_mark_drops_after_the_display_deadline_while_the_state_is_kept(tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """表示の期限を過ぎた保留は、状態は保ったまま印を外す (公開側は従来どおり「試合待ち」にする)。

    段 2h: video_oiu_znpv2drJb48_01 の 150.85 秒は、決着 (やった!) の後に外枠 1 辺の一時的な失敗で保留が始まり、
    決着の行が届かないまま次の試合 (156.2 秒) まで古い勝率と「評価更新待ち」が残った。
    """
    clock = [0.0]
    session = at(_session(tmp_path, monkeypatch, '1'), clock)
    session._display_hold = split.SoftHoldTimer(split.DISPLAY_KEEP_MAX_SEC, clock=lambda: clock[0])
    base = session.pipe.reset.call_count
    hold_times(session, TRANSIENT, count=1)
    clock[0] = split.DISPLAY_KEEP_MAX_SEC + LATE    # 状態の期限 (8 秒) の内
    hold_times(session, TRANSIENT, count=2)
    first, *late = _holds(session)
    assert first.get('state_kept') is True
    assert late and all('state_kept' not in status and status['phase'] == SCREEN for status in late)
    assert session.pipe.reset.call_count == base and session.epoch == 0   # 状態は保ったまま


@pytest.mark.parametrize('arrange,diagnostics', [
    (_eligible, SCORE_ONLY),                    # 連鎖の光で得点欄だけが読めない (oiu_01 の 130.5 秒など)
    (_recheck, SCORE_ONLY),
    (_result_animation, TRANSIENT),             # 終了の検出の固定前の演出の保持
    (_eligible, TWO_EDGES),                     # 連鎖の演出で外枠 2 辺 (video_39_01 の 122 秒)
    (_recheck, TWO_EDGES),
    (_recheck, INPUT),                          # 種類で選ばない (決着の後は公開側で外す)
    (_recheck, COLLAPSE),
    (_eligible, INPUT),
    (_eligible, COLLAPSE),
    (_eligible, {}),                            # 診断が届かない道 (全コマ基準・30Hz の台 A)
])
def test_mid_match_holds_on_other_paths_are_marked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                   arrange: Any, diagnostics: dict) -> None:
    session = _session(tmp_path, monkeypatch, '1')
    base = session.pipe.reset.call_count
    session.remember_input_diagnostics(diagnostics)
    for _ in range(3):
        arrange(session)
        session.hold(SCREEN)
    holds = _holds(session)
    assert holds and all(status.get('state_kept') is True for status in holds)
    assert session.pipe.reset.call_count == base and session.epoch == 0

OBS = dict(progress=HELD_PROGRESS, epoch=0, device_id='OBS')


def _ready(owner: LivePublisher) -> None:
    owner.input_pending(dict(OBS, phase='ready', progress=READY_PROGRESS, at=1.))


def test_marked_hold_before_the_decision_keeps_the_value_with_the_terminal_hold() -> None:
    owner = publisher()
    _ready(owner)
    publish(owner, row(), 10.)
    latest = owner.latest
    owner.input_pending(dict(OBS, phase=SCREEN, at=10.3, state_kept=True))
    assert owner.latest is latest and owner.input_events[-1]['state_kept'] is True


def test_marked_hold_after_the_decision_is_handled_as_before() -> None:
    """段 2g: 決着の後の保留に印が付くと、決着の表示の期限の後に古い勝率が残り「判定中」になった。"""
    owner = publisher()
    _ready(owner)
    publish(owner, row(), 9.)
    publish(owner, dict(terminal(), frame=2, captured_at=2.), 10.)
    owner.input_pending(dict(OBS, phase=SCREEN, at=10.3, state_kept=True))
    assert owner.latest['raw_probability'] is None and owner.input_calibration['phase'] == SCREEN
    with patch('src.phase_j.live_publish.time.perf_counter', return_value=10.4):
        owner._publish(owner.latest, 0, 10.3)
    assert probability(owner.state.latest()) == 1.   # 決着の表示はその期限まで残る
    with patch('src.phase_j.live_publish.time.perf_counter', return_value=10. + TERMINAL_DISPLAY_HOLD_SEC + 1.):
        owner._publish(owner.latest, 0, 10.3)
    snapshot = owner.state.latest()
    assert probability(snapshot) is None and snapshot['display']['input_status'] == SCREEN


@pytest.mark.parametrize('completion_driven', [True, False])
def test_marked_hold_after_a_decision_row_without_the_terminal_hold(completion_driven: bool) -> None:
    owner = LivePublisher(ASSETS, '127.0.0.1', 0, completion_driven=completion_driven)
    owner.input_pending(_status(phase='ready'))
    decided = terminal()
    owner.offer(dict(candidate(), **{key: decided[key] for key in
                                     ('source', 'probability', 'raw_probability', 'advantage')}))
    owner.input_pending(_status(state_kept=True))
    assert owner.latest['raw_probability'] is None


def test_next_game_rows_rearm_the_mark() -> None:
    """次の試合の行が来れば、前の試合の決着は印を止めない。"""
    owner = publisher()
    _ready(owner)
    publish(owner, terminal(), 10.)
    publish(owner, dict(row(), game=1, captured_at=20.), 20.)
    latest = owner.latest
    owner.input_pending(dict(OBS, phase=SCREEN, at=20.3, state_kept=True))
    assert owner.latest is latest

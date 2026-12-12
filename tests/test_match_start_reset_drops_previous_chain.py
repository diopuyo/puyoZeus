"""試合の始まりの片付け (得点の境目の reset) をしたコマに、前の試合の連鎖を載せない (2026-12-12 PC1)。

0.7.2 の組み立て (段 2d) の 30Hz で、video_39_02 の 84.167 秒に、前の試合の終わり (1P が負けて盤が崩れた
75.733 秒) の 1 連鎖が試合 2 の記録として出た。update() はコマの頭で進行中の連鎖 (_active_chain_Xp) を
ローカルに写し、その後で同じコマの中で reset() する。reset() は属性を消すが写しは残り、そのコマの結果に載っていた。
試合終了の固定 (R37 の「得点 0 → 増加」) で reset が試合中になったコマまで遅れると、そのコマで起きる。
"""

from __future__ import annotations

import pytest

from src.board import Board
from src.chain_detector import CHAIN_MECHANISM_BASELINE, ChainEvent
from src.recognition_pipeline import PipelineResult, RecognitionPipeline
from tests.test_recognition_pipeline import (
    _dummy_frame,
    _empty_board,
    _FakeScoreTrackerSeq,
    _StubImageReader,
    _StubMatchDetector,
    _StubScoreZeroDetector,
)

# 前の試合の最終得点 (video_39_02 の 1 試合目の終わり)
FINAL = (5049, 47575)
ZERO = (0, 0)
# 両者の最初の落下の得点 (どちらも 20 点以下 = 「ほぼ 0」で、得点の境目の候補のまま)
FIRST = (13, 13)
FRAME_DT = 1 / 30
START_SEC = 81.0
# 試合終了 3 コマ → 0 同士 4 コマ → 最初の落下が 2 回続けて読めて開始 → 開始後 3 コマ
SEQ = [FINAL] * 3 + [ZERO] * 4 + [FIRST] * 5
# R37 の開始の確定のコマ。その次のコマで固定が外れ、遅れていた reset が試合中のコマで動く。
CONFIRM_INDEX = 3 + 4 + 1
# 前の試合の終わりに盤の追跡が見つけた 1 連鎖 (負けた側の盤が崩れる演出の取り違え)
STALE_TRIGGER = 75.733


class _ScriptedMatchEnd:
    """試合終了の固定 (match_end_locked) を外から切り替える MatchEndDetector の代わり。"""

    def __init__(self) -> None:
        self.locked = True

    @property
    def lock_started_t(self) -> float | None:
        """固定の間だけ立ち上がりの時刻を持つ (外れたら None。R37 の観測はそれから動く)。"""
        return START_SEC if self.locked else None

    def update(self, frame, time_sec) -> bool:  # noqa: ANN001
        return self.locked

    def is_locked(self, time_sec) -> bool:  # noqa: ANN001
        return self.locked

    def announcement_recent(self, time_sec) -> bool:  # noqa: ANN001
        return False

    def reset(self) -> None:
        self.locked = False


def _stale_event() -> ChainEvent:
    return ChainEvent(STALE_TRIGGER, 75.767, Board(), 1, 4, 40, 40, 0, 0, 0, False, CHAIN_MECHANISM_BASELINE)


def _make_pipe(full_clear: bool = True) -> tuple[RecognitionPipeline, _ScriptedMatchEnd]:
    """配布の構成と同じ並び: 試合終了の固定・R37 の解除・得点の境目の全消去 (厳しい判定)。"""
    end = _ScriptedMatchEnd()
    pipe = RecognitionPipeline(
        image_reader=_StubImageReader(_empty_board(), _empty_board()),  # type: ignore[arg-type]
        match_state_detector=_StubMatchDetector(in_match=False),  # type: ignore[arg-type]
        score_ocr=None,
        chain_tracker_1p=None,
        chain_tracker_2p=None,
        match_end_detector=end,  # type: ignore[arg-type]
        score_zero_detector=_StubScoreZeroDetector(both_zero=False),  # type: ignore[arg-type]
        enable_large_roi_throttle=False,
        enable_match_end_pair=True,
        enable_post_match_lockdown_latch=True,
        enable_lockdown_score_zero_then_move_release=True,
        enable_match_start_full_clear=full_clear,
        enable_score_reset_strict=True,
        enable_result_screen_hardening=True,
    )
    pipe._score_tracker_1p = _FakeScoreTrackerSeq([p[0] for p in SEQ])  # type: ignore[assignment]
    pipe._score_tracker_2p = _FakeScoreTrackerSeq([p[1] for p in SEQ])  # type: ignore[assignment]
    return pipe, end


def _step(pipe: RecognitionPipeline, index: int) -> PipelineResult:
    return pipe.update(index, START_SEC + FRAME_DT * index, _dummy_frame())


def _run_to_release(pipe: RecognitionPipeline, end: _ScriptedMatchEnd) -> list[PipelineResult]:
    """試合終了の固定の立ち上がりを見せてから外し、R37 の開始の確定のコマまで進める。"""
    results = [_step(pipe, i) for i in range(3)]
    end.locked = False
    results += [_step(pipe, i) for i in range(3, CONFIRM_INDEX + 1)]
    return results


def _hold_stale_chain(pipe: RecognitionPipeline) -> None:
    """前の試合の連鎖が、終わりの合図 (NEXT の繰り上がり等) を見ないまま進行中に残っている状態。"""
    pipe._active_chain_1p = _stale_event()
    pipe._chain_until_1p = float("inf")


def test_reset_frame_does_not_publish_previous_match_chain() -> None:
    pipe, end = _make_pipe()
    before = _run_to_release(pipe, end)
    assert not any(r.is_match_active for r in before), "前提: 固定の間は試合外"
    _hold_stale_chain(pipe)
    resets: list[float] = []
    original = pipe._reset_for_score_boundary

    def spy(time_sec: float) -> None:
        resets.append(time_sec)
        original(time_sec)

    pipe._reset_for_score_boundary = spy  # type: ignore[method-assign]
    result = _step(pipe, CONFIRM_INDEX + 1)
    assert resets == [pytest.approx(START_SEC + FRAME_DT * (CONFIRM_INDEX + 1))], "前提: このコマで遅れていた reset が動く"
    assert result.is_match_active, "前提: reset のコマは試合中"
    assert result.p1.chain_event is None
    assert pipe._active_chain_1p is None


def test_without_reset_the_running_chain_is_kept() -> None:
    """reset の無いコマでは、進行中の連鎖をそのまま載せる (直しは reset したコマだけ)。"""
    pipe, end = _make_pipe(full_clear=False)
    _run_to_release(pipe, end)
    _hold_stale_chain(pipe)
    result = _step(pipe, CONFIRM_INDEX + 1)
    assert result.is_match_active
    assert result.p1.chain_event is not None
    assert result.p1.chain_event.trigger_sec == STALE_TRIGGER

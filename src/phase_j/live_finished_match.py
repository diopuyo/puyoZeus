"""終了確認後、画面保留から盤も得点も確認できずに戻った区間を保持する。"""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.b3_score_ledger import DROP_ONLY_MAX_DELTA

if TYPE_CHECKING:
    from src.recognition_pipeline import PipelineResult


class FinishedMatch:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.final_scores: tuple[int | None, int | None] | None = None
        self.screen_lost = False
        self.waiting = False

    def hold(self, phase: str) -> None:
        if phase == 'no_puyo_screen' and self.final_scores is not None:
            self.screen_lost = True

    def observe(self, result: PipelineResult) -> bool:
        scores = result.p1.score, result.p2.score
        if result.match_end_locked and not result.is_match_active:
            if self.final_scores is None:
                self.final_scores = scores
            return self.waiting
        if self.final_scores is None:
            return False
        board_visible = any(side.confirmed_board is not None for side in (result.p1, result.p2))
        opening_scores = scores != self.final_scores and all(
            score is not None and 0 <= score <= DROP_ONLY_MAX_DELTA for score in scores)
        if (result.is_match_active and board_visible) or opening_scores:
            self.reset()
        elif self.screen_lost and not board_visible and None in scores:
            self.waiting = True
        self.screen_lost = False
        return self.waiting

"""消去数・塊・色数・連鎖倍率で表せない式を欠測にする。既定OFF。"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.score_ocr import FormulaReadResult

MIN_GROUP = 4
SCORE_PER_PUYO = 10
MAX_MULTIPLIER = 999
MAX_DISPLAYED_PUYO = 99
COLOR_BONUSES = (0, 0, 3, 6, 12, 24)
EARLY_CHAIN_BONUSES = (0, 0, 8, 16, 32)
CHAIN_INCREMENT = 32
CHAIN_OFFSET = 3
LAST_DISTINCT_STAGE = 35
GROUP_BONUSES = (0, 2, 3, 4, 5, 6, 7)
LARGE_GROUP_BONUS = 10
STAGE_CACHE_SIZE = 8192
# 段の履歴から見て、1 段までの読み落とし (コマ落ち・式の読み落とし) は許す (11/21)。
# 許さないと、読み落とした次の段から後ろが全部「段が合わない」で捨てられ、2 秒後に別の連鎖として数え直されて連鎖が割れる。
MAX_SKIPPED_STAGES = 1


def enabled() -> bool:
    return os.environ.get('PUYO_FORMULA_PLAUSIBILITY', '0') == '1'


def chain_bonus(stage: int) -> int:
    if stage < 1:
        raise ValueError('連鎖の段は1以上')
    if stage < len(EARLY_CHAIN_BONUSES):
        return EARLY_CHAIN_BONUSES[stage]
    return min(MAX_MULTIPLIER, CHAIN_INCREMENT * (stage - CHAIN_OFFSET))


def group_bonus(size: int) -> int:
    if size < MIN_GROUP:
        raise ValueError('消える塊は4個以上')
    index = size - MIN_GROUP
    return GROUP_BONUSES[index] if index < len(GROUP_BONUSES) else LARGE_GROUP_BONUS


@lru_cache(maxsize=MAX_DISPLAYED_PUYO + 1)
def group_partitions(count: int) -> frozenset[tuple[int, int]]:
    """塊の個数と連結ボーナス合計を、消去数の分割から列挙する。"""
    if count == 0:
        return frozenset({(0, 0)})
    result = set()
    for size in range(MIN_GROUP, count + 1):
        for groups, bonus in group_partitions(count - size):
            result.add((groups + 1, bonus + group_bonus(size)))
    return frozenset(result)


@lru_cache(maxsize=MAX_DISPLAYED_PUYO + 1)
def extra_bonuses(count: int) -> frozenset[int]:
    return frozenset(bonus + COLOR_BONUSES[colors]
                     for groups, bonus in group_partitions(count)
                     for colors in range(1, min(groups, len(COLOR_BONUSES) - 1) + 1))


@lru_cache(maxsize=STAGE_CACHE_SIZE)
def possible_stages(left: int, right: int) -> frozenset[int]:
    """段が不明でも、成立する消去の組合せが一つは必要。"""
    count, remainder = divmod(left, SCORE_PER_PUYO)
    if remainder or not MIN_GROUP <= count <= MAX_DISPLAYED_PUYO:
        return frozenset()
    if not 1 <= right <= MAX_MULTIPLIER:
        return frozenset()
    return frozenset(stage for stage in range(1, LAST_DISTINCT_STAGE + 1)
                     if any(min(MAX_MULTIPLIER, max(1, chain_bonus(stage) + bonus)) == right
                            for bonus in extra_bonuses(count)))


def guard(result: FormulaReadResult, stage: int | None = None, skip: int = 0) -> FormulaReadResult:
    """捨てた読みは既存の欠測経路に渡し、前の出力を保持する。skip = 段の後ろへの読み落としの許容数。"""
    if not enabled() or not result.valid:
        return result
    stages = possible_stages(int(result.left), int(result.right))
    allowed = None if stage is None else {min(s, LAST_DISTINCT_STAGE) for s in range(stage, stage + skip + 1)}
    if stages and (allowed is None or allowed & stages):
        return result
    reason = 'formula_stage_implausible' if stages else 'formula_combination_implausible'
    return replace(result, valid=False, left=None, right=None, product=None, reject_reason=reason)


def guard_with_history(result: FormulaReadResult, accum: Any,
                       time_sec: float | None = None) -> FormulaReadResult:
    """1段目から連続して確認した履歴だけを段の根拠にする。途中開始は段不明。"""
    if not enabled() or not result.valid or accum is None or time_sec is None:
        return result
    steps = accum.steps
    last_time = accum.last_valid_t
    if (not steps or last_time is None or accum._placed_after_step
            or time_sec - last_time > accum._session_reset_sec):
        return result
    if (result.right <= steps[-1].right
            and time_sec - last_time >= getattr(accum, '_new_session_min_gap_sec', float('inf'))):
        # 累積器が次の連鎖として扱う間隔では、古い段を強制しない。
        return result
    if possible_stages(steps[0].left, steps[0].right) != frozenset({1}):
        return result
    stage = history_stage(steps)
    if stage is None:
        return result
    repeated = (result.left, result.right) == (steps[-1].left, steps[-1].right)
    if repeated:
        return guard(result, stage=stage)
    return guard(result, stage=stage + 1, skip=MAX_SKIPPED_STAGES)


def history_stage(steps: list) -> int | None:
    """履歴の各段に、1 段までの読み落としを許して最小の段を当てる。当てられなければ None (段不明)。"""
    stage = 0
    for step in steps:
        stages = possible_stages(step.left, step.right)
        stage = next((s for s in range(stage + 1, stage + MAX_SKIPPED_STAGES + 2)
                      if min(s, LAST_DISTINCT_STAGE) in stages), None)
        if stage is None:
            return None
    return stage

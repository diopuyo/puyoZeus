"""掛け算式の倍率から段の番号を出す決まり (連鎖をつなぐ旗の時の連鎖数の下限、2026-11-23) の試験。"""
from src.formula_link_number import implied_link, link_count
from src.score_ocr import FormulaStep


def step(left: int, right: int) -> FormulaStep:
    return FormulaStep(t_sec=0.0, left=left, right=right)


def test_four_to_seven_puyos_give_the_link() -> None:
    assert implied_link(40, 1) == 1
    assert implied_link(40, 8) == 2 and implied_link(40, 32) == 4 and implied_link(40, 256) == 11
    assert implied_link(50, 10) == 2          # 5 個: 連結 2 + 連鎖ボーナス 8
    assert implied_link(50, 2) == 1
    assert implied_link(70, 100) == 6          # 7 個: 連結 4 + 96


def test_ambiguous_or_misread_gives_none() -> None:
    assert implied_link(100, 15) is None       # 10 個は塊が 2 つかもしれない
    assert implied_link(40, 4) is None         # 表に無い倍率 (読み違い)
    assert implied_link(45, 8) is None
    assert implied_link(30, 1) is None


def test_link_count_floors_missed_first_step() -> None:
    """39_01 1P: 1 段目の 40×1 を読み落とし、50×10・40×16・40×32 の 3 段 → 4 連鎖。"""
    assert link_count([step(50, 10), step(40, 16), step(40, 32)]) == 4
    assert link_count([step(40, 64)]) == 5
    assert link_count([step(100, 15), step(80, 40)]) == 2   # 決まらない段だけなら数えた数
    assert link_count([]) == 0


def test_multiple_groups_only_supply_an_unambiguous_link() -> None:
    assert implied_link(100, 15, allow_multiple_groups=True) == 2
    assert implied_link(120, 8, allow_multiple_groups=True) is None
    assert implied_link(90, 7, allow_multiple_groups=True) is None
    assert link_count([step(100, 15)], allow_multiple_groups=True) == 2
    assert link_count([step(100, 15)]) == 1

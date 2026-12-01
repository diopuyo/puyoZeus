"""同じ確定盤からの盤の計算による早出しを二度出さない決まり (W72、連鎖をつなぐ旗の時だけ) を検査する。"""
from types import SimpleNamespace

from src.board import Board
from src.recognition_pipeline import RecognitionPipeline
from src.same_board_refire_guard import SameBoardRefireGuard

YELLOW = 4
ONE_CHAIN = 1
HOLD_BASE, HOLD_STEP = 0.0, 0.3


def board_with_four() -> Board:
    # 3 列目の下 4 段に黄 (消せる 4 つながり = 1 連鎖)
    b = Board()
    for r in (9, 10, 11, 12):
        b.set(r, 2, YELLOW)
    return b


def test_guard_blocks_only_same_board() -> None:
    g = SameBoardRefireGuard()
    b = board_with_four()
    assert not g.blocked('2P', b)
    g.remember('2P', b)
    assert g.blocked('2P', b)
    assert not g.blocked('1P', b)          # 側ごと
    c = b.copy()
    c.set(8, 2, YELLOW)
    assert not g.blocked('2P', c)          # 盤が変われば出してよい
    g.reset()
    assert not g.blocked('2P', b)


def fake_pipeline(guard: SameBoardRefireGuard | None) -> SimpleNamespace:
    started = []
    ns = SimpleNamespace(
        _active_chain_1p=None, _active_chain_2p=None,
        _formula_last_read_1p=None, _formula_last_read_2p=None,
        _formula_accum_1p=None, _formula_accum_2p=None,
        _enable_chain_formula_read_verify=True,
        _resolve_formula_chain_count=lambda before: (ONE_CHAIN, None),
        _fill_pseudo_chain_score=lambda verified: (40, 40, True),
        _chain_hold_base_sec=HOLD_BASE, _chain_hold_per_step_sec=HOLD_STEP,
        _start_chain_estimate=lambda side, pseudo, precomputed_result=None: started.append(pseudo),
        _enable_game_event_chain_exit=False, _chain_max_hold_sec=5.0,
        _last_seen_next_1p=None, _last_seen_next_2p=None,
        _same_board_refire=guard, started=started,
    )
    return ns


def fire(ns: SimpleNamespace, t: float, board: Board) -> None:
    RecognitionPipeline._apply_chain_formula_early_fire(ns, '2P', t, board)
    ns._active_chain_2p = None             # 誤検知の NEXT の動きで active が消えた所を真似る


def test_continuity_does_not_refire_from_same_board() -> None:
    ns = fake_pipeline(SameBoardRefireGuard())
    b = board_with_four()
    for t in (14.23, 15.40, 16.23, 17.07):
        fire(ns, t, b)
    assert len(ns.started) == 1            # 同じ盤からは 1 回だけ
    c = b.copy()
    c.set(8, 0, YELLOW)
    fire(ns, 18.0, c)
    assert len(ns.started) == 2            # 盤が変われば出す


def test_flag_off_keeps_old_behavior() -> None:
    ns = fake_pipeline(None)                # 連鎖をつなぐ旗 OFF では守りが無い
    b = board_with_four()
    for t in (14.23, 15.40, 16.23):
        fire(ns, t, b)
    assert len(ns.started) == 3


def test_formula_read_not_affected() -> None:
    ns = fake_pipeline(SameBoardRefireGuard())
    ns._formula_last_read_2p = SimpleNamespace(valid=True)
    ns._formula_accum_2p = SimpleNamespace(step_count=2, total_power=360)
    b = board_with_four()
    for t in (14.23, 15.40):
        fire(ns, t, b)
    assert len(ns.started) == 2            # 式が実読できた早出しは盤を見ないので止めない
    assert all(p.mechanism == 'formula_read' for p in ns.started)

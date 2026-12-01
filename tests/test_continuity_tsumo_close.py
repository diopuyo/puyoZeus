"""連鎖をつなぐ旗の時、連鎖らしい状態が途切れた後の操作中の組で記録を閉じる決まり (W72 の残り、2026-11-23) の試験。"""
from types import SimpleNamespace

from src.board_state_machine import BoardState
from src.continuity_tsumo_close import QUIET_SEC, TsumoChainClose
from src.recognition_pipeline import RecognitionPipeline


def event(trigger: float) -> SimpleNamespace:
    return SimpleNamespace(trigger_sec=trigger, chain_count=1)


def test_closes_false_record_after_placements() -> None:
    """c134_04 1P の形: STABLE で始まった記録が、組を置く間も閉じない。"""
    close = TsumoChainClose()
    ev = event(50.67)
    assert not close.should_close('1P', BoardState.STABLE, 50.70, ev)
    assert not close.should_close('1P', BoardState.OJAMA_FALL, 50.73, ev)
    assert not close.should_close('1P', BoardState.TSUMO_FALL, 51.10, ev)  # 0.43 秒: まだ閉じない
    assert close.should_close('1P', BoardState.TSUMO_FALL, 51.90, ev)


def test_keeps_real_chain_with_brief_tsumo_after_trigger() -> None:
    """大連鎖の始まり直後の一瞬の TSUMO_FALL では閉じない。"""
    close = TsumoChainClose()
    ev = event(59.67)
    assert not close.should_close('2P', BoardState.CHAIN, 59.67, ev)
    assert not close.should_close('2P', BoardState.TSUMO_FALL, 59.73, ev)
    assert not close.should_close('2P', BoardState.CHAIN, 59.80, ev)


def test_quiet_measured_from_last_chainish_state() -> None:
    close = TsumoChainClose()
    ev = event(10.0)
    close.should_close('2P', BoardState.GRAVITY_SETTLE, 13.0, ev)
    assert not close.should_close('2P', BoardState.TSUMO_FALL, 13.0 + QUIET_SEC - 0.1, ev)
    assert close.should_close('2P', BoardState.TSUMO_FALL, 13.0 + QUIET_SEC, ev)


def test_sides_independent_and_reset() -> None:
    close = TsumoChainClose()
    close.should_close('1P', BoardState.CHAIN, 5.0, event(4.0))
    assert close.should_close('2P', BoardState.TSUMO_FALL, 5.0, event(4.0))
    assert not close.should_close('1P', BoardState.TSUMO_FALL, 5.2, event(4.0))
    close.reset()
    assert close.should_close('1P', BoardState.TSUMO_FALL, 5.2, event(4.0))


def test_no_event_never_closes() -> None:
    assert not TsumoChainClose().should_close('1P', BoardState.TSUMO_FALL, 100.0, None)


def fake_pipeline(closer: TsumoChainClose | None, state: BoardState) -> SimpleNamespace:
    ns = SimpleNamespace(_tsumo_chain_close=closer, _chain_continuity=closer is not None,
                         _sm_1p=SimpleNamespace(context=SimpleNamespace(state=state)),
                         _sm_2p=SimpleNamespace(context=SimpleNamespace(state=BoardState.STABLE)),
                         _active_chain_1p=event(1.0), _active_chain_2p=None,
                         _formula_accum_1p=None, _last_chain_event_for_settle_1p=None)
    ns._stash_and_clear_active_chain = lambda side: RecognitionPipeline._stash_and_clear_active_chain(ns, side)
    return ns


def test_pipeline_clears_active_chain_only_with_flag() -> None:
    on = fake_pipeline(TsumoChainClose(), BoardState.TSUMO_FALL)
    assert RecognitionPipeline._close_chain_on_tsumo(on, '1P', 2.0)
    assert on._active_chain_1p is None and on._last_chain_event_for_settle_1p.trigger_sec == 1.0
    off = fake_pipeline(None, BoardState.TSUMO_FALL)
    assert not RecognitionPipeline._close_chain_on_tsumo(off, '1P', 2.0)
    assert off._active_chain_1p is not None

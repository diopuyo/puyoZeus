"""CNN が続けて同じに読んだ支えのある升の取り込み (PUYO_BOARD_PERSIST_ADOPT、既定 OFF) を検査する。"""
from types import SimpleNamespace

import numpy as np
import pytest

from src import board_persist_adopt as adopt
from src.board import Board
from src.board_state_machine import BoardState, BoardStateMachine, DetectorSignals
from src.chain import ChainSimulator

RED, BLUE, GREEN, YELLOW, PURPLE, OJAMA, UNKNOWN = 1, 2, 3, 4, 5, 9, 10
FRAME = 1.0 / 30.0
K = adopt.PERSIST_FRAMES
LONG_FRAMES = int(round(adopt.LONG_SEC / FRAME))
BASE = {(12, 0): RED, (11, 0): BLUE, (12, 1): GREEN, (12, 3): YELLOW}


def board(cells: dict) -> Board:
    b = Board()
    for (r, c), v in cells.items():
        b.set(r, c, v)
    return b


def make_ctx(cells: dict, state: BoardState = BoardState.STABLE) -> SimpleNamespace:
    return SimpleNamespace(confirmed_board=board(cells), state=state, stable_recovery_counters={})


def feed(ctx: SimpleNamespace, cells: dict, frames: range, slide_at: int | None = None,
         light: bool = False, step: int = 1) -> int:
    total = 0
    for i in frames[::step]:
        sig = SimpleNamespace(cnn_board=board(cells), time_sec=i * FRAME, slide_motion=i == slide_at,
                              effect_gate_window_active=light)
        total += adopt.step(ctx, sig)
    return total


def test_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(adopt.ENV, raising=False)
    assert not adopt.enabled()
    monkeypatch.setenv(adopt.ENV, '1')
    assert adopt.enabled()


@pytest.mark.parametrize('matches_inferred', [True, False])
def test_chain_end_snapshot_needs_repeated_supported_field(monkeypatch: pytest.MonkeyPatch,
                                                            matches_inferred: bool) -> None:
    monkeypatch.setenv(adopt.ENV_SETTLED_CELLS, '1')
    ctx = make_ctx(BASE, BoardState.CHAIN)
    after = board({(12, 0): RED, (12, 1): BLUE})
    sim = ChainSimulator()
    frames = adopt.CHAIN_CONFIRMED_FRAMES if matches_inferred else adopt.PERSIST_FRAMES
    for tick in range(frames + 1):
        sig = DetectorSignals(tick * FRAME, after, True, raw_cnn_board=after)
        adopt.step(ctx, sig)
        actual = adopt.chain_end_snapshot(ctx, sig, ctx.confirmed_board, 'CHAIN',
                                         inferred=after if matches_inferred else None, score=120,
                                         formula_visible=tick == 0, chain_sim=sim)
        if tick < frames:
            assert actual is None
        else:
            assert actual is not None and np.array_equal(actual._grid, after._grid)
    assert np.array_equal(ctx.confirmed_board._grid, board(BASE)._grid)


def test_chain_end_snapshot_rejects_detached_cells_and_pending_erasure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(adopt.ENV_SETTLED_CELLS, '1')
    sim = ChainSimulator()
    for after in (board({(11, 1): GREEN}), board({(12, x): GREEN for x in range(4)})):
        ctx = make_ctx(BASE, BoardState.CHAIN)
        for tick in range(K):
            sig = DetectorSignals(tick * FRAME, after, True, raw_cnn_board=after)
            adopt.step(ctx, sig)
            assert adopt.chain_end_snapshot(ctx, sig, ctx.confirmed_board, 'CHAIN', inferred=after,
                                           score=120, formula_visible=False, chain_sim=sim) is None


def test_split_pair_is_kept_after_contact_during_an_ojama_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(adopt.ENV_SETTLED_CELLS, '1')
    monkeypatch.setenv(adopt.ENV_VISIBLE_EVIDENCE, '1')
    ctx = make_ctx(BASE, BoardState.OJAMA_FALL)
    landed = board(dict(BASE) | {(10, 0): GREEN, (11, 1): BLUE})
    sim = ChainSimulator()
    for tick in range(adopt.CONTACT_CONFIRMED_FRAMES):
        sig = DetectorSignals(tick * FRAME, landed, True, raw_cnn_board=landed)
        adopt.step(ctx, sig)
        published, _ = adopt.settled_contact_snapshot(ctx, sig, ctx.confirmed_board, None, 'OJAMA_FALL',
                                                      inferred=None, score=13, formula_visible=False, chain_sim=sim)
        assert published.get(10, 0) == (GREEN if tick == adopt.CONTACT_CONFIRMED_FRAMES - 1 else 0)
        assert published.get(11, 1) == (BLUE if tick == adopt.CONTACT_CONFIRMED_FRAMES - 1 else 0)
    assert np.array_equal(ctx.confirmed_board._grid, board(BASE)._grid)


def test_brief_color_loss_keeps_only_inferred_confirmed_color(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(adopt.ENV_SETTLED_CELLS, '1')
    monkeypatch.setenv(adopt.ENV_VISIBLE_EVIDENCE, '1')
    ctx = make_ctx(BASE, BoardState.TSUMO_FALL)
    expected = board(BASE)
    sim = ChainSimulator()
    missing = dict(BASE)
    del missing[11, 0]
    for tick in range(adopt.PERSIST_FRAMES):
        read = expected if tick < 2 else board(missing)
        sig = DetectorSignals(tick * FRAME, read, True, raw_cnn_board=read)
        adopt.step(ctx, sig)
        actual, _ = adopt.settled_contact_snapshot(ctx, sig, read, None, 'STABLE', inferred=expected,
                                                  score=13, formula_visible=False, chain_sim=sim)
        if 2 <= tick and (tick - 1) * FRAME <= adopt.COLOR_MISS_SEC:
            assert actual.get(11, 0) == BLUE
    sig = DetectorSignals(adopt.PERSIST_FRAMES * FRAME, read, True, raw_cnn_board=read)
    adopt.step(ctx, sig)
    actual, _ = adopt.settled_contact_snapshot(ctx, sig, read, None, 'STABLE', inferred=expected,
                                              score=13, formula_visible=False, chain_sim=sim)
    assert actual.get(11, 0) == 0


def test_brief_color_loss_does_not_restore_a_read_above_the_light_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(adopt.ENV_SETTLED_CELLS, '1')
    monkeypatch.setenv(adopt.ENV_VISIBLE_EVIDENCE, '1')
    row = max(adopt.LIGHT_ROWS)
    floor = {(y, 2): OJAMA for y in range(row + 1, 13)}
    inferred = board(floor | {(row, 2): BLUE})
    ctx = make_ctx(floor, BoardState.TSUMO_FALL)
    sim = ChainSimulator()
    for tick in range(3):
        raw = inferred if tick < 2 else ctx.confirmed_board
        sig = DetectorSignals(tick * FRAME, raw, True, raw_cnn_board=raw)
        adopt.step(ctx, sig)
        output, _ = adopt.settled_contact_snapshot(ctx, sig, raw, None, 'STABLE', inferred=inferred,
                                                  score=1097, formula_visible=False, chain_sim=sim)
    assert output.get(row, 2) == 0


def test_confirmed_colors_remain_visible_during_fall(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(adopt.ENV_SETTLED_CELLS, '1')
    ctx = make_ctx(BASE)
    repaired = {(10, 0): RED, (11, 1): GREEN}
    raw = board(BASE | repaired | {(7, 3): BLUE})
    for tick in range(adopt.PERSIST_FRAMES):
        sig = SimpleNamespace(cnn_board=raw, raw_cnn_board=raw, slide_motion=False,
                              time_sec=tick * FRAME, effect_gate_window_active=False)
        adopt.step(ctx, sig)
    adopt.carry_settled_colors(ctx, sig, board(BASE | repaired), 'STABLE')
    ctx.state = BoardState.TSUMO_FALL
    sig.time_sec += FRAME
    adopt.step(ctx, sig)
    made = adopt.carry_settled_colors(ctx, sig, ctx.confirmed_board, 'TSUMO_FALL')
    assert made is not None and made.get(10, 0) == RED and made.get(11, 1) == GREEN
    assert made.get(7, 3) == 0 and ctx.confirmed_board.get(10, 0) == 0
    sig.time_sec += FRAME
    adopt.carry_settled_colors(ctx, sig, ctx.confirmed_board, 'CHAIN')
    sig.time_sec += FRAME
    adopt.step(ctx, sig)
    assert adopt.carry_settled_colors(ctx, sig, ctx.confirmed_board, 'TSUMO_FALL') is ctx.confirmed_board


@pytest.mark.parametrize('enabled', [False, True])
def test_visual_agreement_applies_grounded_color_and_removes_ghost(
    monkeypatch: pytest.MonkeyPatch, enabled: bool,
) -> None:
    monkeypatch.setenv(adopt.ENV_SETTLED_CELLS, str(int(enabled)))
    seen = board({**BASE, (10, 0): GREEN, (8, 2): BLUE})
    ctx = make_ctx({**BASE, (8, 1): PURPLE})
    for frame in range(adopt.MIN_OBS):
        signals = DetectorSignals(frame * FRAME, seen, True, raw_cnn_board=seen)
        adopt.step(ctx, signals)
    snapshot = adopt.settled_snapshot(ctx, signals, ctx.confirmed_board)
    assert snapshot is not None
    assert snapshot.get(10, 0) == (GREEN if enabled else 0)
    assert snapshot.get(8, 1) == (0 if enabled else PURPLE)
    assert snapshot.get(8, 2) == 0
    assert ctx.confirmed_board == board({**BASE, (8, 1): PURPLE})


@pytest.mark.parametrize('gap', [0, 1])
def test_landed_pair_requires_consecutive_grounded_reads(
    monkeypatch: pytest.MonkeyPatch, gap: int,
) -> None:
    monkeypatch.setenv(adopt.ENV, '1')
    monkeypatch.setenv(adopt.ENV_SETTLED_CELLS, '1')
    sm = BoardStateMachine(detectors=[])
    sm.context.state = BoardState.TSUMO_FALL
    sm.context.confirmed_board = board(BASE)
    landed = board({**BASE, (11, 1): BLUE, (10, 1): YELLOW})
    for frame in (0, 1 + gap):
        sm.update(frame, DetectorSignals(frame * FRAME, landed, True, raw_cnn_board=landed))
    assert sm.context.state == (BoardState.TSUMO_FALL if gap else BoardState.STABLE)
    assert sm.context.confirmed_board.get(10, 1) == (0 if gap else YELLOW)


def test_ojama_exit_requires_a_settled_visible_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(adopt.ENV, '1')
    monkeypatch.setenv(adopt.ENV_SETTLED_CELLS, '1')
    sm = BoardStateMachine(detectors=[])
    sm.context.state = BoardState.OJAMA_FALL
    sm.context.confirmed_board = board(BASE)
    standing = board({**BASE, (10, 0): OJAMA, (11, 1): OJAMA})
    for frame in range(adopt.PERSIST_FRAMES - 1):
        sm.update(frame, DetectorSignals(frame * FRAME, standing, True, raw_cnn_board=standing))
        assert sm.context.state == BoardState.OJAMA_FALL
    frame = adopt.PERSIST_FRAMES - 1
    sm.update(frame, DetectorSignals(frame * FRAME, standing, True, raw_cnn_board=standing))
    assert sm.context.state == BoardState.STABLE and sm.context.confirmed_board == standing


@pytest.mark.parametrize('chain', [False, True])
def test_landing_with_stale_top_cell_requires_full_empty_run(monkeypatch: pytest.MonkeyPatch,
                                                             chain: bool) -> None:
    for flag in (adopt.ENV, adopt.ENV_SETTLED_CELLS, adopt.ENV_SUPPORTED_LANDING):
        monkeypatch.setenv(flag, '1')
    sm = BoardStateMachine(detectors=[])
    sm.context.state = BoardState.TSUMO_FALL
    tall_column = {(r, 0): RED if r % 2 else BLUE for r in range(3, adopt.ROWS)}
    source = {**tall_column, (1, 4): RED}
    if chain:
        tall_column.update({(3, 0): GREEN, (4, 0): GREEN, (5, 0): GREEN})
        source.update(tall_column)
    sm.context.confirmed_board = board(source)
    landing = board({**tall_column, (1, 0): PURPLE, (2, 0): GREEN})
    for tick in range(K):
        if tick == K - 1:
            assert sm.context.state == BoardState.TSUMO_FALL
        sm.update(tick, DetectorSignals(tick * FRAME, landing, True, raw_cnn_board=landing))
    assert sm.context.state == (BoardState.TSUMO_FALL if chain else BoardState.STABLE)
    assert sm.context.confirmed_board == (board(source) if chain else landing)


@pytest.mark.parametrize('white_eyes', [False, True])
def test_image_proof_updates_only_visible_snapshot(monkeypatch: pytest.MonkeyPatch, white_eyes: bool) -> None:
    for flag in (adopt.ENV_SETTLED_CELLS, adopt.ENV_VISIBLE_EVIDENCE):
        monkeypatch.setenv(flag, '1')
    old = {(1, 5): RED, (12, 0): RED}
    observed = board({(12, 0): BLUE})
    ctx = make_ctx(old)
    patch_size = 20
    width, height = adopt.COLS * patch_size, (adopt.ROWS - 1) * patch_size
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[-patch_size:, :patch_size] = (255, 0, 0)
    if white_eyes:
        frame[-patch_size:-patch_size // 2, :patch_size // 2] = (255, 255, 255)
    region = SimpleNamespace(x=0, y=0, width=width, height=height)
    for tick in range(adopt.VISIBLE_READS):
        signals = DetectorSignals(tick * FRAME, observed, True, raw_cnn_board=observed)
        adopt.step(ctx, signals)
    snapshot = adopt.settled_snapshot(ctx, signals, ctx.confirmed_board, frame, region)
    assert ctx.confirmed_board == board(old)
    assert snapshot.get(1, 5) == 0
    assert snapshot.get(12, 0) == (BLUE if white_eyes else RED)


def test_landed_pair_with_an_erasable_group_follows_existing_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(adopt.ENV, '1')
    monkeypatch.setenv(adopt.ENV_SETTLED_CELLS, '1')
    sm = BoardStateMachine(detectors=[])
    sm.context.state = BoardState.TSUMO_FALL
    initial = {**BASE, (12, 4): PURPLE, (11, 4): PURPLE, (10, 4): PURPLE}
    sm.context.confirmed_board = board(initial)
    landed = board({**initial, (9, 4): PURPLE, (8, 4): BLUE})
    for frame in range(2):
        sm.update(frame, DetectorSignals(frame * FRAME, landed, True, raw_cnn_board=landed))
    assert sm.context.state == BoardState.TSUMO_FALL
    assert sm.context.confirmed_board == board(initial)


@pytest.mark.parametrize('visible', [False, True])
def test_top_row_red_requires_independent_body_evidence(monkeypatch: pytest.MonkeyPatch, visible: bool) -> None:
    import numpy as np

    monkeypatch.setenv(adopt.ENV_SETTLED_CELLS, '1')
    base = {(y, 0): BLUE if y % 2 else GREEN for y in range(2, 13)}
    ctx = make_ctx(base)
    seen = board({**base, (1, 0): RED})
    body = np.zeros_like(seen._grid, dtype=bool)
    body[1, 0] = visible
    for frame in range(adopt.PERSIST_FRAMES):
        signals = DetectorSignals(frame * FRAME, seen, True, raw_cnn_board=seen, red_body=body)
        adopt.step(ctx, signals)
    snapshot = adopt.settled_snapshot(ctx, signals, ctx.confirmed_board)
    assert snapshot is not None and snapshot.get(1, 0) == (RED if visible else 0)
    assert ctx.confirmed_board.get(1, 0) == 0


@pytest.mark.parametrize('keeps_color_order', [False, True])
def test_ojama_exit_checks_color_order_when_accounting_reverted_column(
    monkeypatch: pytest.MonkeyPatch, keeps_color_order: bool,
) -> None:
    monkeypatch.setenv(adopt.ENV, '1')
    monkeypatch.setenv(adopt.ENV_SETTLED_CELLS, '1')
    sm = BoardStateMachine(detectors=[])
    sm.context.state = BoardState.OJAMA_FALL
    filtered = board({**BASE, (10, 0): GREEN})
    sm.context.confirmed_board = filtered.copy()
    raw = board({**BASE, (10, 0): OJAMA, (11, 0): GREEN, (12, 0): BLUE if keeps_color_order else PURPLE})
    for frame in range(adopt.PERSIST_FRAMES):
        sm.update(frame, DetectorSignals(frame * FRAME, filtered, True, raw_cnn_board=raw))
    assert sm.context.state == (BoardState.STABLE if keeps_color_order else BoardState.OJAMA_FALL)
    assert sm.context.confirmed_board == (raw if keeps_color_order else filtered)


def test_placed_pair_enters_after_k_frames_once_next_moved() -> None:
    # video_c121_01 2P 1584〜: 置いた組が確定盤に入らず、状態が STABLE ↔ TSUMO_FALL を 8 コマごとに行き来する
    ctx = make_ctx(BASE)
    seen = {**BASE, (10, 0): GREEN, (11, 1): PURPLE}
    feed(ctx, BASE, range(0, 3))
    for i in range(3, 3 + K):
        ctx.state = BoardState.TSUMO_FALL if (i // 4) % 2 else BoardState.STABLE
        feed(ctx, seen, range(i, i + 1), slide_at=5)
    ctx.state = BoardState.STABLE
    feed(ctx, seen, range(3 + K, 3 + K + 1))
    b = ctx.confirmed_board
    assert (b.get(10, 0), b.get(11, 1)) == (GREEN, PURPLE)


def test_not_before_k_frames() -> None:
    ctx = make_ctx(BASE)
    feed(ctx, BASE, range(0, 3))
    assert feed(ctx, {**BASE, (10, 0): GREEN}, range(3, 3 + K), slide_at=4) == 0
    assert ctx.confirmed_board.get(10, 0) == 0


def test_resting_active_pair_waits_for_next_or_long_hold() -> None:
    # 支えの上で止めている操作中の組: NEXT が動かない間は LONG_SEC まで入れない
    ctx = make_ctx(BASE)
    seen = {**BASE, (10, 0): GREEN}
    feed(ctx, BASE, range(0, 3))
    assert feed(ctx, seen, range(3, 3 + LONG_FRAMES)) == 0
    assert feed(ctx, seen, range(3 + LONG_FRAMES, 3 + LONG_FRAMES + 2)) == 1
    assert ctx.confirmed_board.get(10, 0) == GREEN


def test_floating_pair_is_not_adopted() -> None:
    ctx = make_ctx(BASE)
    seen = {**BASE, (5, 2): RED, (6, 2): BLUE, (9, 1): RED}      # 下が空 = 落下中
    feed(ctx, BASE, range(0, 3))
    assert feed(ctx, seen, range(3, 3 + 2 * LONG_FRAMES), slide_at=6) == 0


def test_light_window_keeps_top_rows_and_hidden_and_death_cell() -> None:
    column = {(r, 2): RED if r % 2 else BLUE for r in range(2, 13)}
    column4 = {(r, 4): GREEN if r % 2 else YELLOW for r in range(3, 13)}
    ctx = make_ctx({**column, **column4})
    seen = {**column, **column4, (1, 2): PURPLE, (0, 2): PURPLE, (2, 4): RED, (1, 4): RED}
    feed(ctx, {**column, **column4}, range(0, 3))
    assert feed(ctx, seen, range(3, 3 + 2 * K), slide_at=4, light=True) == 0     # 光の窓の間は上の 3 段を触らない
    assert feed(ctx, seen, range(3 + 2 * K, 3 + 2 * K + 1)) == 2                 # 窓が閉じれば (2,4)・(1,4) だけ
    b = ctx.confirmed_board
    assert (b.get(1, 2), b.get(0, 2), b.get(2, 4), b.get(1, 4)) == (0, 0, RED, RED)


def test_removal_needs_clear_column_above() -> None:
    cells = {**BASE, (10, 0): GREEN, (9, 0): RED}
    ctx = make_ctx(cells)
    feed(ctx, cells, range(0, 3))
    hidden = {k: v for k, v in cells.items() if k != (10, 0)}     # (10,0) だけ空に見える (上は見えている) = 隠れているだけ
    assert feed(ctx, hidden, range(3, 3 + 2 * K)) == 0
    gone = {k: v for k, v in cells.items() if k not in ((10, 0), (9, 0))}
    assert feed(ctx, gone, range(3 + 2 * K, 3 + 4 * K)) == 2
    assert ctx.confirmed_board.get(10, 0) == 0 and ctx.confirmed_board.get(9, 0) == 0


def test_recolor_and_unknown() -> None:
    ctx = make_ctx(BASE)
    feed(ctx, BASE, range(0, 3))
    assert feed(ctx, {**BASE, (11, 0): UNKNOWN}, range(3, 3 + 2 * K)) == 0
    assert feed(ctx, {**BASE, (11, 0): OJAMA}, range(3 + 2 * K, 3 + 4 * K)) == 1
    assert ctx.confirmed_board.get(11, 0) == OJAMA


def test_confirmed_just_changed_is_not_reverted_by_stale_reading() -> None:
    # おじゃまの勘定で確定盤が先に進んだ直後 (znpv2drJb48_01 2P 4520): 古い読みが続いていても戻さない
    ctx = make_ctx(BASE)
    feed(ctx, BASE, range(0, 3 + 2 * K))
    ctx.confirmed_board.set(11, 0, OJAMA)
    assert feed(ctx, BASE, range(3 + 2 * K, 3 + 3 * K - 1)) == 0
    assert ctx.confirmed_board.get(11, 0) == OJAMA


def test_no_adoption_outside_stable_and_with_too_few_reads() -> None:
    seen = {**BASE, (10, 0): GREEN}
    for state in (BoardState.CHAIN, BoardState.OJAMA_FALL, BoardState.GRAVITY_SETTLE, BoardState.TSUMO_FALL):
        ctx = make_ctx(BASE, state)
        feed(ctx, BASE, range(0, 3))
        assert feed(ctx, seen, range(3, 3 + 2 * LONG_FRAMES), slide_at=5) == 0
    ctx = make_ctx(BASE)
    feed(ctx, BASE, range(0, 3))
    assert feed(ctx, seen, range(3, 3 + 2 * LONG_FRAMES), step=2 * LONG_FRAMES - 1) == 0   # 2 回しか読んでいない
    assert adopt.MIN_OBS > 2


def test_reverted_adoption_is_retried_on_next_stable_frame() -> None:
    # 着地の直後の猶予が確定盤を書き戻す間 (video_39_05_mid 2P 2762〜): 待ちを最初からにせず、戻されなくなったコマで入る
    ctx = make_ctx(BASE)
    seen = {**BASE, (10, 0): GREEN}
    feed(ctx, BASE, range(0, 3))
    feed(ctx, seen, range(3, 3 + K), slide_at=4)
    for i in range(3 + K, 3 + K + 5):
        assert feed(ctx, seen, range(i, i + 1)) == 1
        ctx.confirmed_board.set(10, 0, 0)                      # 後の段が元に戻す
    assert feed(ctx, seen, range(3 + K + 5, 3 + K + 6)) == 1
    assert feed(ctx, seen, range(3 + K + 6, 3 + K + 8)) == 0   # もう戻されないので、そのまま
    assert ctx.confirmed_board.get(10, 0) == GREEN


def test_both_paths_use_the_same_state_machine() -> None:
    # 学習用の読み (collect_boards_lean) も配信 (live_process) も RecognitionPipeline → BoardStateMachine.update を通る
    import inspect
    from pathlib import Path

    import src.board_state_machine as bsm
    import src.recognition_pipeline as rp
    assert rp.BoardStateMachine is bsm.BoardStateMachine
    assert '_persist_adopt.step(self._ctx, signals, self,' in inspect.getsource(bsm.BoardStateMachine.update)
    root = Path(rp.__file__).resolve().parents[1]
    for path in ('scripts/collect_boards_lean.py', 'src/phase_j/live_process.py'):
        assert 'from src.recognition_pipeline import RecognitionPipeline' in (root / path).read_text(encoding='utf-8')
    for path in ('src/board_visible_guard.py', 'src/phase_j/live_bridge.py'):
        assert 'board_persist_adopt' not in (root / path).read_text(encoding='utf-8')


def run_machine(frames: int) -> Board:
    sm = BoardStateMachine()
    seen = {**BASE, (10, 0): GREEN, (11, 1): PURPLE}
    for i in range(frames):
        cells = BASE if i < 10 else seen
        sm.update(i, DetectorSignals(time_sec=i * FRAME, cnn_board=board(cells), is_match_active=True,
                                     slide_motion=i == 12))
    assert sm.context.state == BoardState.STABLE
    return sm.context.confirmed_board


def test_state_machine_flag_off_keeps_today_and_flag_on_adopts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(adopt.ENV, raising=False)
    monkeypatch.setattr(adopt, 'step', lambda *a: pytest.fail('旗 OFF で呼ばれた'))
    off = run_machine(10 + 3 * K)
    assert off == board(BASE)                       # 今の作り: STABLE の間は確定盤に入らない
    monkeypatch.undo()
    monkeypatch.setenv(adopt.ENV, '1')
    assert run_machine(10 + K - 1) == board(BASE)
    assert run_machine(10 + K + 1) == board({**BASE, (10, 0): GREEN, (11, 1): PURPLE})


def test_match_inactive_drops_book(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(adopt.ENV, '1')
    sm = BoardStateMachine()
    for i in range(8):
        sm.update(i, DetectorSignals(time_sec=i * FRAME, cnn_board=board(BASE), is_match_active=True))
    assert hasattr(sm, adopt.ATTR)
    sm.update(8, DetectorSignals(time_sec=8 * FRAME, cnn_board=board(BASE), is_match_active=False))
    assert not hasattr(sm, adopt.ATTR)


def test_counts_survive_frames_without_confirmed_board() -> None:
    # 連鎖中は確定盤が無い・ctx が作り直される (video_39_05_mid 2P 563〜): 戻った時に前と同じ値の升はすぐ直す
    holder = SimpleNamespace()
    wrong = {**BASE, (11, 0): OJAMA}
    ctx = make_ctx(wrong)
    for i in range(0, 3):
        adopt.step(ctx, SimpleNamespace(cnn_board=board(wrong), time_sec=i * FRAME), holder)
    gone = SimpleNamespace(confirmed_board=None, state=BoardState.CHAIN, stable_recovery_counters={})
    for i in range(3, 3 + 2 * K):
        assert adopt.step(gone, SimpleNamespace(cnn_board=board(BASE), time_sec=i * FRAME), holder) == 0
    back = make_ctx(wrong)                                     # 作り直された ctx に、前と同じ (古い) 確定盤が戻る
    assert adopt.step(back, SimpleNamespace(cnn_board=board(BASE), time_sec=(3 + 2 * K) * FRAME), holder) == 1
    assert back.confirmed_board.get(11, 0) == BLUE


def test_support_does_not_wait_for_lower_cells_confirmed_change() -> None:
    # 下の升の確定盤が今動いたばかりでも、CNN の読みが続いていれば支えとして数える
    ctx = make_ctx({**BASE, (10, 0): OJAMA})
    seen = {**BASE, (10, 0): GREEN}
    feed(ctx, seen, range(0, K))
    ctx.confirmed_board.set(11, 0, RED)                        # 後の段が下の升を書き換えた
    assert feed(ctx, seen, range(K, K + 2)) == 1               # (10,0) は待たずに直る ((11,0) は自分の待ちが要る)
    assert ctx.confirmed_board.get(10, 0) == GREEN and ctx.confirmed_board.get(11, 0) == RED

@pytest.mark.parametrize(('flag', 'expected'), [('0', 0), ('1', OJAMA)])
def test_settled_ojama_uses_raw_and_corrected_reads(monkeypatch: pytest.MonkeyPatch,
                                                     flag: str, expected: int) -> None:
    monkeypatch.setenv(adopt.ENV_OJAMA, flag)
    ctx = make_ctx({})
    seen = board({(12, 0): OJAMA})
    for i in range(adopt.MIN_OBS):
        sig = SimpleNamespace(cnn_board=seen, raw_cnn_board=seen, time_sec=i * FRAME)
        adopt.step(ctx, sig)
    assert ctx.confirmed_board.get(12, 0) == expected


def test_settled_ojama_rejects_gaps_disagreement_and_floating_cells(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(adopt.ENV_OJAMA, '1')
    ctx = make_ctx({})
    seen = board({(12, 0): OJAMA, (10, 1): OJAMA, (12, 2): OJAMA})
    raw = board({(12, 0): BLUE, (10, 1): OJAMA, (12, 2): OJAMA})
    for i in (0, 1, 4):
        adopt.step(ctx, SimpleNamespace(cnn_board=seen, raw_cnn_board=raw, time_sec=i * FRAME))
    assert ctx.confirmed_board == board({})
    for i in (5, 6):
        adopt.step(ctx, SimpleNamespace(cnn_board=seen, raw_cnn_board=raw, time_sec=i * FRAME))
    assert ctx.confirmed_board == board({(12, 2): OJAMA})


def test_settled_ojama_accepts_capture_clock_jitter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(adopt.ENV_OJAMA, '1')
    ctx = make_ctx({})
    seen = board({(12, 0): OJAMA})
    for i in range(adopt.MIN_OBS):
        adopt.step(ctx, SimpleNamespace(cnn_board=seen, raw_cnn_board=seen, time_sec=i * FRAME * 1.05))
    assert ctx.confirmed_board == seen


def test_neighboring_raw_ojama_can_outlast_color_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(adopt.ENV_OJAMA, '1')
    filtered = {(12, 0): RED, (12, 1): BLUE, (12, 3): RED}
    raw = board({cell: OJAMA for cell in filtered})
    ctx = make_ctx(filtered)
    for i in range(adopt.PERSIST_FRAMES - 1):
        adopt.step(ctx, SimpleNamespace(cnn_board=board(filtered), raw_cnn_board=raw, time_sec=i * FRAME))
    assert ctx.confirmed_board == board(filtered)
    stamp = (adopt.PERSIST_FRAMES - 1) * FRAME
    adopt.step(ctx, SimpleNamespace(cnn_board=board(filtered), raw_cnn_board=raw, time_sec=stamp))
    assert ctx.confirmed_board == board({(12, 0): OJAMA, (12, 1): OJAMA, (12, 3): RED})


@pytest.mark.parametrize(('flag', 'expected'), [('0', 0), ('1', RED)])
def test_buried_red_waits_for_persistent_read(monkeypatch: pytest.MonkeyPatch, flag: str, expected: int) -> None:
    import numpy as np

    monkeypatch.setenv(adopt.ENV_RED, flag)
    seen = board({(11, 0): BLUE, (10, 1): BLUE})
    red = np.zeros((adopt.ROWS, adopt.COLS), dtype=bool)
    red[12, 0] = red[11, 1] = red[12, 2] = True
    ctx = make_ctx({})
    for index in range(LONG_FRAMES + 1):
        sig = SimpleNamespace(cnn_board=seen, raw_cnn_board=seen, red_body=red, time_sec=index * FRAME)
        adopt.step(ctx, sig)
        if index < K:
            assert ctx.confirmed_board.get(12, 0) == 0
    assert ctx.confirmed_board.get(12, 0) == expected
    assert ctx.confirmed_board.get(11, 1) == 0  # 下は空
    assert ctx.confirmed_board.get(12, 2) == 0  # 上は空


def test_buried_red_requires_both_body_and_eyes() -> None:
    import numpy as np
    from src.board_persist_red import body_mask

    cell = 10
    tile = np.zeros(((adopt.ROWS - 1) * cell, adopt.COLS * cell, 3), dtype=np.uint8)
    tile[-cell:, :2*cell] = (0, 0, 255)
    tile[-cell:, :cell//2] = tile[-cell:, 2*cell:3*cell] = (255, 255, 255)
    hit = body_mask(tile)
    assert hit.sum() == 1 and hit[-1, 0]


@pytest.mark.parametrize(('parent', 'camera', 'expected'), [('1', '0', 0), ('0', '1', 0), ('1', '1', RED)])
def test_reader_checks_original_camera_red(monkeypatch: pytest.MonkeyPatch, parent: str, camera: str,
                                          expected: int) -> None:
    import numpy as np
    from src.image_reader import BoardRegion, ImageReader
    from src.phase_j.live_color_roi import RegionCorrectedImage
    from src.patch_classifier import COLOR_TO_CLASS_INDEX, NUM_CLASSES

    class RedModel:
        def predict_proba_batch(self, patches: list[np.ndarray]) -> np.ndarray:
            result = np.zeros((len(patches), NUM_CLASSES))
            result[:, COLOR_TO_CLASS_INDEX[RED]] = 1.0
            return result

    class Classifier:
        _cnn = RedModel()
        _cnn_override_prob = 0.7

        def classify_batch(self, patches: list[np.ndarray], **kwargs: object) -> list[int]:
            return [0] * len(patches)

        def _ui_mask_flags(self, patches: list[np.ndarray], positions: list[tuple[int, int]]) -> list[bool]:
            return [col == 1 for _, col in positions]

    monkeypatch.setenv(adopt.ENV, parent)
    monkeypatch.setenv('PUYO_BOARD_CAMERA_RED', camera)
    cell = 20
    frame = np.zeros(((adopt.ROWS - 1) * cell, adopt.COLS * cell, 3), np.uint8)
    for row, col in [(12, 0), (12, 1), (11, 2)]:
        tile = frame[(row-1)*cell:row*cell, col*cell:(col+1)*cell]
        tile[:] = (0, 0, 220)
        tile[:, :cell//4] = (235, 235, 235)
    region = BoardRegion(0, 0, frame.shape[1], frame.shape[0])
    reader = ImageReader(classifier=Classifier(), use_ui_mask=False, apply_inference=False)
    result = reader.read_board(RegionCorrectedImage(frame), region)
    assert result.get(12, 0) == expected
    assert result.get(12, 1) == 0 and result.get(11, 2) == 0
    assert reader.read_board(frame, region).get(12, 0) == 0


@pytest.mark.parametrize(('flag','expected'), [('0', BLUE), ('1', RED)])
def test_buried_color_requires_confirmed_piece_above(monkeypatch: pytest.MonkeyPatch, flag: str,
                                                      expected: int) -> None:
    monkeypatch.setenv(adopt.ENV_BURIED_COLOR, flag)
    ctx = make_ctx({(12, 0): BLUE, (11, 0): GREEN, (12, 1): BLUE, (12, 2): BLUE, (11, 2): GREEN})
    seen = board({(12, 0): RED, (11, 0): GREEN, (12, 1): RED, (12, 2): RED, (11, 2): GREEN})
    raw = seen.copy()
    raw.set(12, 2, YELLOW)
    for idx in range(adopt.MIN_OBS):
        adopt.step(ctx, SimpleNamespace(cnn_board=seen, raw_cnn_board=raw, time_sec=idx*FRAME))
        if idx < adopt.MIN_OBS-1:
            assert ctx.confirmed_board.get(12, 0) == BLUE
    assert ctx.confirmed_board.get(12, 0) == expected
    assert ctx.confirmed_board.get(12, 1) == BLUE and ctx.confirmed_board.get(12, 2) == BLUE


@pytest.mark.parametrize(('flag', 'light', 'upper', 'floor'),
                         [('0', False, BLUE, OJAMA), ('1', False, OJAMA, YELLOW),
                          ('1', True, BLUE, YELLOW)])
def test_long_gray_checks_support_time_and_light(monkeypatch: pytest.MonkeyPatch, flag: str,
                                                 light: bool, upper: int, floor: int) -> None:
    monkeypatch.setenv(adopt.ENV_SETTLED_GRAY, flag)
    settled = {(y, x): OJAMA for y in range(1, 13) for x in (1, 2)}
    settled.update({(12, 5): YELLOW, (11, 5): GREEN, (12, 4): YELLOW})
    observed = board(settled)
    filtered = observed.copy()
    filtered.set(3, 1, BLUE)
    filtered.set(1, 2, BLUE)
    confirmed = {**settled, (3, 1): BLUE, (1, 2): BLUE, (12, 5): OJAMA, (12, 4): OJAMA}
    ctx = make_ctx(confirmed)
    for i in range(K):
        adopt.step(ctx, SimpleNamespace(cnn_board=filtered, raw_cnn_board=observed,
                                       time_sec=i*FRAME, effect_gate_window_active=light))
        if i < K - 1:
            assert ctx.confirmed_board.get(3, 1) == BLUE and ctx.confirmed_board.get(12, 5) == OJAMA
    assert ctx.confirmed_board.get(3, 1) == upper and ctx.confirmed_board.get(12, 5) == floor
    assert ctx.confirmed_board.get(1, 2) == BLUE and ctx.confirmed_board.get(12, 4) == OJAMA

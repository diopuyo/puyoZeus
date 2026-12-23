"""CNN が続けて同じに読んだ「支えのある升」を確定盤に取り込む (旗 PUYO_BOARD_PERSIST_ADOPT、既定 OFF)。

11/25 PC1 Claude の盤の正解 (評価セット 26 区間・338 盤): 確定盤の誤り 237 升の 70% は「CNN の読みは正しいのに
確定盤が遅れて直る」(中央 3.0 秒)、18% は 20 秒以内に直らない。仕組み:
  1. 確定盤が変わるのは NON-STABLE → STABLE の遷移の 1 コマの合流 (_merge_diff_only) と着地の確定だけ。
     その 1 コマで読めなかった・守りで弾かれた升は、次の遷移まで入らない。
  2. STABLE の事後復旧 (_apply_stable_recovery_gate) の「空 → 色」は、落下中のぷよの決まり (falling_puyo_integrity)
     で「NEXT が動き、かつ置きの確かめが通ったコマ」に限られ、その 2 つが STABLE で同時に立つことは事実上無い (W70)。
     しかも数えは STABLE を出るたびに捨てられ、STABLE ↔ TSUMO_FALL が 8 コマごとに行き来すると貯まらない。
  3. DriftDetector は 6 升以上が 3 コマ続けて違う時だけ再同期なので、1〜4 升の食い違いは直さない。

直し (状態機械の update の終わりで毎コマ呼ぶ):
  升ごとに「CNN が今の値を読み続けている時間」を数える (状態を問わず数える。読みが変われば 0 から)。
  STABLE のコマで、確定盤と CNN が違う升のうち、次を満たす升だけ確定盤を CNN の値にする。
    - 同じ読みが PERSIST_SEC 秒 (30Hz で 8 コマ) 以上・MIN_OBS 回以上続き、その間 確定盤のその升も動いていない
      (おじゃまの勘定など、確定盤が CNN より先に進んだ直後に古い読みで戻さない)。
    - 色・おじゃまにする升: 下の升が全部「同じ条件で読めている色」(= 支えがある)。操作中の浮いた組は入らない。
      空 → 色は、さらに「読み始めた後に NEXT が動いた」(= 操作中の組ではない) か、LONG_SEC 秒以上続いた時だけ。
      (支えの上で止めたまま回している操作中の組を入れないため。接地から固定までは約 0.5 秒。)
    - 空にする升: その列の上の升も全部、同じ条件で空と読めている (上にぷよが見えるなら、隠れているだけ)。
    - 隠し段 (row 0) と窒息の升 (3 列目の 12 段目) は触らない。
    - 相手の連鎖の光などの窓 (effect_gate_window_active) の間は、上の 3 段 (EFFECT_GATE_TOP_ROWS) を触らない。
  UNKNOWN の読みは使わない。連鎖中・おじゃま落下中・試合外では取り込まない (数えるだけ)。
  取り込んだ升を後の段がすぐ元に戻した時 (着地の直後 5 コマの猶予 = recognition_pipeline の landing grace が、着地の時の
  盤に書き戻す) は、待ちを最初からにせず、次の STABLE のコマでまた取り込む (戻されなくなったコマで入る)。
  こうしないと、STABLE ↔ TSUMO_FALL が 8 コマごとに行き来して毎回「着地」になる形で、8 コマ待ち → 猶予で戻される、を
  繰り返して入らない (video_39_05_mid 2P 2762〜2771 コマで実際に 9 コマ遅れた)。
  数えは状態機械の本体に持たせる (ctx は連鎖中の再同期で作り直され、確定盤も連鎖中は None になる)。確定盤が無いコマは
  CNN の読みだけ数え、確定盤が戻った時に前と同じ値の升は待ちを続ける。こうしないと連鎖・おじゃまの直後に全部の升が
  8 コマ待ちからやり直しになる (video_39_05_mid 2P 563〜571 コマ: 196 コマ読めていた升が STABLE の 9 コマ目まで入らなかった)。
  支え・上が空の条件は CNN の読みが続いていることだけで見る (下の升の確定盤が今動いたかは問わない)。

値の理由: PERSIST_SEC = 8 コマは「設置の反映は 8 コマ以内」(2026-07-25 user) の基準そのまま (正解で選んだ値ではない。
机上の試しでは 6 コマの方が少し良かったが、差は小さく基準に合わせた)。LONG_SEC = 1.0 秒は接地から固定までの約 2 倍。
旗 OFF では何も読まず何も書かない (ctx に属性も足さない)。
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import numpy as np
from src.board import Board, COLOR_RED, COLOR_PURPLE
from src.production_config import (
    BOARD_DROP_LANDING_PAIR_DEFAULT, BOARD_OJAMA_FALL_SETTLE_RT_DEFAULT, LANDING_EVIDENCE_COMMIT_DEFAULT,
)

ENV = 'PUYO_BOARD_PERSIST_ADOPT'
ENV_OJAMA = 'PUYO_BOARD_PERSIST_OJAMA'
ENV_RED = 'PUYO_BOARD_PERSIST_RED'
ENV_BURIED_COLOR = 'PUYO_BOARD_PERSIST_BURIED_COLOR'
ENV_SETTLED_GRAY = 'PUYO_BOARD_PERSIST_SETTLED_GRAY'
ENV_SETTLED_CELLS = 'PUYO_BOARD_PERSIST_SETTLED_CELLS'
ENV_VISIBLE_EVIDENCE = 'PUYO_BOARD_PERSIST_VISIBLE_EVIDENCE'
ENV_SUPPORTED_LANDING = 'PUYO_BOARD_PERSIST_SUPPORTED_LANDING'
ENV_LANDING_EVIDENCE_COMMIT = 'PUYO_LANDING_EVIDENCE_COMMIT'
ENV_DROP_LANDING_PAIR = 'PUYO_BOARD_DROP_LANDING_PAIR'
ENV_OJAMA_FALL_SETTLE_RT = 'PUYO_BOARD_OJAMA_FALL_SETTLE_RT'
ENV_PERSIST_SEC = 'PUYO_BOARD_PERSIST_ADOPT_SEC'     # 試し用の上書き (無ければ PERSIST_SEC)
ENV_LONG_SEC = 'PUYO_BOARD_PERSIST_ADOPT_LONG_SEC'   # 試し用の上書き (無ければ LONG_SEC)
FRAME_SEC = 1.0 / 30.0
# 30Hzの隣のコマと1コマ欠けた場合の中点。キャプチャ時刻の小さな揺れを許す。
OJAMA_MAX_INTERVAL_SEC = 1.5 * FRAME_SEC
DROP_LANDING_MAX_INTERVAL_SEC = 5 * FRAME_SEC
PERSIST_FRAMES = 8                       # 設置の反映は 8 コマ以内 (2026-07-25 user)
CHAIN_CONFIRMED_FRAMES = 4               # 連鎖の推定結果と原画が一致した場合の再読数
CONTACT_CONFIRMED_FRAMES = 7             # 落下扱いのまま残る着地の再読数
COLOR_MISS_SEC = 5 * FRAME_SEC            # 推定盤と一致する既知の色の取りこぼしを保留する長さ
PERSIST_SEC = PERSIST_FRAMES * FRAME_SEC
LONG_SEC = 1.0                           # NEXT の動きを待たずに空 → 色を入れる長さ (接地〜固定 約 0.5 秒の 2 倍)
MIN_OBS = 3                              # コマ落ちの下でも、最低これだけの回数は読む
LANDED_PAIR_CELLS = 2
GRAY_SHIFT_CELLS = 3
VISIBLE_READS = 2
VISIBLE_GRAY_READS = 5
TOP_VISIBLE_ROW = 1
TIME_EPS = 1e-6
ROWS, COLS = 13, 6
BOTTOM_ROW = ROWS - 1
HIDDEN_ROW = 0
DEATH_ROW, DEATH_COL = 1, 2
EMPTY, OJAMA, UNKNOWN = 0, 9, 10
LIGHT_ROWS = (1, 2, 3)                   # EFFECT_GATE_TOP_ROWS と同じ (光が重なる上の 3 段)
ADOPT_STATE = 'STABLE'
ATTR = 'persist_adopt_book'              # 数えの入れ物の属性名 (状態機械の本体、試験では ctx)
NO_BOARD = -1                            # 確定盤が無いコマの控え (どの色とも違う値)
NEVER = -1.0e9
UNDO = 'undo'                            # 直前の取り込み (升・前の値・前の待ち) を控える鍵
SETTLED_PUBLIC = 'settled_public'


def enabled() -> bool:
    return os.environ.get(ENV, '0') == '1'


def _seconds(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, '') or default)
    except ValueError:
        return default


def clear(holder: Any) -> None:
    """試合外で数えを捨てる。"""
    if hasattr(holder, ATTR):
        delattr(holder, ATTR)


def _grid(board: Any) -> np.ndarray:
    return np.asarray(board._grid)       # noqa: SLF001 (Board の中の配列を読むだけ)


def _new_book(cnn: np.ndarray, now: float) -> dict[str, Any]:
    return dict(value=cnn.copy(), since=np.full((ROWS, COLS), now), obs=np.ones((ROWS, COLS), int),
                conf=np.full((ROWS, COLS), NO_BOARD), conf_since=np.full((ROWS, COLS), now), last_slide=NEVER)


def _observe_cnn(book: dict[str, Any], cnn: np.ndarray, now: float, slide: bool) -> None:
    """升ごとの「同じ読みが続いた時間・回数」と NEXT が動いた時刻を進める。"""
    same = cnn == book['value']
    book['since'] = np.where(same, book['since'], now)
    book['obs'] = np.where(same, book['obs'] + 1, 1)
    book['value'] = cnn.copy()
    if slide:
        book['last_slide'] = now


def _observe_conf(book: dict[str, Any], conf: np.ndarray, now: float) -> None:
    """升ごとの「確定盤が動いた時刻」を進める。"""
    undo = book.pop(UNDO, None)
    moved = conf != book['conf']
    since = np.where(moved, now, book['conf_since'])
    if undo is not None:                  # 取り込んだ升が後の段に元へ戻された: 待ちを最初からにしない
        take, old_conf, old_since = undo
        since = np.where(take & moved & (conf == old_conf), old_since, since)
    book['conf_since'] = since
    book['conf'] = conf.copy()


def _read_steady(book: dict[str, Any], now: float, need: float) -> np.ndarray:
    """CNN の同じ読みが need 秒以上・MIN_OBS 回以上続いている升。"""
    return (now - book['since'] >= need - TIME_EPS) & (book['obs'] >= MIN_OBS) & (book['value'] != UNKNOWN)


def _supported(read: np.ndarray, cnn: np.ndarray) -> np.ndarray:
    """その升と下の升が全部「続けて読めている色」の升 (最下段はその升だけ)。"""
    solid = read & (cnn != EMPTY)
    out = np.zeros((ROWS, COLS), bool)
    out[HIDDEN_ROW + 1:BOTTOM_ROW + 1] = np.logical_and.accumulate(
        solid[BOTTOM_ROW:HIDDEN_ROW:-1], axis=0,
    )[::-1]
    return out


def _clear_above(read: np.ndarray, cnn: np.ndarray) -> np.ndarray:
    """その升と、同じ列の上の見える升が全部「続けて空と読めている」升。"""
    vacant = read & (cnn == EMPTY)
    out = np.zeros((ROWS, COLS), bool)
    out[HIDDEN_ROW + 1:] = np.logical_and.accumulate(vacant[HIDDEN_ROW + 1:ROWS], axis=0)
    return out


def _targets(book: dict[str, Any], cnn: np.ndarray, conf: np.ndarray, now: float, light: bool) -> np.ndarray:
    """確定盤を CNN の値に直す升。"""
    need = _seconds(ENV_PERSIST_SEC, PERSIST_SEC)
    read = _read_steady(book, now, need)
    fill = _supported(read, cnn)
    placed = (book['last_slide'] > book['since']) | (now - book['since'] >= _seconds(ENV_LONG_SEC, LONG_SEC) - TIME_EPS)
    fill &= placed | (cnn == OJAMA) | (conf != EMPTY)      # 空 → 色だけ、操作中の組でないことを確かめる
    untouched = now - book['conf_since'] >= need - TIME_EPS  # その間 確定盤のその升も動いていない
    take = (fill | _clear_above(read, cnn)) & untouched & (conf != cnn)
    take[HIDDEN_ROW] = False
    take[DEATH_ROW, DEATH_COL] = False
    if light:
        take[list(LIGHT_ROWS)] = False
    return take


def _settled_ojama(book: dict[str, Any], cnn: np.ndarray, raw: Any, now: float,
                   long_gray: bool = False) -> np.ndarray:
    """生と補正後で3回一致したおじゃま、または8回続く隣接した生のおじゃま。"""
    raw_grid = _grid(raw) if raw is not None else np.full_like(cnn, UNKNOWN)
    last_time = book.get('ojama_time', NEVER)
    if 0 < now - last_time <= OJAMA_MAX_INTERVAL_SEC:
        same = book['ojama_last'] == raw_grid
        raw_count = np.where(same, book['ojama_raw_count'], 0)
        agreed_count = np.where(same, book['ojama_counts'], 0)
    else:
        raw_count = agreed_count = np.zeros_like(cnn)
    raw_count = np.minimum(raw_count + 1, PERSIST_FRAMES)
    count_limit = PERSIST_FRAMES if long_gray else MIN_OBS
    agreed_count = np.where(cnn == raw_grid, np.minimum(agreed_count + 1, count_limit), 0)
    book.update(ojama_time=now, ojama_last=raw_grid.copy(), ojama_counts=agreed_count,
                ojama_raw_count=raw_count)
    valid = raw_grid != UNKNOWN
    agreed = _supported(valid & (agreed_count >= MIN_OBS), raw_grid)
    book['agreed_support'] = agreed
    # 昔の確定色に戻す会計補正がかかっても、床に支えられ隣り合う灰色の持続を確かめる。
    long_support = _supported(valid & (raw_count >= PERSIST_FRAMES), raw_grid)
    settled = long_support & (raw_grid == OJAMA)
    neighbor = np.zeros_like(settled)
    neighbor[1:] |= settled[:-1]
    neighbor[:-1] |= settled[1:]
    neighbor[:, 1:] |= settled[:, :-1]
    neighbor[:, :-1] |= settled[:, 1:]
    if long_gray:
        book['long_agreed'] = long_support & (agreed_count >= PERSIST_FRAMES)
        book['long_raw_support'] = long_support
        book['gray_neighbors'] = settled & neighbor
    take = (agreed & (raw_grid == OJAMA)) | (settled & neighbor & (cnn != OJAMA))
    take[:max(LIGHT_ROWS) + 1] = False
    return take


def _long_gray(book: dict[str, Any], cnn: np.ndarray, conf: np.ndarray, light: bool) -> np.ndarray:
    """8回同じ生盤に支えがある上部の灰色と、確定済みの色の下に残る灰色を直す。"""
    agreed = book['long_agreed']
    above = np.zeros_like(agreed)
    above[1:] = agreed[:-1] & (cnn[:-1] == conf[:-1])
    buried = agreed & above & (conf == OJAMA) & (cnn >= COLOR_RED) & (cnn <= COLOR_PURPLE)
    buried[:max(LIGHT_ROWS) + 1] = False
    if not light:
        rows = list(LIGHT_ROWS)
        buried[rows] = book['gray_neighbors'][rows] & (conf[rows] != OJAMA)
        buried[DEATH_ROW, DEATH_COL] = False
    return buried


def _settled_cells(book: dict[str, Any], cnn: np.ndarray, conf: np.ndarray, light: bool,
                   red_body: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """落ち着いた盤で生と補正後の一致、床の支え、列の上の空きを確認する。"""
    read = book['ojama_counts'] >= MIN_OBS
    fill = book['agreed_support'] & (conf == EMPTY) & (cnn <= COLOR_PURPLE)
    clear = _clear_above(read, cnn) & (conf != EMPTY)
    long_read = (book['ojama_counts'] >= PERSIST_FRAMES) & (cnn != UNKNOWN)
    long_support = _supported(long_read, cnn)
    colors = long_support & (conf > EMPTY) & (cnn != conf)
    raw = book['ojama_last']
    gray = (book['long_raw_support'] & (raw == OJAMA) & (cnn != OJAMA) & (conf != OJAMA))
    take = fill | clear | colors | gray
    protected = max(LIGHT_ROWS) if light else TOP_VISIBLE_ROW
    take[:protected + 1] = False
    gray[:protected + 1] = False
    if not light and red_body is not None:
        row = TOP_VISIBLE_ROW
        take[row] = (conf[row] == EMPTY) & (cnn[row] == COLOR_RED) & long_support[row] & red_body[row]
        take[DEATH_ROW, DEATH_COL] = False
    return take, gray


def _visible_recovery(book: dict[str, Any], cnn: np.ndarray, conf: np.ndarray,
                      frame: np.ndarray | None, region: Any) -> np.ndarray:
    """公開時だけ、連続した読みと原画が一致した升を選ぶ。"""
    raw = book['ojama_last']
    agreed = book['ojama_counts'] >= VISIBLE_READS
    anchor = (raw == cnn) & (raw == conf)
    changed = raw != conf
    known_raw = raw != UNKNOWN
    supported = _supported((agreed | anchor) & known_raw, raw)
    # 色の置換は、元の確定盤で床まで詰まっているかも根拠にできる。
    known_color = (conf >= COLOR_RED) & (conf <= COLOR_PURPLE)
    colored = ((raw >= COLOR_RED) & (raw <= COLOR_PURPLE) & changed & agreed
               & (supported | (known_color & _supported(conf != UNKNOWN, conf))))
    blank = _clear_above(agreed, raw) & changed
    raw_steady = book['ojama_raw_count'] >= VISIBLE_GRAY_READS
    gray = (raw == OJAMA) & changed & raw_steady & _supported((raw_steady | anchor) & known_raw, raw)
    for mask in (colored, blank, gray):
        mask[HIDDEN_ROW] = False
        mask[DEATH_ROW, DEATH_COL] = False
    eligible = colored | blank | gray
    if not eligible.any():
        return eligible
    from src.board_persist_visible import color_areas, corroborated_areas

    areas = color_areas(frame, region)
    return corroborated_areas(areas, raw, colored, blank, gray) if areas is not None else np.zeros_like(eligible)


def settled_snapshot(holder: Any, signals: Any, board: Board | None,
                     frame: np.ndarray | None = None, region: Any = None) -> Board | None:
    """確定盤に連続した観測を反映し、次の入力を読む状態には書き戻さない。"""
    if board is None or os.environ.get(ENV_SETTLED_CELLS) != '1':
        return board
    book = getattr(holder, ATTR, None)
    if book is None or book.get('ojama_time') != float(signals.time_sec):
        return board
    cnn = _grid(signals.cnn_board)
    conf = _grid(board)
    take, gray = _settled_cells(book, cnn, conf, signals.effect_gate_window_active, signals.red_body)
    values = None
    if os.environ.get(ENV_VISIBLE_EVIDENCE) == '1':
        proven = _visible_recovery(book, cnn, conf, frame, region)
        if proven.any():
            take |= proven
            values = np.where(proven, book['ojama_last'], np.where(gray, OJAMA, cnn))
    if not take.any():
        return board
    values = np.where(gray, OJAMA, cnn) if values is None else values
    output = board.copy()
    for y, x in np.argwhere(take):
        output.set(int(y), int(x), int(values[y, x]))
    return output


def settled_snapshots(holder: Any, signals: Any, published: Board | None, evaluation: Board | None,
                      frame: np.ndarray, region: Any) -> tuple[Board | None, Board | None]:
    """公開と評価の元が同じ盤なら判定を共有し、更新した盤は各経路に独立して渡す。"""
    current = settled_snapshot(holder, signals, published, frame, region)
    if evaluation is not published:
        return current, settled_snapshot(holder, signals, evaluation, frame, region)
    return current, current.copy() if current is not None and current is not published else current


def landing_entry_enabled() -> bool:
    return os.environ.get(ENV_LANDING_EVIDENCE_COMMIT, str(int(LANDING_EVIDENCE_COMMIT_DEFAULT))) == '1'


def landing_entry_evidence(internal: Board | None, published: Board | None, raw: Board | None,
                           cnn: Board | None) -> np.ndarray | None:
    """画面と公開盤にある、床に支えられた未確定の色を次のコマ用に控える。"""
    if internal is None or published is None or raw is None or cnn is None or internal is published:
        return None
    seen = _grid(raw)
    solid = (seen == _grid(cnn)) & (seen == _grid(published)) & (seen != UNKNOWN)
    take = (_grid(internal) == EMPTY) & (seen >= COLOR_RED) & (seen <= COLOR_PURPLE) & _supported(solid, seen)
    take[DEATH_ROW, DEATH_COL] = False
    return np.where(take, seen, EMPTY) if take.any() else None


def landing_entry_snapshot(published: Board | None, evidence: np.ndarray | None, raw: Board | None,
                           cnn: Board | None) -> Board | None:
    """連鎖入りのコマでも同じ色が読める升を、公開盤の空へ写す。"""
    if published is None or evidence is None or raw is None or cnn is None:
        return published
    seen = _grid(raw)
    supported = _supported((seen == _grid(cnn)) & (seen != UNKNOWN), seen)
    take = (_grid(published) == EMPTY) & (seen == evidence) & supported
    if not take.any():
        return published
    result = published.copy()
    for row, col in np.argwhere(take):
        result.set(int(row), int(col), int(seen[row, col]))
    return result


def carry_settled_colors(holder: Any, signals: Any, board: Board | None, state: str) -> Board | None:
    """確定盤で確認済みの色を、同じ読みが続くツモ落下中にも公開する。"""
    book = getattr(holder, ATTR, None)
    if book is None or os.environ.get(ENV_SETTLED_CELLS) != '1':
        return board
    prior = book.pop(SETTLED_PUBLIC, None)
    now = float(signals.time_sec)
    if (board is None or state not in (ADOPT_STATE, 'TSUMO_FALL')
            or book.get('ojama_time') != now or signals.slide_motion):
        return board
    raw = book['ojama_last']
    conf = _grid(board)
    read = _supported(book['ojama_counts'] >= MIN_OBS, raw)
    known = read & (book['ojama_counts'] >= PERSIST_FRAMES) & (raw >= COLOR_RED) & (raw <= COLOR_PURPLE)
    known[:max(LIGHT_ROWS) + 1] = False
    if state == ADOPT_STATE:
        book[SETTLED_PUBLIC] = now, np.where(known & (raw == conf), raw, EMPTY)
        return board
    if prior is None or not 0 < now - prior[0] <= OJAMA_MAX_INTERVAL_SEC:
        return board
    retained = known & (raw == prior[1])
    book[SETTLED_PUBLIC] = now, np.where(retained, raw, EMPTY)
    take = retained & (conf == EMPTY)
    if not take.any():
        return board
    result = board.copy()
    for y, x in np.argwhere(take):
        result.set(int(y), int(x), int(raw[y, x]))
    return result


def chain_end_snapshot(holder: Any, signals: Any, board: Board | None, state: str, *,
                       inferred: Board | None, score: int | None, formula_visible: bool,
                       chain_sim: Any) -> Board | None:
    """連鎖の状態が残っている間も、原画で確認できた消去後の確定盤を返す。"""
    book = getattr(holder, ATTR, None)
    if book is None or os.environ.get(ENV_SETTLED_CELLS) != '1':
        return None
    prior = book.pop('chain_end', None)
    raw = signals.raw_cnn_board
    if (board is None or raw is None or state not in ('CHAIN', 'GRAVITY_SETTLE')
            or not signals.is_match_active or signals.effect_visible or signals.slide_motion
            or score is None or formula_visible):
        return None
    cells = _grid(raw)[HIDDEN_ROW + 1:]
    if (np.any((cells < EMPTY) | ((cells > COLOR_PURPLE) & (cells != OJAMA)))
            or np.any((cells[:-1] != EMPTY) & (cells[1:] == EMPTY))):
        return None
    confirmed = _grid(board)
    if np.array_equal(confirmed[HIDDEN_ROW + 1:], cells):
        return None
    agrees = inferred is not None and np.array_equal(_grid(inferred)[HIDDEN_ROW + 1:], cells)
    if not agrees and not np.array_equal(_grid(signals.cnn_board)[HIDDEN_ROW + 1:], cells):
        return None
    now = float(signals.time_sec)
    count = 1
    if (prior is not None and prior[0] == score and 0 < now - prior[1] <= OJAMA_MAX_INTERVAL_SEC
            and np.array_equal(prior[2], cells)):
        count += prior[3]
    book['chain_end'] = score, now, cells.copy(), count
    if count < (CHAIN_CONFIRMED_FRAMES if agrees else PERSIST_FRAMES) or chain_sim.find_erasable_groups(raw):
        return None
    result = raw.copy()
    for x in range(COLS):
        keep = cells[0, x] != EMPTY and cells[0, x] == confirmed[HIDDEN_ROW + 1, x]
        result.set(HIDDEN_ROW, x, int(confirmed[HIDDEN_ROW, x]) if keep else EMPTY)
    return result


@dataclass
class _GroundRead:
    time: float
    score: int
    confirmed: np.ndarray
    colors: np.ndarray
    seen: np.ndarray


def _contact_additions(raw: np.ndarray, conf: np.ndarray, counts: np.ndarray) -> np.ndarray:
    changed = raw != conf
    changed[HIDDEN_ROW] = False
    supported = _supported((~changed | (counts >= CONTACT_CONFIRMED_FRAMES)) & (raw != UNKNOWN), raw)
    cells = np.argwhere(changed)
    if len(cells) != LANDED_PAIR_CELLS:
        return np.zeros_like(changed)
    (y1, x1), (y2, x2) = cells
    connected = abs(x1 - x2) == 1 or (x1 == x2 and y2 - y1 == 1)
    possible = (conf == EMPTY) & (raw >= COLOR_RED) & (raw <= COLOR_PURPLE) & supported
    return changed if connected and np.all(~changed | possible) else np.zeros_like(changed)


def _read_ground(book: dict[str, Any], raw: np.ndarray, conf: np.ndarray, now: float, score: int,
                 inferred: Board | None, state: str) -> tuple[np.ndarray, np.ndarray]:
    prior = book.get('confirmed_ground')
    if prior is None or not 0 < now - prior.time <= OJAMA_MAX_INTERVAL_SEC:
        prior = _GroundRead(now, score, np.zeros_like(raw), np.zeros_like(raw), np.full(raw.shape, NEVER))
    jointly_read = raw == conf
    colored = (raw >= COLOR_RED) & (raw <= COLOR_PURPLE)
    confirmed = np.where(colored & _supported(jointly_read & (raw != UNKNOWN), raw), raw, EMPTY)
    previously_confirmed = (prior.colors != EMPTY) & (raw == prior.colors)
    # 同じ色の下も観測できた列だけを、落下中までつなぐ。
    retained = previously_confirmed & _supported((jointly_read | previously_confirmed) & (raw != UNKNOWN), raw)
    seen = np.where(retained | ((confirmed != EMPTY) & (confirmed == prior.confirmed)), now, prior.seen)
    known = np.where(seen == now, raw, prior.colors)
    blank = (state == ADOPT_STATE and score == prior.score and inferred is not None)
    obscured = ((raw == EMPTY) & (known != EMPTY) & (_grid(inferred) == known)
                & (now - seen <= COLOR_MISS_SEC + TIME_EPS)) if blank else np.zeros_like(retained)
    # 発光が重なる上段では、生盤で消えた色を推定盤だけで戻さない。
    obscured[:max(LIGHT_ROWS) + 1] = False
    cells = np.where(obscured, known, raw)
    obscured &= _supported((jointly_read | obscured | retained) & (cells != UNKNOWN), cells)
    book['confirmed_ground'] = _GroundRead(now, score, confirmed, np.where(retained | obscured | (seen == now),
                                                                         known, EMPTY), seen)
    return cells, retained | obscured


def settled_contact_snapshot(holder: Any, signals: Any, board: Board | None, evaluation: Board | None,
                             state: str, *, inferred: Board | None, score: int | None,
                             formula_visible: bool, chain_sim: Any) -> tuple[Board | None, Board | None]:
    """着地が確認できた升を、落下判定や瞬間的な読み落としで空に戻さない。"""
    book = getattr(holder, ATTR, None)
    if (book is None or os.environ.get(ENV_SETTLED_CELLS) != '1'
            or os.environ.get(ENV_VISIBLE_EVIDENCE) != '1'):
        return board, evaluation
    now = float(signals.time_sec)
    if (board is None or state not in (ADOPT_STATE, 'TSUMO_FALL', 'OJAMA_FALL') or score is None
            or not signals.is_match_active or signals.effect_visible or formula_visible or signals.slide_motion
            or book.get('ojama_time') != now):
        book.pop('confirmed_ground', None)
        return board, evaluation
    prior = book.get('confirmed_ground')
    raw, conf = book['ojama_last'], _grid(board)
    cells, known = _read_ground(book, raw, conf, now, score, inferred, state)
    take = known & (conf == EMPTY)
    if state == 'OJAMA_FALL' and prior is not None and prior.score == score:
        pair = _contact_additions(raw, conf, book['ojama_counts'])
        if pair.any() and not chain_sim.find_erasable_groups(signals.raw_cnn_board):
            take |= pair
    if not take.any():
        return board, evaluation
    result = board.copy()
    measured = evaluation.copy() if evaluation is not None else None
    for y, x in np.argwhere(take):
        r, col, color = int(y), int(x), int(cells[y, x])
        result.set(r, col, color)
        if measured is not None and measured.get(r, col) == EMPTY:
            measured.set(r, col, color)
    return result, measured


def _settled_pair(touched: np.ndarray, supported: np.ndarray, raw: np.ndarray, conf: np.ndarray) -> bool:
    added = (conf == EMPTY) & (raw >= COLOR_RED) & (raw <= COLOR_PURPLE)
    if touched[TOP_VISIBLE_ROW].any() or (touched & ~(added & supported)).any():
        return False
    cells = np.argwhere(touched)
    return len(cells) == LANDED_PAIR_CELLS and int(np.abs(cells[0] - cells[1]).sum()) == 1


def _landing_signals_clear(signals: Any) -> bool:
    return (signals.is_match_active and not (signals.effect_visible or signals.effect_gate_window_active
            or signals.chain_event is not None or signals.chain_counter_visible or signals.slide_motion
            or signals.own_score_delta))


def drop_pair_has_settled(ctx: Any, signals: Any, holder: Any) -> bool:
    """コマ落ちを挟む両方の読みに、同じ支えと着地した組があるか確認する。"""
    if (os.environ.get(ENV_DROP_LANDING_PAIR, str(int(BOARD_DROP_LANDING_PAIR_DEFAULT))) != '1'
            or os.environ.get(ENV_SETTLED_CELLS) != '1'
            or ctx.state.name not in (ADOPT_STATE, 'TSUMO_FALL')):
        return False
    book = getattr(holder, ATTR, None)
    if (book is None or ctx.confirmed_board is None or signals.raw_cnn_board is None
            or not _landing_signals_clear(signals)):
        return False
    gap = signals.time_sec - book.get('ojama_time', NEVER)
    if not OJAMA_MAX_INTERVAL_SEC < gap <= DROP_LANDING_MAX_INTERVAL_SEC + TIME_EPS:
        return False
    raw, cnn, confirmed = map(_grid, (signals.raw_cnn_board, signals.cnn_board, ctx.confirmed_board))
    touched = raw != confirmed
    if np.any(touched[:max(LIGHT_ROWS) + 1]) or not np.array_equal(raw[TOP_VISIBLE_ROW:], cnn[TOP_VISIBLE_ROW:]):
        return False
    seen = (raw == book['ojama_last']) & (book['ojama_counts'] > 0) & (raw != UNKNOWN)
    if not _settled_pair(touched, _supported(seen, raw), raw, confirmed):
        return False
    from src.chain import ChainSimulator

    return not ChainSimulator(exclude_hidden_row_from_pop=True).find_erasable_groups(signals.raw_cnn_board)


def _ojama_landing_targets(ctx: Any, signals: Any, book: dict[str, Any], state_before: Any) -> np.ndarray | None:
    """おじゃまの落下中に、確定済みの足場で止まった色ぷよの組だけを選ぶ。"""
    if (os.environ.get(ENV_OJAMA_FALL_SETTLE_RT, str(int(BOARD_OJAMA_FALL_SETTLE_RT_DEFAULT))) != '1'
            or os.environ.get(ENV_SETTLED_CELLS) != '1' or state_before.name not in (ADOPT_STATE, 'TSUMO_FALL', 'OJAMA_FALL')
            or ctx.confirmed_board is None or signals.raw_cnn_board is None or not _landing_signals_clear(signals)):
        return None
    gap = signals.time_sec - book.get('ojama_time', NEVER)
    if not OJAMA_MAX_INTERVAL_SEC < gap <= DROP_LANDING_MAX_INTERVAL_SEC + TIME_EPS:
        return None
    raw, cnn, conf = map(_grid, (signals.raw_cnn_board, signals.cnn_board, ctx.confirmed_board))
    if not np.array_equal(raw[TOP_VISIBLE_ROW:], cnn[TOP_VISIBLE_ROW:]):
        return None
    pair = (conf == EMPTY) & (raw >= COLOR_RED) & (raw <= COLOR_PURPLE)
    other = (raw != conf) & ~pair
    # 見える上 2 段の組は、早く確定すると直後のおじゃまの列判定にも影響するため保留する。
    if pair[:LIGHT_ROWS[-1]].any() or (other & (raw != OJAMA)).any():
        return None
    previous = book['ojama_last']
    seen = (raw == previous) & (book['ojama_counts'] > 0) & (raw != UNKNOWN)
    if not _settled_pair(pair, _supported(seen & ~other, raw), raw, conf):
        return None
    above = slice(np.flatnonzero(pair.any(axis=1))[-1] + 1)
    if other[above].any() or not np.array_equal(raw[above], previous[above]):
        return None
    from src.chain import ChainSimulator

    if ChainSimulator(exclude_hidden_row_from_pop=True).find_erasable_groups(signals.raw_cnn_board):
        return None
    return pair


def _supported_landing(book: dict[str, Any], touched: np.ndarray, raw: np.ndarray, conf: np.ndarray) -> bool:
    """離れた升に残っていた空きが確かなら、床についた組の確認を妨げない。"""
    same = raw == book['ojama_last']
    counts = book['ojama_counts']
    read = same & (counts >= MIN_OBS - 1)
    support = _supported((read | (raw == conf)) & (raw != UNKNOWN), raw)
    blank = _clear_above(same & (counts >= PERSIST_FRAMES - 1), raw)
    pair = touched & ~blank
    addition = (conf == EMPTY) & (raw >= COLOR_RED) & (raw <= COLOR_PURPLE)
    if (pair & ~(addition & read & support)).any():
        return False
    cells = np.argwhere(pair)
    return len(cells) == LANDED_PAIR_CELLS and int(np.abs(cells[0] - cells[1]).sum()) == 1


def _gray_shift(raw: np.ndarray, cnn: np.ndarray, differs: np.ndarray) -> bool:
    """補正で灰色と、その下に1マス移動した色が列ごと元に戻されたか。"""
    rows, cols = np.nonzero(differs)
    if len(rows) < GRAY_SHIFT_CELLS:
        return False
    col = cols[0]
    return bool(np.all(cols == col) and np.all(np.diff(rows) == 1) and raw[rows[0], col] == OJAMA
                and np.all((cnn[rows, col] >= COLOR_RED) & (cnn[rows, col] <= COLOR_PURPLE))
                and np.all(raw[rows[1:], col] == cnn[rows[:-1], col]))


def fall_has_settled(ctx: Any, signals: Any, holder: Any) -> bool:
    """同じ読みで、着地した組または静止したおじゃまの盤を裏付ける。"""
    if os.environ.get(ENV_SETTLED_CELLS) != '1' or ctx.state.name not in ('TSUMO_FALL', 'OJAMA_FALL'):
        return False
    book = getattr(holder, ATTR, None)
    if (book is None or ctx.confirmed_board is None or signals.raw_cnn_board is None
            or signals.effect_visible or signals.chain_counter_visible or signals.slide_motion):
        return False
    now = float(signals.time_sec)
    if not 0 < now - book.get('ojama_time', NEVER) <= OJAMA_MAX_INTERVAL_SEC:
        return False
    raw, cnn, conf = map(_grid, (signals.raw_cnn_board, signals.cnn_board, ctx.confirmed_board))
    differs = raw != cnn
    differs[HIDDEN_ROW] = False
    ojama = ctx.state.name == 'OJAMA_FALL'
    if differs.any() and not (ojama and _gray_shift(raw, cnn, differs)):
        return False
    touched = raw != conf
    touched[HIDDEN_ROW] = False
    if touched[DEATH_ROW, DEATH_COL]:
        return False
    prior = PERSIST_FRAMES - 1 if ojama else 1
    seen = (raw == book['ojama_last']) & (book['ojama_counts'] >= prior) & (raw != UNKNOWN)
    if ojama:
        seen |= differs & (raw == book['ojama_last']) & (book['ojama_raw_count'] >= prior)
    supported = _supported(seen, raw)
    if ojama:
        visible = slice(TOP_VISIBLE_ROW, None)
        settled = (now - book['last_slide'] >= prior * FRAME_SEC - TIME_EPS and seen[visible].all()
                   and not ((raw[visible] != EMPTY) & ~supported[visible]).any()
                   and (touched & (raw == OJAMA)).any())
    else:
        settled = _settled_pair(touched, supported, raw, conf)
        if not settled and os.environ.get(ENV_SUPPORTED_LANDING) == '1':
            settled = _supported_landing(book, touched, raw, conf)
    if not settled:
        return False
    from src.chain import ChainSimulator

    return not ChainSimulator(exclude_hidden_row_from_pop=True).find_erasable_groups(signals.raw_cnn_board)


def _buried_colors(book: dict[str, Any], cnn: np.ndarray, conf: np.ndarray) -> np.ndarray:
    """床まで読みがそろい、確定済みの支えの中にある色違いだけを置き換える。"""
    support = book['agreed_support']
    above = np.zeros_like(support)
    above[1:] = support[:-1] & (cnn[:-1] == conf[:-1])
    # 双方とも色ぷよであること。空・おじゃまの追加や削除には使わない。
    colors = (cnn >= COLOR_RED) & (cnn <= COLOR_PURPLE) & (conf >= COLOR_RED) & (conf <= COLOR_PURPLE)
    take = support & above & colors & (cnn != conf)
    take[:max(LIGHT_ROWS) + 1] = False
    return take


def _adopt(ctx: Any, book: dict[str, Any], take: np.ndarray, cnn: np.ndarray, now: float) -> int:
    """升を確定盤に書き、後の段に戻された時のための控えを残す。"""
    cells = np.argwhere(take)
    if not len(cells):
        return 0
    board = ctx.confirmed_board
    book[UNDO] = (take, _grid(board).copy(), book['conf_since'].copy())
    for r, c in cells:
        board.set(int(r), int(c), int(cnn[r, c]))
        ctx.stable_recovery_counters.pop((int(r), int(c)), None)
    book['conf_since'][take] = now
    book['conf'] = _grid(board).copy()
    return int(len(cells))


def _adopt_visible(ctx: Any, book: dict[str, Any], raw: Any, conf: np.ndarray, now: float) -> int:
    observed = _grid(raw)
    take = observed != conf
    take[HIDDEN_ROW] = False
    return _adopt(ctx, book, take, observed, now)


def step(ctx: Any, signals: Any, holder: Any = None, fall_settled: bool = False,
         state_before: Any = None) -> int:
    """状態機械の update の終わりで毎コマ呼ぶ。確定盤に取り込んだ升の数を返す。holder は数えを持つ物 (無ければ ctx)。"""
    holder = ctx if holder is None else holder
    board, cnn_board = ctx.confirmed_board, getattr(signals, 'cnn_board', None)
    if cnn_board is None:
        return 0
    original, now = _grid(cnn_board), float(signals.time_sec)
    cnn = original
    raw = getattr(signals, 'raw_cnn_board', None)
    red = getattr(signals, 'red_body', None)
    if red is not None and raw is not None and os.environ.get(ENV_RED) == '1':
        from src.board_persist_red import buried
        cnn = buried(original, _grid(raw), red)
    book = getattr(holder, ATTR, None)
    if book is None:
        book = _new_book(cnn, now)
        setattr(holder, ATTR, book)
    else:
        _observe_cnn(book, cnn, now, bool(getattr(signals, 'slide_motion', False)))
    ojama_take = None
    if state_before is not None and ctx.state.name == 'OJAMA_FALL':
        ojama_take = _ojama_landing_targets(ctx, signals, book, state_before)
    ojama = None
    use_ojama = os.environ.get(ENV_OJAMA) == '1'
    use_buried = os.environ.get(ENV_BURIED_COLOR) == '1'
    use_long_gray = os.environ.get(ENV_SETTLED_GRAY) == '1'
    settle = os.environ.get(ENV_SETTLED_CELLS) == '1'
    if use_ojama or use_buried or use_long_gray or settle:
        ojama = _settled_ojama(book, original, raw, now, long_gray=use_long_gray or settle)
    if board is None:
        return 0
    conf = _grid(board)
    _observe_conf(book, conf, now)
    if getattr(ctx.state, 'name', str(ctx.state)) != ADOPT_STATE:
        return 0 if ojama_take is None else _adopt(ctx, book, ojama_take, original, now)
    if settle and fall_settled and raw is not None:
        return _adopt_visible(ctx, book, raw, conf, now)
    light = bool(getattr(signals, 'effect_gate_window_active', False))
    take = _targets(book, cnn, conf, now, light)
    if use_buried:
        take |= _buried_colors(book, original, conf) & (cnn == original)
    if use_long_gray:
        long_gray = _long_gray(book, original, conf, light)
        take |= long_gray
        cnn = np.where(long_gray, book['ojama_last'], cnn)
    if use_ojama and ojama is not None:
        take |= ojama & (conf != OJAMA)
        cnn = np.where(ojama, OJAMA, cnn)
    return _adopt(ctx, book, take, cnn, now)

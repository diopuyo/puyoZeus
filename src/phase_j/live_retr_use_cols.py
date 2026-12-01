"""返しの見積もりを「使う時点」へ時刻だけずらした 12 列 (retR_{c,h,r,lethal,second,net2}_use_p1/p2)。既定 OFF。

式は学習の定め (PC2 retr_usetime_cv_20261121 の compute_use.py 8147e6f87f19 の Calc) の写し。
配信では行の時刻 t1 の要求はまだ計算されていない (結果は入力の 0.25 秒以上あと) ので、全部の側を
「t0 の作り方の時刻だけを t1 へずらす」経路 (Calc.values(u0, None, t1)、学習の B') で作る。
  探索の結果 (受け側の cummax・撃った側のセカンドの cummax) は t0 のまま (新しい探索はしない)。
  h1 = min(h(t1), h0)。C1 = fixed + cummax0[min(h1,16)-1] // rate (h1 = 0 なら探索分 0)。R1 = I0 − C1。
  致死は今の式。セカンドは返しの終わりを h1 と cummax0 で t1 から数え直し、撃った側の手数 N1 を出す。
  元の C が欠測の側・材料の無い側は欠測のまま (有限値を足さない)。
作業側: live_retr_use_hook が diag[s]['use'] に材料を残し、records() で結果に載せる。
本体側: 保持の側ごとの元の要求 (ex_hold_source_input_t_<side>) の材料と行の時刻から fill() で列を作る。
"""
from __future__ import annotations

from copy import deepcopy
import math
import os
from typing import Any, Mapping, Sequence

from ._live_ex_frozen.src import dl1k_retr as retr
from ._live_ex_frozen.src import dl1k_retr_deadline as refire
from ._live_ex_frozen.src.dl1k_retr_fix import HAND_EPSILON
from ._live_ex_frozen.src.prefire_context_v410 import duration
from .live_retr_second_lastmove import LAST_MOVE

ENV = 'PUYO_RETR_USE_COLS'
RESULT_KEY = 'retr_use'
SIDES = ('p1', 'p2')
USE_STEMS = ('retR_c_use', 'retR_h_use', 'retR_r_use', 'retR_lethal_use', 'retR_second_use', 'retR_net2_use')
USE_COLUMNS = tuple(f'{s}_{p}' for s in USE_STEMS for p in SIDES)
VALUE_KEYS = ('C', 'h', 'R', 'lethal', 'second', 'net2')
FLOAT_EPS = 1e-9
REFIRE_ENV = 'PUYO_RETR_REFIRE_DEADLINE'


def enabled() -> bool:
    from src.production_config import RETR_USE_COLS_DEFAULT
    return os.environ.get(ENV, str(int(RETR_USE_COLS_DEFAULT))) == '1'


def _plain(value: Any) -> Any:
    """作業側から本体側へ送れる形 (数・文字・None・list・dict) にする。"""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, 'item') and not isinstance(value, (str, bytes)):
        return value.item()
    return value


def records(engine: Any) -> list[dict | None]:
    """作業側: 今の計算の側ごとの材料。計算時の旗 (手の時間の表・打ち直しの期限) も一緒に残す。"""
    from .live_retr_second_lastmove import enabled as last_move_enabled
    from .live_retr_second_own_after import enabled as own_after_enabled
    top50 = os.environ.get(retr.MOVE_TIME_TOP50_ENV, '0') == '1'
    last_move, own_after = last_move_enabled(), own_after_enabled()
    out: list[dict | None] = []
    for diag in getattr(engine, 'retr_diag', None) or [None, None]:
        use = None if diag is None else diag.get('use')
        if use is not None:
            use = _plain(deepcopy(use))
            if use.get('cat') == 'small':
                after = ((diag or {}).get('small_chain') or {}).get('after_why')
                use['unresolved'] = after == 'landing_board_unresolved'
            use['policy'] = dict(top50=top50, refire=refire.enabled())
            if last_move:   # 旗 OFF では policy に鍵を足さない (材料が今とビット一致)
                use['policy']['last_move'] = True
            if own_after:   # 同上 (旗 PUYO_RETR_SECOND_OWN_AFTER)
                use['policy']['own_after'] = True
        out.append(use)
    return out


class Calc:
    """使う時点の式 (compute_use.py の Calc と同じ)。旗は材料に残した計算時の値を使う。"""

    def __init__(self) -> None:
        self.SPH, self.EPS, self.MAX_H, self.DEPTH = retr.SEC_PER_HAND, HAND_EPSILON, retr.MAX_H, retr.DEPTH

    def h_deadline(self, D: float, S: float) -> int:
        return min(self.MAX_H, max(0, int((D+self.SPH-S+self.EPS)/self.SPH)))

    def hands_in_lvl(self, lvl: int, budget: float, top50: bool) -> int:
        """retr.hands_in と同じ (盤の埋まり数だけを使う)。"""
        if not budget > 0:
            return 0
        level = float(lvl)/retr.COLS
        n, used = 0, 0.
        table = retr.MOVE_TIME_SEC_TOP50 if top50 else retr.MOVE_TIME_SEC
        while n < retr.MAX_H:
            row = min(retr.ROWS-1, max(0, retr.ROWS-1-int(level)))
            step = table[row]
            if used+step > budget+FLOAT_EPS:
                break
            used += step
            n += 1
            level += 2/retr.COLS
        return n

    def refire_hands(self, start: float, end: float) -> int:
        """dl1k_retr_deadline.hands と同じ (計算時に旗が ON だった材料だけで呼ぶ)。"""
        return refire.hands(start, end, self.SPH, self.MAX_H)

    def shift_small(self, u: dict, t1: float, h0: int) -> int:
        end1 = float(u['small_end'])+(t1-float(u['now']))
        if u['D'] is None:
            return h0   # 締め切りが無い時の残りは時刻に依らない (deadline = now + hands×SPH)
        D1 = max(float(u['D']), t1)
        if u['policy']['refire']:
            h = self.refire_hands(end1, D1)
        else:
            h = min(self.MAX_H, max(0, math.floor((D1-end1+self.EPS)/self.SPH)))
        return min(h, h0)

    def shift_h(self, u: dict, t1: float) -> int:
        """t0 の作り方の時刻だけを t1 へずらした h (h0 を超えない)。"""
        h0, mode = int(u['h']), u['hmode']
        if u['cat'] == 'small':
            return self.shift_small(u, t1, h0)
        if mode == 'deadline':
            h = self.h_deadline(max(float(u['D']), t1), max(float(u['S']), t1))
        elif mode == 'refire':
            A1 = max(float(u['D']), t1) if u['D'] is not None else t1
            h = self.refire_hands(max(float(u['S']), t1), A1)
        elif mode == 'fixed1':
            h = 1
        else:
            h = 0
        return min(h, h0)

    @staticmethod
    def same_path(u0: dict, u1: dict | None) -> bool:
        if u1 is None or u1.get('cat') != u0['cat']:
            return False
        if u0['cat'] != 'basic':
            return True
        k0, k1 = u0.get('kind'), u1.get('kind')
        if k1 is None:
            return k0 != 'board_chain'
        return (k0 == 'board_chain') == (k1 == 'board_chain')

    def capacity(self, u0: dict, u1: dict | None, same: bool, h1: int) -> tuple[int, int]:
        """(C, 探索分 future)。"""
        cm, rate, kind = u0.get('cm'), int(u0['rate']), u0['kind']
        future = 0 if (h1 == 0 or cm is None) else int(cm[min(h1, self.DEPTH)-1])//rate
        if kind in ('ama', 'h0'):
            fixed = 0
        elif kind == 'board_chain':
            fixed = int(u1['fixed']) if same and u1.get('kind') == 'board_chain' else int(u0['fixed'])
        else:   # own / small
            fixed = int(u1['fixed']) if same else int(u0['fixed'])
        if kind == 'board_chain':
            return (0 if h1 == 0 else fixed), future
        if kind == 'h0':
            return 0, future
        return fixed+future, future

    def values(self, u0: dict, u1: dict | None, t1: float) -> dict:
        """1 側の使う時点の値。u0 = 採用要求の材料、u1 = 行の時刻の要求の材料 (配信では常に None)。"""
        same = self.same_path(u0, u1)
        h0 = int(u0['h'])
        h1 = min(int(u1['h']), h0) if same else self.shift_h(u0, t1)
        C, future = self.capacity(u0, u1, same, h1)
        I = int(u1['I']) if same else int(u0['I'])
        R = I-C
        h2 = u1.get('h2') if same and u1.get('h2') is not None else u0.get('h2')
        lethal = math.nan if h2 is None else float(
            R > 0 and h2+min(max(R, 0), retr.DROP_CAP)//retr.COLS >= retr.DEATH_H)
        if u0['cat'] == 'small' and (u1 if same else u0).get('unresolved'):
            lethal = math.nan
        second = self.second(u0, u1 if same else None, t1, h1, future)
        net2 = -R-second if math.isfinite(second) else math.nan
        return dict(C=float(C), h=float(h1), R=float(R), lethal=lethal, second=float(second), net2=float(net2),
                    same=same, h0=h0)

    def return_end(self, u0: dict, u1: dict | None, t1: float, h1: int, future: int) -> float | None:
        """返しの終わりの時刻 (None = 分からない)。0 を返すべき時は -inf。"""
        cm, kind, s0 = u0.get('cm'), u0['kind'], u0['sec']
        s1 = None if u1 is None else u1.get('sec')
        if kind in ('ama', 'h0'):
            if kind == 'h0' or h1 == 0 or cm is None or int(cm[min(h1, self.DEPTH)-1]) <= 0:
                return -math.inf
            return self.search_end(cm, h1, t1)
        if kind == 'board_chain':
            if h1 == 0:
                return -math.inf
            return t1+self.SPH+duration(int((u1 or u0)['steps']))
        if kind == 'own':
            if s1 is not None:
                return s1.get('ret_end')
            if u0['policy'].get('own_after'):
                return self.own_after_end(u0, t1, h1, future)
            return None if s0.get('ret_end') is None else max(float(s0['ret_end']), t1)
        if kind == 'small':
            small_end = float(u1['small_end']) if u1 is not None else float(u0['small_end'])+(t1-float(u0['now']))
            if future and cm:
                # 足し算の順は学習の式と同じ ((small_end + SPH) + (k+1)·SPH + duration) にする (浮動小数のビット一致)
                return self.search_end(cm, h1, small_end+self.SPH)
            return small_end
        return None

    def own_after_end(self, u0: dict, t1: float, h1: int, future: int) -> float | None:
        """旗 PUYO_RETR_SECOND_OWN_AFTER の 'own' の返しの終わり (live_retr_second_own_after と同じ定め)。
        連鎖の後に組む分 (future) があれば max(S, t1) から ama の返しを数える。無ければ今の連鎖の終わり。"""
        cm, S, s0 = u0.get('cm'), u0.get('S'), u0['sec']
        if future and cm and h1 > 0 and S is not None:
            return self.search_end(cm, h1, max(float(S), t1))
        if s0.get('ret_kind') == 'after_small':   # t0 は連鎖の後の返しだったが、t1 では組む手が無い
            return None if S is None else max(float(S), t1)
        return None if s0.get('ret_end') is None else max(float(s0['ret_end']), t1)

    def search_end(self, cm: Sequence[int], h1: int, start: float) -> float:
        """start + (k+1)·SPH + duration(段数)。k は cummax が cm[h1-1] に最初に届いた手。"""
        goal = cm[min(h1, self.DEPTH)-1]
        k = next(i for i, v in enumerate(cm) if v >= goal)
        return start+(k+1)*self.SPH+duration(retr.steps_from_score(int(cm[k])))

    def second(self, u0: dict, u1: dict | None, t1: float, h1: int, future: int) -> float:
        s0 = u0.get('sec')
        if s0 is None:
            return math.nan
        end = self.return_end(u0, u1, t1, h1, future)
        if end == -math.inf:
            return 0.
        if end is None:
            return math.nan
        s1 = None if u1 is None else u1.get('sec')
        if s1 is not None and s1.get('back') is not None:
            back = float(s1['back'])
        else:
            back = max(t1, float(s0['end_o'])) if s0.get('res_o') and s0.get('end_o') is not None else t1
        lvl = s0.get('lvl')
        if lvl is None:   # second_of: 撃った側の盤が無ければ T に依らず欠測
            return math.nan
        N = self.hands_in_lvl(int(lvl), float(end)-back, bool(u0['policy']['top50']))
        if u0['policy'].get('last_move'):   # 旗 PUYO_RETR_SECOND_LAST_MOVE: 着地を起こす最後の 1 手
            N += LAST_MOVE
        if N == 0:
            return 0.
        cmo = s0.get('cmo')
        if cmo is None:
            return math.nan
        return float(int(cmo[min(N, self.DEPTH)-1])//int(u0['rate']))


CALC = Calc()


def side_values(u0: dict | None, c0: float, t1: float) -> dict[str, float]:
    """1 側の 6 値。元の C が欠測・材料が無い・C の出どころが無い時は全部欠測。"""
    if u0 is None or not math.isfinite(c0) or u0.get('kind') is None:
        return dict.fromkeys(VALUE_KEYS, math.nan)
    v = CALC.values(u0, None, t1)
    return {k: float(v[k]) for k in VALUE_KEYS}


def fill(values: dict, uses: Mapping[float, Sequence[dict | None]], t1: float) -> None:
    """本体側: 保持の後の行の値に 12 列を書く。側ごとの元の要求は ex_hold_source_input_t_<side>。"""
    for index, side in enumerate(SIDES):
        stamp = values.get('ex_hold_source_input_t_'+side)
        found = uses.get(stamp) if stamp is not None else None
        u0 = None if found is None else found[index]
        result = side_values(u0, values.get('retR_c_'+side, math.nan), t1)
        for stem, key in zip(USE_STEMS, VALUE_KEYS):
            values[f'{stem}_{side}'] = result[key]


def remember(owner: Any, source: dict | None) -> None:
    """本体側: 採用候補の結果に載った材料を、その要求の入力時刻で控える。"""
    if source is None:
        return
    uses = (source.get('result') or {}).get(RESULT_KEY)
    if uses is None:
        return
    if not hasattr(owner, '_retr_uses'):
        owner._retr_uses = {}
    owner._retr_uses[source['input_t']] = uses


def attach(owner: Any, values: dict, t1: float) -> None:
    """本体側: 保持の後の行に 12 列を書き、今後も参照され得る要求 (保持・キャッシュの元) の材料だけを残す。"""
    uses = getattr(owner, '_retr_uses', {})
    fill(values, uses, t1)
    policy = owner.policy
    keep = {snap.input_t for snap in (*policy.previous.values(), *policy.cache.values())}
    keep.update(values.get('ex_hold_source_input_t_'+side) for side in SIDES)
    owner._retr_uses = {stamp: found for stamp, found in uses.items() if stamp in keep}

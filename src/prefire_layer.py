"""撃たれている行の、表示平滑化前の勝率を補正する。"""

from __future__ import annotations

from hashlib import sha256
import json
from math import exp, isnan, log, nan
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.prefire_hand import HAND_COLUMNS, MISSING_HAND, hand_features_at
from src.prefire_tree import LightGBMTextModel

MODEL_DIR = Path(__file__).resolve().parents[1] / 'models/prefire_layer_v1'
HAND_INPUT = '_prefire_hand'
_SIDES = (1, 2)
_BASE_WIDTH = 391
_PRESS_PENDING = 6
_CLIP = 1e-6
_HAND_NAMES = tuple(f'{name}_p{side}' for side in _SIDES for name in HAND_COLUMNS)
_EXTRA_NAMES = ('press1', 'press2', *_HAND_NAMES)


def _number(value: float | None) -> float:
    return nan if value is None else float(value)


def pending_at(row: Mapping[str, Any], side: int) -> float:
    value = _number(row.get(f'sl_pending_p{side}'))
    return 0.0 if isnan(value) else value


def pressured_sides(row: Mapping[str, Any]) -> tuple[bool, bool]:
    chain1 = _number(row.get('chain_active_p1')) > 0
    chain2 = _number(row.get('chain_active_p2')) > 0
    return ((pending_at(row, 1) >= _PRESS_PENDING or chain2) and not chain1,
            (pending_at(row, 2) >= _PRESS_PENDING or chain1) and not chain2)


def corrected_probability(q: float, tree_raw: float) -> float:
    p = min(1 - _CLIP, max(_CLIP, q))
    return 1.0 / (1.0 + exp(-(log(p / (1 - p)) + tree_raw)))


class PrefireLayer:
    def __init__(self, root: Path = MODEL_DIR) -> None:
        manifest = json.loads((root / 'inputs.json').read_bytes())
        names = tuple(manifest['inputs'])
        path = root / 'layer_model.txt'
        self.model = LightGBMTextModel.load(path)
        if (manifest['n'] != len(names) or names[_BASE_WIDTH:] != _EXTRA_NAMES
                or len(set(names)) != len(names)
                or tuple(name.replace(' ', '_') for name in names) != self.model.features):
            raise ValueError('L2H_live の入力列が木または仕様と不一致')
        self.base_names = names[:_BASE_WIDTH]
        self.model_sha256 = sha256(path.read_bytes()).hexdigest()

    def predict(self, q: float, row: Mapping[str, Any],
                extra: Mapping[str, Any]) -> tuple[float, dict[str, Any]]:
        press1, press2 = pressured_sides(row)
        tree_raw = None
        q_layer = q
        hands = MISSING_HAND + MISSING_HAND
        if press1 or press2:
            first, second = row[HAND_INPUT]
            t, game, elapsed = row['t_sec'], row['game_idx'], row.get('elapsed_first_move')
            hands = (hand_features_at(first, t, game, elapsed, pending_at(row, 1)).columns
                     + hand_features_at(second, t, game, elapsed, pending_at(row, 2)).columns)
            base = [_number(extra.get(name, row.get(name))) for name in self.base_names]
            # 学習の419列と同じfloat32丸め。木はdoubleの閾値で比較する。
            x = np.asarray([*base, float(press1), float(press2), *hands], dtype=np.float32).tolist()
            tree_raw = self.model.raw_score(x)
            q_layer = corrected_probability(q, tree_raw)
        audit = dict(q=q, tree_raw=tree_raw, q_layer=q_layer, press1=press1, press2=press2)
        audit.update(zip(_HAND_NAMES, (None if isnan(value) else value for value in hands)))
        return q_layer, audit

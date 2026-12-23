"""LightGBM v4 の数値分岐の木を読み、単行の生値を計算する。"""

from __future__ import annotations

from dataclasses import dataclass
from math import isnan
from pathlib import Path
from struct import pack, unpack
from typing import Sequence

_CATEGORICAL = 1
_DEFAULT_LEFT = 2
_MISSING_MASK = 3
_MISSING_SHIFT = 2
_MISSING_NONE, _MISSING_ZERO, _MISSING_NAN = range(3)
# LightGBM の定数は float で宣言され、判定時に double に変換される。
_ZERO_THRESHOLD = unpack("f", pack("f", 1e-35))[0]
_TREE_START = "\nTree="
_TREE_END = "\nend of trees"

_Split = tuple[int, float, int, int, int]


@dataclass(frozen=True, slots=True)
class _Tree:
    splits: tuple[_Split, ...]
    leaves: tuple[float, ...]

    def predict(self, row: Sequence[float]) -> float:
        if not self.splits:
            return self.leaves[0]
        node = 0
        while node >= 0:
            feature, threshold, decision, left, right = self.splits[node]
            value = row[feature]
            missing = (decision >> _MISSING_SHIFT) & _MISSING_MASK
            nan = isnan(value)
            if nan and missing != _MISSING_NAN:
                value = 0.0
            if (missing == _MISSING_NAN and nan) or (
                missing == _MISSING_ZERO and abs(value) <= _ZERO_THRESHOLD
            ):
                go_left = bool(decision & _DEFAULT_LEFT)
            else:
                go_left = value <= threshold
            node = left if go_left else right
        return self.leaves[~node]


def _fields(text: str) -> dict[str, str]:
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


def _load_tree(fields: dict[str, str], width: int) -> _Tree:
    decisions = tuple(map(int, fields.get("decision_type", "").split()))
    if int(fields["num_cat"]) or any(d & _CATEGORICAL for d in decisions):
        raise ValueError("カテゴリの分岐を含む LightGBM の木")
    if fields.get("is_linear", "0") != "0":
        raise ValueError("線形の葉を含む LightGBM の木")
    leaves = tuple(map(float, fields["leaf_value"].split()))
    count = len(leaves)
    if not count or count != int(fields["num_leaves"]):
        raise ValueError("LightGBM の葉の個数が不正")
    splits = tuple(zip(
        map(int, fields.get("split_feature", "").split()),
        map(float, fields.get("threshold", "").split()),
        decisions,
        map(int, fields.get("left_child", "").split()),
        map(int, fields.get("right_child", "").split()),
        strict=True,
    ))
    if len(splits) != count - 1:
        raise ValueError("LightGBM の分岐の個数が不正")
    for index, (feature, _, decision, left, right) in enumerate(splits):
        if not 0 <= feature < width or decision not in _NUMERIC_DECISIONS:
            raise ValueError("LightGBM の分岐の列番号または種別が不正")
        if any(not (-count <= child < 0 or index < child < len(splits))
               for child in (left, right)):
            raise ValueError("LightGBM の子ノード番号が不正")
    return _Tree(splits, leaves)


_NUMERIC_DECISIONS = frozenset(
    (missing << _MISSING_SHIFT) | direction
    for missing in (_MISSING_NONE, _MISSING_ZERO, _MISSING_NAN)
    for direction in (0, _DEFAULT_LEFT)
)


@dataclass(frozen=True, slots=True)
class LightGBMTextModel:
    features: tuple[str, ...]
    trees: tuple[_Tree, ...]

    @classmethod
    def load(cls, path: Path) -> LightGBMTextModel:
        text, end, _ = path.read_text(encoding="utf-8").partition(_TREE_END)
        header, *blocks = text.split(_TREE_START)
        fields = _fields(header)
        if (not end or not blocks or fields.get("version") != "v4"
                or fields.get("num_class") != "1" or fields.get("num_tree_per_iteration") != "1"
                or "average_output" in header.splitlines()):
            raise ValueError("LightGBM の単出力・加算モデルが必要")
        width = int(fields["max_feature_idx"]) + 1
        features = tuple(fields["feature_names"].split())
        if width != len(features) or len(fields["tree_sizes"].split()) != len(blocks):
            raise ValueError("LightGBM の列数または木の本数が不正")
        trees = tuple(_load_tree(_fields(block), width) for block in blocks)
        return cls(features, trees)

    def raw_score(self, row: Sequence[float]) -> float:
        if len(row) != len(self.features):
            raise ValueError("LightGBM の入力列数がモデルと不一致")
        score = 0.0
        for tree in self.trees:
            score += tree.predict(row)
        return score

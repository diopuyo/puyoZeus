"""安定した両予告を配ぷよ生成表の順序付きの組と照合する。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from src.tsumo_seed_identifier import ABS_BASE, CACHE_VERSION, SeedTable

Queue = tuple[tuple[int, int], tuple[int, int]]
FIRST_NEXT_INDEX = 1  # 開幕の NEXT は生成表の第2組 (0起点で1)。
CACHE = Path("models/ama_plain/seed_table_cache.npz")


@lru_cache(maxsize=1)
def seed_rows() -> np.ndarray:
    table = None
    if CACHE.is_file():
        with np.load(CACHE) as data:
            if int(data["version"]) == CACHE_VERSION:
                table = SeedTable(data["cmap"], data["pool"])
    colors = (table if table is not None else SeedTable.build()).abs_colors
    # 画面の上下の順序は生成表の組内の順序と逆。
    return colors[:, :, 1] * ABS_BASE + colors[:, :, 0]


class SeedPositions:
    """各候補を (種, 現在の NEXT の添字) のまま保持する。"""

    def __init__(self) -> None:
        self.seeds = np.empty(0, dtype=np.int32)
        self.positions = np.empty(0, dtype=np.int32)
        self.queue: Queue | None = None
        self.candidates = np.empty(0, dtype=np.int32)

    def observe(self, queue: Queue, restart: bool, seed: int | None) -> None:
        rows = seed_rows()
        a, b = (upper * ABS_BASE + lower for upper, lower in queue)
        if not restart and self.queue is not None and self.seeds.size:
            positions = self.positions + 1
            valid = positions + 1 < rows.shape[1]
            seeds, positions = self.seeds[valid], positions[valid]
            same = (rows[seeds, positions] == a) & (rows[seeds, positions + 1] == b)
            self.seeds, self.positions = seeds[same], positions[same]
        if restart or not self.seeds.size:
            pool = rows if seed is None else rows[seed:seed+1]
            seeds, positions = np.nonzero((pool[:, FIRST_NEXT_INDEX:-1] == a)
                                         & (pool[:, FIRST_NEXT_INDEX+1:] == b))
            self.seeds = seeds.astype(np.int32) + (seed or 0)
            self.positions = positions.astype(np.int32) + FIRST_NEXT_INDEX
        elif a == b:
            # 同じ両予告が続く組は、予告の画素だけでは何番目か決められない。
            self._include_identical(rows, a)
        self.queue = queue
        self.candidates = np.unique(self.seeds)

    def _include_identical(self, rows: np.ndarray, color_pair: int) -> None:
        seeds, positions = self.seeds, self.positions
        while len(seeds):
            positions = positions + 1
            valid = positions + 1 < rows.shape[1]
            seeds, positions = seeds[valid], positions[valid]
            valid = rows[seeds, positions + 1] == color_pair
            seeds, positions = seeds[valid], positions[valid]
            self.seeds = np.concatenate((self.seeds, seeds))
            self.positions = np.concatenate((self.positions, positions))

    def value(self, seed: int | None, minimum: int | None = None, maximum: int | None = None) -> int | None:
        positions = self.positions if seed is None else self.positions[self.seeds == seed]
        if minimum is not None:
            positions = positions[positions >= minimum + FIRST_NEXT_INDEX]
        if maximum is not None:
            positions = positions[positions <= maximum + FIRST_NEXT_INDEX]
        if positions.size and np.all(positions == positions[0]):
            return int(positions[0]) - FIRST_NEXT_INDEX
        return None

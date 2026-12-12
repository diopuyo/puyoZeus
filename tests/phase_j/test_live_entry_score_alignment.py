from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.match_score_alignment import GRID
from src.phase_j import live_entry_score_alignment as entry, live_score_box
from src.phase_j.live_device import PuyoScreenVerifier


def test_three_samples_same_position_and_frequency(monkeypatch) -> None:
    now = [1.]
    monkeypatch.setattr(entry.time, 'monotonic', lambda: now[0])
    scores = np.zeros(len(GRID))
    index = GRID.index((4, 2))
    scores[index] = .91
    ocr = SimpleNamespace(_region_offsets={'2P': (0, 0)},
                          digit_alignment_scores=lambda *_: scores.copy(),
                          read_side_detail_at_offset=lambda *_: (12, .9, (), (.9,)*8))
    reader = entry.EntryScoreAlignment(ocr)
    image = np.zeros((1, 1))
    assert reader.read(image, '2P') is None
    assert reader.read(image, '2P') is None
    now[0] += 1
    scores[index] = 0
    assert reader.read(image, '2P') is None
    scores[index] = .91
    for _ in range(2):
        now[0] += 1
        assert reader.read(image, '2P') is None
    now[0] += 1
    assert reader.read(image, '2P') == 12
    scores[index] = 0
    assert reader.read(image, '2P') == 12
    assert reader.offsets == {'2P': (4, 2)}
    assert ocr._region_offsets == {'2P': (0, 0)}


def test_fixed_score_and_formula_skip_search() -> None:
    verifier = object.__new__(PuyoScreenVerifier)
    verifier.relaxed = True
    verifier._entry_alignment = object()  # 探索に進むと例外になる。
    verifier.score = SimpleNamespace(read_side=lambda *_: (0, .9))
    assert verifier.score_ok(None, '1P')
    verifier.score = SimpleNamespace(read_side=lambda *_: (None, 0),
                                     read_formula_side=lambda *_: SimpleNamespace(valid=True))
    assert verifier.score_ok(None, '1P')


def test_shifted_formula_is_checked_only_when_enabled(monkeypatch) -> None:
    verifier = object.__new__(PuyoScreenVerifier)
    verifier.relaxed = True
    verifier.score = SimpleNamespace(read_side=lambda *_: (None, 0),
                                     read_formula_side=lambda *_: SimpleNamespace(valid=False),
                                     _region_offsets={'2P': (0, 0)})
    monkeypatch.setattr(live_score_box, 'nearby_formula', lambda *_: (50, 66))
    assert not verifier.score_ok(None, '2P')
    verifier._recover_shifted_score = True
    assert verifier.score_ok(None, '2P')

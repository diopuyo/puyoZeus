from pathlib import Path
from types import SimpleNamespace

import pytest

from src.phase_j.live_file_startup_zero import HeldZeros
from src.phase_j.live_pair_order import AdoptionLog, read_order


@pytest.mark.parametrize('samples, expected', [
    ([(0, 0), (None, None), (0, 0)], 0),
    ([(0, 0), (0, 1), (0, 0)], 2),
    ([(None, 0), (0, None)], None),
])
def test_only_held_zero_is_backdated(monkeypatch: pytest.MonkeyPatch, samples: list,
                                     expected: int | None) -> None:
    fake = SimpleNamespace(read_side=lambda img, side: (img[side=='2P'], 1))
    monkeypatch.setattr('src.phase_j.live_file_startup_zero.ScoreOcr.load_default', lambda: fake)
    seen = []
    worker = HeldZeros(seen.append)
    for i, image in enumerate([*samples, (0, 0), (0, 0)]):
        worker.record(SimpleNamespace(input_id=i, pts=i, media_sec=i/30, time_base='1/30',
                                      epoch=0, game_idx=1, published=i>=len(samples)), image)
    assert len(seen)==1 and seen[0].first_public_id==len(samples) and seen[0].zero_id==expected


def test_zero_from_previous_epoch_is_not_assigned(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = SimpleNamespace(read_side=lambda img, side: (0, 1))
    monkeypatch.setattr('src.phase_j.live_file_startup_zero.ScoreOcr.load_default', lambda: fake)
    events = []
    worker = HeldZeros(events.append)
    worker.record(SimpleNamespace(input_id=0, pts=0, media_sec=0., epoch=0, published=False), True)
    worker.record(SimpleNamespace(input_id=1, pts=1, media_sec=1/30, epoch=1, published=True,
                                  game_idx=1, time_base='1/30'), True)
    assert events[0].zero_id is None and events[0].zero_observations==0


def test_discard_is_not_replayed(tmp_path: Path) -> None:
    path=tmp_path/'record.jsonl'
    log=AdoptionLog(path)
    log.discard(4,6,5,1,'generation_reset')
    log.write(8,10,2,'input')
    log.finish(10, dict(invalidated=1))
    assert list(read_order(path))==[8]

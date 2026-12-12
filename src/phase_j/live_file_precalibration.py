"""読み手の独立した先読みで同じ動画の較正だけを作る。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable

from src.async_match_end_pair import close_pair_worker
from .live_device import DeviceConfig


@dataclass(frozen=True)
class ProbeConfig(DeviceConfig):
    directory: Path = Path('.')

    @property
    def calibration_path(self) -> Path:
        return self.directory / 'profile.json'


def start_when_playing(session: Any, result: Any, image: Any) -> None:
    if not result.is_match_active or getattr(result, 'match_end_locked', False):
        return
    verifier = session.source.active_source.screen_verifier
    base = getattr(verifier, 'base', verifier)
    # 組Eのforce_in_matchだけでは開始の証拠にならない。両側の現在の得点表示を要求。
    scores = tuple(base.score.read_side(image, side)[0] for side in ('1P', '2P'))
    if getattr(session, 'file_guard_resume', False):
        if scores != (0, 0) or (result.p1.score, result.p2.score) != scores:
            return
    if None in scores:
        return
    session.warmup = session.file_calibration[0]
    session.file_calibration = None


class Ready(Exception):
    pass


def prepare(path: Path, config_path: Path, config: DeviceConfig, factory: Callable) -> Any:
    from .live_file_replay import _play
    probe = factory()
    session = None
    zero_epoch: int | None = None

    def opened(value: Any) -> None:
        nonlocal session
        session = value

    def observe(row: Any, frame: Any, notice: Any) -> None:
        nonlocal zero_epoch
        if notice is not None:
            result = notice.evaluation_result()
            if (result.is_match_active and not getattr(result, 'match_end_locked', False)
                    and (result.p1.score, result.p2.score) == (0, 0)):
                zero_epoch = row.epoch
        if session.warmup.ready:
            raise Ready()

    try:
        with TemporaryDirectory() as folder:
            isolated = ProbeConfig(**asdict(config), directory=Path(folder))
            try:
                _play(path, probe, config_path, isolated, lambda _: None, observe, Fraction(0),
                      None, None, None, None, None, False, None, None, probe=opened)
            except Ready:
                if zero_epoch != session.epoch:
                    return None
                warm = session.warmup
                warm.device = config
                return warm, warm.calibrator.get_per_video_ranges()
            return None
    finally:
        close_pair_worker(probe)

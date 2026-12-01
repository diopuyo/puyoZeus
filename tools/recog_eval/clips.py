"""eval_clips の区間と、今日の5窓を使う軽い組。"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from .storage import file_sha, read_json

QUICK_SECONDS = 30.0
# 順に連鎖離脱・位置ずれ・得点読み・大連鎖・試合終端の確認候補。
QUICK = (
    ('video_39_01', 'cancellation_candidate', '連鎖途中の離脱'),
    ('video_oiu_znpv2drJb48_01', 'chain_start', '位置のずれ'),
    ('video_c134_01', 'large_chain_10plus', '大連鎖'),
    ('video_c121_01', 'cancellation_candidate', '得点の読み違い'),
    ('video_oiu_4YqJFTdFhrE_01', 'winner_screen_candidate', '試合の終わり'),
)


def catalog(root: Path) -> dict[str, dict]:
    path = root / 'index.json'
    if path.exists():
        value = read_json(path)
        entries = value if isinstance(value, list) else value['clips']
        return {entry['name']: entry for entry in entries}
    return {p.parent.name: read_json(p) for p in sorted(root.glob('*/meta.json'))}


def select(root: Path, clip: str | None, group: str | None) -> list[dict]:
    entries = catalog(root)
    if clip:
        names = [(clip, None, None)]
    elif group == 'quick':
        names = list(QUICK)
    else:
        if not (root / 'index.json').exists():
            names = [(name, None, None) for name, _, _ in QUICK]
        else:
            names = [(name, None, None) for name in sorted(entries)]
    result = []
    for name, kind, purpose in names:
        if name not in entries:
            raise FileNotFoundError(f'主入力なし: {name} (1/{len(names)})')
        entry = dict(entries[name], name=name, start_seconds=0.0)
        entry['end_seconds'] = float(entry['duration_seconds'])
        if group == 'quick':
            events = [e for e in entry.get('frames', []) if e['kind'] == kind]
            events = events or [e for e in entry.get('annotation_candidates', []) if e['kind'] == kind]
            anchor = float(events[0]['clip_seconds']) if events else entry['end_seconds'] / 2
            entry['start_seconds'] = max(0, min(anchor - QUICK_SECONDS / 2,
                                               entry['end_seconds'] - QUICK_SECONDS))
            entry['end_seconds'] = entry['start_seconds'] + QUICK_SECONDS
            entry.update(purpose=purpose, coverage_status='候補・誤認識の正解ラベル未付与')
        result.append(entry)
    return result


def verify(root: Path, entry: dict) -> dict:
    path = root / entry['name'] / 'clip.mp4'
    actual = file_sha(path)
    if actual != entry['clip_sha256']:
        raise ValueError(f'切り抜きSHA不一致: {entry["name"]} (1/1)')
    fps = float(Fraction(str(entry['fps'])))
    if abs(fps - 30) > 0.01 and abs(fps - 60) > 0.01:
        raise ValueError(f'台の対応外のfps: {fps}')
    return dict(entry, path=str(path.resolve()), fps_value=fps, clip_sha256=actual)

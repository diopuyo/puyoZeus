"""終了判定の照合元と採用先。時刻は各入力のメディア時計を使う。"""
from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

from .live_source import RECOGNITION_HZ


class AdoptionLog:
    def __init__(self, path: Path, media: dict | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf8') as stream:
            stream.write(json.dumps(dict(format='pair-order-v1', media=media))+'\n')
        self.path = path

    def discard(self, source: int, planned: int | None, at: int, generation: int, reason: str) -> None:
        with self.path.open('a', encoding='utf8') as stream:
            stream.write(json.dumps(dict(source=source, adopted=None, planned=planned,
                                         discarded_at=at, generation=generation, discard_reason=reason))+'\n')

    def finish(self, last_input: int, counts: dict[str, int]) -> None:
        with self.path.open('a', encoding='utf8') as stream:
            stream.write(json.dumps(dict(last_input=last_input, counts=counts))+'\n')

    def write(self, source: int, adopted: int, generation: int, stage: str) -> None:
        with self.path.open('a', encoding='utf8') as stream:
            stream.write(json.dumps(dict(source=source, adopted=adopted,
                                         generation=generation, stage=stage))+'\n')


def saver_path(saver: Any) -> Path:
    return saver.journal.root / ('pair_order_'+uuid4().hex+'.jsonl')


def _write_live(log: AdoptionLog, source: float, stamp: float, generation: int) -> None:
    log.write(round(source*RECOGNITION_HZ), round(stamp*RECOGNITION_HZ), generation, 'update')


def attach_live(session: Any) -> None:
    detector = getattr(session.pipe, '_match_end_detector', None)
    if not hasattr(detector, 'on_adopt') or getattr(detector, 'file_order', False):
        return
    saver = getattr(session, 'training_saver', None)
    if saver is None and not session._pair_log_path:
        return
    if session._pair_log is None:
        path = (Path(session._pair_log_path) if session._pair_log_path else
                saver_path(saver))
        session._pair_log = AdoptionLog(path)
    if detector.on_adopt is None:
        detector.on_adopt = partial(_write_live, session._pair_log)


def read_order(path: Path, media: dict | None = None) -> dict[int, dict]:
    with path.open(encoding='utf8') as stream:
        header = json.loads(stream.readline())
        if media is not None and header.get('media') is not None and media != header['media']:
            raise ValueError('終了判定記録の映像または再生範囲が違います')
        if header.get('format') != 'pair-order-v1':
            raise ValueError('終了判定記録の版が違います')
        rows = [json.loads(line) for line in stream]
    last_input = None
    if rows and 'last_input' in rows[-1]:
        last_input = rows.pop()['last_input']
    elif header.get('media') is not None:
        raise ValueError('終了判定の記録が完了していません')
    previous = -1
    result = {}
    for row in rows:
        source, adopted = row['source'], row['adopted']
        if adopted is None and row.get('discard_reason') in ('generation_release', 'generation_reset'):
            continue
        if not (0 <= source <= adopted and previous < adopted and source not in result
                and row['stage'] in ('update', 'input')):
            raise ValueError('終了判定記録の入力順が不正です')
        if last_input is not None and adopted > last_input:
            raise ValueError('終了後の入力IDが記録されています')
        previous = adopted
        result[source] = row
    return result

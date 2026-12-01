"""保存した入力と事前状態で、連鎖追跡の判断だけを再実行する。"""
from __future__ import annotations

from contextlib import contextmanager
import gzip
import pickle
from pathlib import Path
import time
from typing import Any, Iterator
from unittest.mock import patch

from .storage import canonical, plain, validate_run, write_json


@contextmanager
def record_logic(path: Path) -> Iterator[dict]:
    from src.chain_detector import VideoChainTracker
    original = VideoChainTracker.update
    stats = dict(calls=0, frame=None)
    with gzip.open(path, 'wb', compresslevel=1) as stream:
        def update(owner: Any, *args: Any, **kwargs: Any) -> Any:
            # 製品側が外から変更する残おじゃま等も含め、各呼出の事前状態を保存。
            before = pickle.dumps((owner, args, kwargs), protocol=pickle.HIGHEST_PROTOCOL)
            result = original(owner, *args, **kwargs)
            pickle.dump((stats['frame'], before, plain(result)), stream, protocol=pickle.HIGHEST_PROTOCOL)
            stats['calls'] += 1
            return result
        with patch.object(VideoChainTracker, 'update', update):
            yield stats


def replay(directory: Path, output: Path) -> dict:
    validate_run(directory)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    count, mismatch = 0, []
    # 自分で生成し、SHAを検証済みのローカル保存物専用。外部pickleは入力しない。
    with gzip.open(directory / 'logic.pkl.gz', 'rb') as stream:
        while True:
            try:
                frame, before, expected = pickle.load(stream)
            except EOFError:
                break
            owner, args, kwargs = pickle.loads(before)
            actual = plain(owner.update(*args, **kwargs))
            if canonical(actual) != canonical(expected):
                mismatch.append(dict(call=count, frame=frame, expected=expected, actual=actual))
            count += 1
    result = dict(scope='VideoChainTracker.update の保存入力による独立呼出再生',
                  calls=count, mismatches=len(mismatch), first_mismatches=mismatch[:5],
                  seconds=time.perf_counter() - started,
                  full_pipeline_equivalence=False)
    write_json(output / 'logic_result.json', result)
    return result

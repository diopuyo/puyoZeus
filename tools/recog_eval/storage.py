"""保存形式・内容ハッシュ。完了印のない実行を再利用しない。"""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterator

SCHEMA = 1
HASH_CHUNK = 1024 * 1024


def plain(value: Any) -> Any:
    import numpy as np
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(plain(v) for v in value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, '_grid'):
        return plain(value._grid)
    if type(value).__name__ == 'ProbabilisticBoard':
        return plain(value._cells)
    if is_dataclass(value):
        return {f.name: plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    raise TypeError(f'未対応の保存型: {type(value)}')


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(HASH_CHUNK), b''):
            result.update(chunk)
    return result.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def rows(path: Path) -> Iterator[dict]:
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def validate_run(directory: Path) -> dict:
    manifest = read_json(directory / 'complete.json')
    for name, expected in manifest['files'].items():
        if file_sha(directory / name) != expected:
            raise ValueError(f'保存物SHA不一致: {name} (1/1)')
    count = sum(1 for _ in rows(directory / 'observations.jsonl.gz'))
    if count != manifest['frames']:
        raise ValueError(f'保存件数不一致: {count}/{manifest["frames"]}')
    return manifest

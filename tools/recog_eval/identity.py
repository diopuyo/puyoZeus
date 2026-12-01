"""コード・モデル・全引数をキャッシュのキーに含める。"""
from __future__ import annotations

import importlib.metadata
from pathlib import Path
import platform
import subprocess

from .storage import SCHEMA, digest, file_sha

CODE_DIRS = ('src', 'scripts', 'tools/recog_eval')
ASSET_DIRS = ('models', 'config')
DEPENDENCIES = ('numpy', 'opencv-python', 'torch', 'onnxruntime', 'Pillow')


def tree_hash(root: Path, directories: tuple[str, ...], suffix: str = '*') -> dict:
    files = {}
    for directory in directories:
        for path in sorted((root / directory).rglob(suffix)):
            if path.is_file() and '__pycache__' not in path.parts:
                files[path.relative_to(root).as_posix()] = file_sha(path)
    return dict(sha256=digest(files), files=files)


def environment_identity(repo: Path, app: Path) -> dict:
    revision = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    dependencies = {}
    for name in DEPENDENCIES:
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name] = 'not-installed'
    return dict(commit=revision, code=tree_hash(repo, CODE_DIRS, '*.py'),
                assets=tree_hash(app, ASSET_DIRS), platform=platform.platform(),
                python=platform.python_version(), dependencies=dependencies)


def cache_identity(clip: dict, settings: dict, environment: dict, cpus: int) -> dict:
    return dict(schema=SCHEMA, clip_sha256=clip['clip_sha256'],
                start=clip['start_seconds'], end=clip['end_seconds'], fps=clip['fps_value'],
                decoder_sha256=clip.get('decoder_sha256'),
                settings=settings, environment=environment, cpus=cpus)

"""126648e2 のジョブ台と同じ配布入口から全引数を解決する。"""
from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path
import sys
from typing import Any
from unittest.mock import patch

from .storage import plain, read_json, write_json


def capture_kwargs(original: Any, arguments: tuple, keywords: dict) -> dict:
    bound = inspect.signature(original).bind(*arguments, **keywords)
    bound.apply_defaults()
    namespace = dict(original.__globals__, **bound.arguments)
    body = ast.parse(inspect.getsource(original)).body[0].body
    start = next(i for i, n in enumerate(body) if isinstance(n, ast.Assign)
                 and ast.unparse(n.targets[0]) == '_production_recognition_kwargs')
    end = next(i for i, n in enumerate(body) if isinstance(n, ast.Assign)
               and ast.unparse(n.targets[0]) == 'pipe')
    exec(compile(ast.Module(body=body[start:end], type_ignores=[]), '<config>', 'exec'), namespace)
    call = body[end].value
    call.func = ast.Name(id='_capture_kwargs', ctx=ast.Load())
    namespace['_capture_kwargs'] = lambda **kw: kw
    return eval(compile(ast.fix_missing_locations(ast.Expression(call)), '<config>', 'eval'), namespace)


def resolve(app: Path, output: Path, config: str) -> dict:
    from src.production_config import RELEASE_LIVE_ENV_DEFAULTS
    overrides = {} if config in ('release', '配布の既定') else read_json(Path(config).resolve())
    unknown = overrides.keys() - {'environment', 'kwargs', 'user_config'}
    if unknown:
        raise ValueError(f'設定の未知の区分: {sorted(unknown)}')
    for key in list(os.environ):
        if key.startswith('PUYO_'):
            del os.environ[key]
    os.environ.update(RELEASE_LIVE_ENV_DEFAULTS)
    os.environ.update({str(k): str(v) for k, v in overrides.get('environment', {}).items()})
    os.chdir(app)
    from src.phase_j.release_config import release_user_config
    from src.phase_j.launcher import parse_user_config, build_pipeline_config
    data = release_user_config(dict(source='dshow', device_name='OBS Virtual Camera',
        device_index=0, output_dir=str(output), **overrides.get('user_config', {})), app)
    resolved = build_pipeline_config(parse_user_config(data, app, allow_video=True))
    resolved['status'] = str(app / 'config/live_evaluation.json')
    path = output / 'release_config.json'
    write_json(path, resolved)
    kwargs = resolve_command(path)
    from src.phase_j.live_speed import recognition_config
    kwargs = recognition_config(kwargs, live_input=True)
    kwargs.update(overrides.get('kwargs', {}))
    for key in ('PUYO_LIVE_SCREEN_ERROR_OUTPUT', 'PUYO_LIVE_CAPTURE_RECONNECT_OUTPUT'):
        os.environ[key] = str(output.parent / 'runtime_diagnostics')
    from src.recognition_pipeline import RecognitionPipeline
    effective = inspect.signature(RecognitionPipeline.load_default).bind(**kwargs)
    effective.apply_defaults()
    return dict(kwargs=kwargs, effective=plain(dict(effective.arguments)), overrides=overrides, source='device',
                environment={k: v for k, v in os.environ.items() if k.startswith('PUYO_')})


def resolve_command(path: Path) -> dict:
    from scripts import run_live_pipeline_20260928 as live
    from scripts import visualize_advantage_overlay as overlay
    with patch.object(sys, 'argv', ['recog-eval', '--config', str(path)]):
        options = live.parse_args()
    options.no_render = True
    calls = []
    original = overlay.generate
    with patch.object(sys, 'argv', ['recog-eval', *live.build_command(options)]):
        with patch.object(overlay, 'generate', lambda *a, **kw: calls.append((a, kw))):
            overlay.main()
    if len(calls) != 1:
        raise ValueError(f'配布入口の呼出件数不一致: {len(calls)}/1')
    return capture_kwargs(original, *calls[0])


def create(settings: dict) -> Any:
    import random
    import numpy as np
    import torch
    from src.phase_j.live_cpu import apply_runtime
    from src.phase_j.live_obs_prepare import prepare_recognition
    from src.recognition_pipeline import RecognitionPipeline
    from scripts.run_e3_exchange_eval_20260926 import SEED
    apply_runtime('recognition')
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    pipe = RecognitionPipeline.load_default(**settings['kwargs'])
    prepare_recognition(pipe)
    from .video_clock import install
    install(pipe)
    from .resources import restrict
    execution = settings.get('execution', {'cpus': 4, 'cpu_offset': 0})
    pipe._recog_eval_affinity = restrict(execution['cpus'], execution['cpu_offset'])
    return pipe

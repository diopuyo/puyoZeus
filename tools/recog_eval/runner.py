"""実認識とキャッシュの検収。保存が完了した後だけキーを公開する。"""
from __future__ import annotations

from argparse import Namespace
from contextlib import ExitStack, nullcontext
import gzip
import hashlib
from pathlib import Path
import time
import uuid

from . import clips, frames, identity, resources, runtime
from .logic import record_logic
from .storage import digest, file_sha, plain, read_json, rows, validate_run, write_json
from .vision import VisionRecorder

RESOURCE_INTERVAL = 300
SAMPLE_FRAMES = 3


def observe(pipe: object, index: int, stamp: float, image: object) -> dict:
    from src.phase_j.live_bridge import recognize
    from src.phase_j.live_source import CapturedFrame
    now = time.perf_counter()
    clock = getattr(pipe, '_recog_eval_pair_clock', None)
    with clock.frame(stamp) if clock is not None else nullcontext():
        notice = recognize(pipe, CapturedFrame(index, stamp, now, now, image))
    milliseconds = (time.perf_counter() - now) * 1000
    result = plain(notice.result())
    details = [pipe._score_ocr.read_side_detail(image, side) for side in ('1P', '2P')]
    formulas = [pipe._score_ocr.read_formula_side(image, side, detail[2], detail[3])
                for side, detail in zip(('1P', '2P'), details)]
    legacy = getattr(pipe, '_score_roi_alignment', None)
    align = getattr(pipe._score_ocr, '_auto_align', None)
    accum = [getattr(pipe, '_formula_accum_' + side, None) for side in ('1p', '2p')]
    return dict(index=index, t=stamp, decoded_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                result=result, packet=plain(notice.b3), pipeline=plain(notice.pipeline),
                active_chain=plain([getattr(pipe, '_active_chain_' + side, None) for side in ('1p', '2p')]),
                formula_accum=[dict(step_count=getattr(a, 'step_count', None),
                                    total_power=getattr(a, 'total_power', None)) for a in accum],
                formulas=plain(formulas), score_details=plain(details),
                score_roi_alignment=plain(legacy.status()) if legacy is not None else None,
                ocr_auto_align=plain(align.status()) if align is not None else None,
                pipeline_formula_reads=plain([getattr(pipe, '_formula_last_read_' + side, None)
                                             for side in ('1p', '2p')]),
                effective_region_offsets=plain(pipe._score_ocr._region_offsets),
                recognition_ms=milliseconds, recognition_seconds=milliseconds / 1000)


def comparable(row: dict) -> dict:
    excluded = ('recognition_ms', 'recognition_seconds', 'vision', 'ocr_auto_align')
    return {key: value for key, value in row.items() if key not in excluded}


def execute(clip: dict, settings: dict, output: Path) -> dict:
    from src.phase_j.live_b3 import close_capture
    pipe = runtime.create(settings)
    first, last, stride = frames.bounds(clip)
    from src.continuity_idle_close import configure_chain_input_stride
    configure_chain_input_stride(pipe, stride)
    expected = len(range(first, last, stride))
    count, started = 0, time.perf_counter()
    try:
        with ExitStack() as stack:
            stream = stack.enter_context(gzip.open(output / 'observations.jsonl.gz', 'wt',
                                                   encoding='utf-8', compresslevel=1))
            tracing = settings.get('execution', {}).get('record_traces', True)
            trace = stack.enter_context(record_logic(output / 'logic.pkl.gz')) if tracing else dict(calls=0)
            vision = stack.enter_context(VisionRecorder(pipe)) if tracing else None
            for index, stamp, image in frames.frames(clip):
                if count % RESOURCE_INTERVAL == 0:
                    resources.check()
                trace['frame'] = index
                row = observe(pipe, index, stamp, image)
                row['vision'] = vision.take() if vision is not None else {}
                stream.write(__import__('json').dumps(row, ensure_ascii=False) + '\n')
                count += 1
    finally:
        close_capture(pipe)
        detector = getattr(pipe, '_match_end_detector', None)
        if hasattr(detector, 'close'):
            detector.close()
    if count == 0:
        raise RuntimeError(f'主入力を1コマも読めない: 0/{expected}')
    return dict(frames=count, expected=expected, missing_tail=expected-count,
                seconds=time.perf_counter()-started, logic_calls=trace['calls'],
                affinity=pipe._recog_eval_affinity)


def check_hit(directory: Path, clip: dict, settings: dict, audit: Path) -> dict:
    from src.phase_j.live_b3 import close_capture
    manifest = validate_run(directory)
    # 状態を途中から空で再開しない。先頭の連続標本を同じ初期状態で再計算する。
    expected = []
    for row in rows(directory / 'observations.jsonl.gz'):
        expected.append(row)
        if len(expected) == SAMPLE_FRAMES:
            break
    pipe = runtime.create(settings)
    started, differences, count = time.perf_counter(), [], 0
    try:
        with VisionRecorder(pipe) as vision:
            for (index, stamp, image), saved in zip(frames.frames(clip), expected):
                actual = observe(pipe, index, stamp, image)
                actual['vision'] = vision.take()
                if comparable(actual) != comparable(saved) or actual['vision'] != saved['vision']:
                    differences.append(index)
                count += 1
    finally:
        close_capture(pipe)
    result = dict(cache_hit=True, checked=count, denominator=len(expected),
                  mismatches=len(differences), mismatch_indices=differences,
                  seconds=time.perf_counter()-started, run=str(directory))
    write_json(audit / 'cache_check.json', result)
    if differences or count != len(expected) or count == 0:
        raise RuntimeError(f'キャッシュ照合不一致: {len(differences)}/{len(expected)}、復号{count}')
    return result


def run_clip(args: Namespace, clip: dict, settings: dict, environment: dict) -> dict:
    key_data = identity.cache_identity(clip, settings, environment, args.cpus)
    key = digest(key_data)
    destination = args.cache / key
    audit = args.output / clip['name']
    audit.mkdir()
    if (destination / 'complete.json').exists():
        return check_hit(destination, clip, settings, audit)
    # 前回の不完了ディレクトリを上書きしない。
    if destination.exists():
        raise RuntimeError(f'不完了の同じキーあり: {destination}')
    work = args.cache / (key + '.partial-' + uuid.uuid4().hex)
    work.mkdir()
    write_json(work / 'identity.json', key_data)
    write_json(work / 'clip.json', clip)
    write_json(work / 'settings.json', settings)
    result = execute(clip, settings, work)
    files = {p.name: file_sha(p) for p in work.iterdir() if p.is_file()}
    write_json(work / 'complete.json', dict(result, key=key, files=files))
    work.rename(destination)
    result.update(cache_hit=False, run=str(destination))
    write_json(audit / 'run.json', result)
    return result


def run(args: Namespace) -> dict:
    repo = Path(__file__).resolve().parents[2]
    for field in ('app_root', 'output', 'clips_root', 'cache'):
        setattr(args, field, getattr(args, field).resolve())
    if args.config not in ('release', '配布の既定'):
        args.config = str(Path(args.config).resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    selected = clips.select(args.clips_root, args.clip, args.set)
    for clip in selected:
        if args.start is not None:
            clip['start_seconds'] = args.start
        if args.seconds is not None:
            clip['end_seconds'] = clip['start_seconds'] + args.seconds
        if not 0 <= clip['start_seconds'] < clip['end_seconds'] <= clip['duration_seconds']:
            raise ValueError('区間の範囲外')
    selected = [clips.verify(args.clips_root, c) for c in selected]
    if args.decoder_site:
        decoder = args.decoder_site.resolve()
        decoder_hash = identity.tree_hash(decoder, ('cv2',))['sha256']
        selected = [dict(c, decoder_site=str(decoder), decoder_sha256=decoder_hash) for c in selected]
    write_json(args.output / 'selected.json', selected)
    settings = runtime.resolve(args.app_root, args.output, args.config)
    settings['execution'] = dict(cpus=args.cpus, cpu_offset=args.cpu_offset,
                                 record_traces=not getattr(args, 'no_traces', False))
    write_json(args.output / 'settings.json', settings)
    if args.resolve_only:
        return dict(resolved=True, clips=len(selected), kwargs=len(settings['kwargs']))
    resources.check()
    affinity = resources.restrict(args.cpus, args.cpu_offset)
    environment = identity.environment_identity(repo, args.app_root)
    write_json(args.output / 'environment.json', dict(environment, affinity=affinity))
    with resources.replay_lock(args.cache, args.machine):
        results = [run_clip(args, clip, settings, environment) for clip in selected]
    write_json(args.output / 'runs.json', results)
    return dict(runs=results)

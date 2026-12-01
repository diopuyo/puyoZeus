"""PC2専用。区間ごとに別プロセスで回し、終了コードを集約する。"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from queue import SimpleQueue

from .clips import select
from .storage import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description='PC2専用の区間別並列実行')
    parser.add_argument('--machine', choices=('pc2',), required=True)
    parser.add_argument('--clips-root', type=Path, required=True)
    parser.add_argument('--app-root', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--set', choices=('quick', 'full'), default='quick')
    parser.add_argument('--config', default='release')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--cpus', type=int, default=4)
    parser.add_argument('--decoder-site', type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError('workers は1以上')
    args.output.mkdir(parents=True, exist_ok=False)
    entries = select(args.clips_root, None, args.set)
    slots = SimpleQueue()
    for slot in range(args.workers):
        slots.put(slot)

    def execute(clip: dict) -> dict:
        slot = slots.get()
        bootstrap = ("import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); "
                     "runpy.run_module('tools.recog_eval',run_name='__main__')")
        command = [sys.executable, '-c', bootstrap, str(Path(__file__).resolve().parents[2]),
            'run', '--clip', clip['name'],
            '--clips-root', str(args.clips_root), '--app-root', str(args.app_root),
            '--cache', str(args.cache), '--output', str(args.output / clip['name']),
            '--machine', 'pc2', '--config', args.config, '--cpus', str(args.cpus),
            '--cpu-offset', str(slot*args.cpus),
            '--start', str(clip['start_seconds']),
            '--seconds', str(clip['end_seconds']-clip['start_seconds'])]
        if args.decoder_site:
            command += ['--decoder-site', str(args.decoder_site.resolve())]
        with (args.output / (clip['name']+'.log')).open('w', encoding='utf-8') as stream:
            try:
                code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode
            finally:
                slots.put(slot)
        return dict(clip=clip['name'], returncode=code)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(execute, entries))
    write_json(args.output / 'parallel.json', results)
    raise SystemExit(int(any(item['returncode'] for item in results)))


if __name__ == '__main__':
    main()

"""python -m tools.recog_eval の入口。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_ROOT = Path('D:/puyo_analyzer/eval_clips')
DEFAULT_CACHE = Path('D:/puyo_analyzer/recog_eval_cache')


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description='配信設定の認識評価')
    commands = root.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run')
    group = run.add_mutually_exclusive_group(required=True)
    group.add_argument('--clip')
    group.add_argument('--set', choices=('quick', 'full'))
    run.add_argument('--clips-root', type=Path, default=DEFAULT_ROOT)
    run.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    run.add_argument('--app-root', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--config', default='release')
    run.add_argument('--cpus', type=int, default=4)
    run.add_argument('--cpu-offset', type=int, default=0)
    run.add_argument('--decoder-site', type=Path)
    run.add_argument('--machine', choices=('pc1', 'pc2'), default='pc1')
    run.add_argument('--start', type=float)
    run.add_argument('--seconds', type=float)
    run.add_argument('--resolve-only', action='store_true')
    run.add_argument('--no-traces', action='store_true', help='画像読取・内部pickle計装を外して認識時間を測る')
    compare = commands.add_parser('compare')
    compare.add_argument('before', type=Path)
    compare.add_argument('after', type=Path)
    compare.add_argument('--output', type=Path, required=True)
    logic = commands.add_parser('replay-logic')
    logic.add_argument('run', type=Path)
    logic.add_argument('--output', type=Path, required=True)
    review = commands.add_parser('review')
    review.add_argument('run', type=Path)
    review.add_argument('--output', type=Path, required=True)
    review.add_argument('--count', type=int, default=8)
    return root


def main() -> None:
    args = parser().parse_args()
    if args.command == 'run':
        from .runner import run
        result = run(args)
    elif args.command == 'compare':
        from .metrics import compare
        result = compare(args.before.resolve(), args.after.resolve(), args.output.resolve())
    elif args.command == 'replay-logic':
        from .logic import replay
        result = replay(args.run.resolve(), args.output.resolve())
    else:
        from .review import review
        result = review(args.run.resolve(), args.output.resolve(), args.count)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

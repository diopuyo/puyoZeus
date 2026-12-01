"""正解ラベルと規則の疑いを混同せず、母数つきで比べる。"""
from __future__ import annotations

from collections import Counter
import csv
from itertools import zip_longest
from pathlib import Path
from typing import Iterator

from .storage import read_json, rows, validate_run, write_json

SIDES = ('p1', 'p2')
RULE_NAMES = ('score_decrease', 'formula_product', 'chain_exit',
              'completion_while_formula_visible', 'formula_steps_exceed_chain', 'valid_formula',
              'score_available', 'score_pairs_available', 'chain_frames')


def formula(row: dict, side: int) -> dict:
    value = row.get('formulas', [None, None])[side]
    return value or {}


def suspicion(row: dict, previous: dict | None, side: int) -> list[str]:
    current = row['result'][SIDES[side]]
    before = previous['result'][SIDES[side]] if previous else {}
    flags = []
    score, old_score = current.get('score'), before.get('score')
    if score is not None and old_score is not None and score < old_score:
        flags.append('score_decrease')
    f = formula(row, side)
    if f.get('valid') and f.get('left') is not None and f.get('right') is not None:
        if f['left'] * f['right'] != f.get('product'):
            flags.append('formula_product')
    if before.get('state') == 'CHAIN' and current.get('state') != 'CHAIN':
        flags.append('chain_exit')
        if f.get('valid'):
            flags.append('completion_while_formula_visible')
    chain = (row.get('active_chain') or [None, None])[side] or {}
    steps = (row.get('formula_accum') or [{}, {}])[side].get('step_count')
    if steps is not None and chain.get('chain_count') is not None and steps > chain['chain_count']:
        flags.append('formula_steps_exceed_chain')
    return flags


def scan(directory: Path) -> Iterator[tuple[dict, list[list[str]]]]:
    previous = None
    for row in rows(directory / 'observations.jsonl.gz'):
        yield row, [suspicion(row, previous, side) for side in range(len(SIDES))]
        previous = row


def simulate_event(event: dict) -> bool | None:
    board = event.get('before_board')
    if board is None or any(cell == 10 for line in board for cell in line):
        return None
    from src.board import Board
    from src.chain import ChainSimulator
    actual = ChainSimulator().simulate(Board.from_list(board))
    return actual.chain_count == event['chain_count']


def summary(directory: Path) -> dict:
    import numpy as np
    counts, chains, times = Counter(dict.fromkeys(RULE_NAMES, 0)), Counter(), []
    unique, simulation = set(), Counter(correct=0, unknown=0, error=0)
    previous = None
    for row, flags in scan(directory):
        counts['frames'] += 1
        times.append(row['recognition_ms'])
        for side, name in enumerate(SIDES):
            counts.update(flags[side])
            counts['valid_formula'] += bool(formula(row, side).get('valid'))
            counts['score_available'] += row['result'][name].get('score') is not None
            counts['chain_frames'] += row['result'][name].get('state') == 'CHAIN'
            if previous is not None:
                counts['score_pairs_available'] += all(r['result'][name].get('score') is not None
                                                       for r in (previous, row))
            event = row['result'][name].get('chain_event')
            if event and (side, event['trigger_sec']) not in unique:
                unique.add((side, event['trigger_sec']))
                chains[str(event['chain_count'])] += 1
                match = simulate_event(event)
                simulation['unknown' if match is None else 'correct' if match else 'error'] += 1
        previous = row
    count = counts['frames']
    return dict(counts=dict(counts), denominators=dict(frames=count, side_frames=count*len(SIDES),
                score_pairs=counts['score_pairs_available'], events=len(unique)),
                chain_counts=dict(chains), prefire_simulation=dict(simulation),
                timing_ms=dict(mean=float(np.mean(times)) if times else None,
                    p50=float(np.percentile(times, 50)) if times else None,
                    p95=float(np.percentile(times, 95)) if times else None),
                visual_truth=dict(correct=0, unknown=count*len(SIDES), error=0),
                note='規則の印は候補。試合境界の得点リセットも含む。再現一致は目視正解とは別。')


def aligned(before: Path, after: Path) -> Iterator[tuple[dict, dict]]:
    names = ('index', 't', 'decoded_sha256')
    for index, (a, b) in enumerate(zip_longest(rows(before / 'observations.jsonl.gz'),
                                             rows(after / 'observations.jsonl.gz'))):
        if a is None or b is None:
            raise ValueError(f'比較件数不一致: 対応済み{index}コマ、片側に追加あり')
        failed = [name for name in names if a[name] != b[name]]
        if failed:
            raise ValueError(f'比較条件が偽: {failed}、対応済み{index}コマ、現在1/1コマ不一致')
        yield a, b


def compare(before: Path, after: Path, output: Path) -> dict:
    validate_run(before)
    validate_run(after)
    a, b = read_json(before / 'identity.json'), read_json(after / 'identity.json')
    if a['clip_sha256'] != b['clip_sha256']:
        raise ValueError('切り抜きSHAの一致が偽 (1/1)')
    output.mkdir(parents=True, exist_ok=False)
    differences, count = Counter(), 0
    for left, right in aligned(before, after):
        count += 1
        differences['ex_packet_frames'] += left['packet'] != right['packet']
        for side in SIDES:
            for key in ('state', 'score', 'chain_event', 'confirmed_board', 'next_pair'):
                differences[key + '_side_frames'] += left['result'][side].get(key) != right['result'][side].get(key)
    report = dict(before=summary(before), after=summary(after), differences=dict(differences),
                  frames=count, side_frames=count*len(SIDES))
    write_json(output / 'comparison.json', report)
    comparison_csv(report, output / 'comparison.csv')
    return dict(output=str(output), frames=count, differences=dict(differences))


def comparison_csv(report: dict, path: Path) -> None:
    count = report['frames']
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['metric', 'before', 'after', 'delta', 'denominator_before', 'denominator_after'])
        for key in sorted(report['before']['counts'].keys() | report['after']['counts'].keys()):
            av, bv = report['before']['counts'].get(key, 0), report['after']['counts'].get(key, 0)
            denominator = count if key == 'frames' else count * len(SIDES)
            writer.writerow([key, av, bv, bv-av, denominator, denominator])
        for key in ('mean', 'p50', 'p95'):
            av, bv = report['before']['timing_ms'][key], report['after']['timing_ms'][key]
            writer.writerow(['recognition_' + key + '_ms', av, bv, bv-av if av is not None else '', count, count])
        for key in ('correct', 'unknown', 'error'):
            av, bv = (report[s]['prefire_simulation'][key] for s in ('before', 'after'))
            denominators = [report[s]['denominators']['events'] for s in ('before', 'after')]
            writer.writerow(['prefire_' + key, av, bv, bv-av, *denominators])
        for key in sorted(report['before']['chain_counts'].keys() | report['after']['chain_counts'].keys()):
            av, bv = (report[s]['chain_counts'].get(key, 0) for s in ('before', 'after'))
            writer.writerow(['chain_count_' + key, av, bv, bv-av,
                report['before']['denominators']['events'], report['after']['denominators']['events']])
        for key, value in report['differences'].items():
            writer.writerow(['difference_' + key, '', '', value, count if key == 'ex_packet_frames' else 2*count,
                             count if key == 'ex_packet_frames' else 2*count])

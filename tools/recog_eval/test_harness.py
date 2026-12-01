"""破損・設定違い・入力違い・規則の誤集計を短い試験で検出する。"""
from __future__ import annotations

from copy import deepcopy
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .clips import select, verify
from .frames import bounds
from .identity import cache_identity
from .metrics import aligned, suspicion
from .resources import replay_lock
from .storage import digest, file_sha, plain, validate_run, write_json


def row() -> dict:
    return dict(index=0, t=0, decoded_sha256='pixels',
        result=dict(p1=dict(score=10, state='CHAIN'), p2=dict(score=None, state='STABLE')),
        formulas=[dict(valid=True, left=40, right=8, product=320), None],
        active_chain=[dict(chain_count=2), None], formula_accum=[dict(step_count=2), {}])


class HarnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def make_run(self, name: str, values: list[dict]) -> Path:
        path = self.root / name
        path.mkdir()
        with gzip.open(path / 'observations.jsonl.gz', 'wt', encoding='utf-8') as stream:
            for value in values:
                stream.write(json.dumps(value) + '\n')
        write_json(path / 'complete.json', dict(frames=len(values),
            files={'observations.jsonl.gz': file_sha(path / 'observations.jsonl.gz')}))
        return path

    def test_cache_key_changes_for_flag(self) -> None:
        clip = dict(clip_sha256='a', start_seconds=0, end_seconds=1, fps_value=30)
        a = cache_identity(clip, {'flag': False}, {'code': 'a'}, 4)
        b = cache_identity(clip, {'flag': True}, {'code': 'a'}, 4)
        self.assertNotEqual(digest(a), digest(b))

    def test_cache_key_changes_for_code(self) -> None:
        clip = dict(clip_sha256='a', start_seconds=0, end_seconds=1, fps_value=30)
        self.assertNotEqual(digest(cache_identity(clip, {}, {'code': 'a'}, 4)),
                            digest(cache_identity(clip, {}, {'code': 'b'}, 4)))

    def test_cache_key_changes_for_window(self) -> None:
        clip = dict(clip_sha256='a', start_seconds=0, end_seconds=1, fps_value=30)
        other = dict(clip, end_seconds=2)
        self.assertNotEqual(digest(cache_identity(clip, {}, {}, 4)),
                            digest(cache_identity(other, {}, {}, 4)))

    def test_canonical_order(self) -> None:
        self.assertEqual(digest(dict(a=1, b=2)), digest(dict(b=2, a=1)))

    def test_hash_corruption_rejected(self) -> None:
        path = self.make_run('run', [row()])
        with (path / 'observations.jsonl.gz').open('ab') as stream:
            stream.write(b'broken')
        with self.assertRaisesRegex(ValueError, 'SHA'):
            validate_run(path)

    def test_count_mismatch_rejected(self) -> None:
        path = self.make_run('run', [row()])
        value = json.loads((path / 'complete.json').read_text())
        value['frames'] = 2
        write_json(path / 'complete.json', value)
        with self.assertRaisesRegex(ValueError, '1/2'):
            validate_run(path)

    def test_complete_manifest(self) -> None:
        self.assertEqual(validate_run(self.make_run('run', [row()]))['frames'], 1)

    def test_incomplete_not_reusable(self) -> None:
        with self.assertRaises(FileNotFoundError):
            validate_run(self.root)

    def test_alignment_pixels_rejected(self) -> None:
        a, b = row(), row()
        b['decoded_sha256'] = 'different'
        with self.assertRaisesRegex(ValueError, 'decoded_sha256'):
            list(aligned(self.make_run('a', [a]), self.make_run('b', [b])))

    def test_alignment_missing_row_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, '件数'):
            list(aligned(self.make_run('a', [row()]), self.make_run('b', [])))

    def test_alignment_success(self) -> None:
        self.assertEqual(len(list(aligned(self.make_run('a', [row()]),
                                         self.make_run('b', [row()])))), 1)

    def test_rules_no_false_flag(self) -> None:
        self.assertEqual(suspicion(row(), row(), 0), [])

    def test_score_decrease(self) -> None:
        value = row()
        value['result']['p1']['score'] = 9
        self.assertEqual(suspicion(value, row(), 0), ['score_decrease'])

    def test_missing_score_not_decrease(self) -> None:
        value = row()
        value['result']['p1']['score'] = None
        self.assertNotIn('score_decrease', suspicion(value, row(), 0))

    def test_formula_product(self) -> None:
        value = row()
        value['formulas'][0]['product'] = 321
        self.assertIn('formula_product', suspicion(value, None, 0))

    def test_chain_exit_with_visible_formula(self) -> None:
        value = row()
        value['result']['p1']['state'] = 'STABLE'
        self.assertEqual(suspicion(value, row(), 0), ['chain_exit', 'completion_while_formula_visible'])

    def test_chain_formula_excess(self) -> None:
        value = row()
        value['formula_accum'][0]['step_count'] = 3
        self.assertEqual(suspicion(value, None, 0), ['formula_steps_exceed_chain'])

    def test_60hz_stride(self) -> None:
        self.assertEqual(bounds(dict(fps_value=60, start_seconds=1, end_seconds=2)), (60, 120, 2))

    def test_plain_preserves_probabilities(self) -> None:
        import numpy as np
        self.assertEqual(plain(dict(a=np.array([0.25, 0.75]), b=frozenset({(1, 2)}))),
                         dict(a=[0.25, 0.75], b=[[1, 2]]))

    def test_clip_sha_rejected(self) -> None:
        (self.root / 'test').mkdir()
        (self.root / 'test' / 'clip.mp4').write_bytes(b'clip')
        with self.assertRaisesRegex(ValueError, 'SHA'):
            verify(self.root, dict(name='test', clip_sha256='wrong', fps='30/1'))

    def test_unknown_clip_not_silently_skipped(self) -> None:
        with self.assertRaises(FileNotFoundError):
            select(self.root, 'missing', None)

    def test_pc1_lock_exclusive(self) -> None:
        with patch('tools.recog_eval.resources.wait_for_legacy_replay'), replay_lock(self.root, 'pc1'):
            with self.assertRaises(FileExistsError):
                with replay_lock(self.root, 'pc1'):
                    pass
        self.assertFalse((self.root / 'PC1_REPLAY.lock').exists())

    def test_saved_chain_inputs_replay(self) -> None:
        import numpy as np
        from src.board import Board
        from src.chain_detector import VideoChainTracker
        from .logic import record_logic, replay
        path = self.make_run('logic_source', [row()])
        tracker = VideoChainTracker()
        grid = np.zeros((13, 6), dtype=np.int8)
        grid[-1, :4] = 1
        with record_logic(path / 'logic.pkl.gz') as stats:
            stats['frame'] = 0
            tracker.update(0, Board.from_list(grid.tolist()))
            stats['frame'] = 1
            event = tracker.update(1, Board.from_list(np.zeros_like(grid).tolist()))
        self.assertIsNotNone(event)
        manifest = json.loads((path / 'complete.json').read_text())
        manifest['files']['logic.pkl.gz'] = file_sha(path / 'logic.pkl.gz')
        write_json(path / 'complete.json', manifest)
        result = replay(path, self.root / 'logic_result')
        self.assertEqual((result['calls'], result['mismatches']), (2, 0))


if __name__ == '__main__':
    unittest.main()

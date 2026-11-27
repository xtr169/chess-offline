import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import chess
import numpy as np
import torch

from offchess.batches import POLICY_FIELDS, Shards
from offchess.encoding import META_DIM, N_ACTIONS, action_id, encode
from offchess.objectives import improved_target
from offchess.reanalysis import reanalysis_target
from offchess.train import atomic_save, continuation_values, main, observed_rows


def game_shard(path, line, trusted=True, poison=False):
    board = chess.Board()
    moves = line.split()
    rows = []
    for index, token in enumerate(moves):
        squares, meta = encode(board)
        move = board.parse_uci(token)
        row = {'s': squares, 'm': meta, 'a': action_id(board, move),
               'legal': [action_id(board, candidate) for candidate in board.legal_moves],
               'z': (2 if board.turn == chess.WHITE else 0) if trusted else -1,
               'end': index == len(moves) - 1, 'remaining': len(moves) - index,
               'material': [0.0 if len(moves) - index >= horizon else np.nan for horizon in (4, 8, 16)],
               'root': chess.STARTING_FEN, 'prefix': ' '.join(moves[:index])}
        board.push(move)
        row['sn'], row['mn'] = encode(board)
        row['reply'] = -1 if row['end'] else action_id(board, board.parse_uci(moves[index + 1]))
        rows.append(row)
    width = max(len(row['legal']) for row in rows) + 1
    for row in rows:
        row['legal'] += [-1] * (width - len(row['legal']))
    arrays = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    arrays['material'] = arrays['material'].astype(np.float32)
    if poison:
        arrays['prefix'] = arrays['prefix'].astype(object)
    np.savez_compressed(path, **arrays)


def dataset(root, poison=False):
    root.mkdir()
    splits = {'train': ['one.npz', 'two.npz'], 'val': ['three.npz', 'four.npz'], 'test': ['five.npz']}
    game_shard(root / 'one.npz', 'e2e4 c7c5 g1f3 d7d6', poison=poison)
    game_shard(root / 'two.npz', 'd2d4 d7d5 c2c4')
    game_shard(root / 'three.npz', 'c2c4 e7e5')
    game_shard(root / 'four.npz', 'b2b3', trusted=False)
    game_shard(root / 'five.npz', 'g1f3 d7d5')
    (root / 'manifest.json').write_text(json.dumps({'version': 1, 'splits': splits}), encoding='utf8')
    return root


def command(*arguments):
    output = io.StringIO()
    with redirect_stdout(output):
        main([str(arg) for arg in arguments])
    return [json.loads(line) for line in output.getvalue().splitlines()]


def checkpoint(directory):
    return torch.load(directory / 'last.pt', map_location='cpu', weights_only=True)


class FixedValue(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scalar = torch.nn.Parameter(torch.tensor(0.375))
        self.inputs = []

    def forward(self, squares, meta):
        if self.training or torch.is_grad_enabled() or (squares == 99).any():
            raise AssertionError('Invalid teacher call or bootstrap across a stop')
        self.inputs.append(meta.detach().clone())
        return {'value': self.scalar.expand(len(meta))}


class FixedPolicy(torch.nn.Module):
    def __init__(self, top):
        super().__init__()
        scores = torch.zeros(N_ACTIONS)
        for rank, identifier in enumerate(top):
            scores[identifier] = 5 - rank
        self.scores = torch.nn.Parameter(scores)
        self.inputs = []

    def forward(self, squares, meta):
        self.inputs.append(meta.detach().clone())
        return {'logits': self.scores.expand(len(squares), -1)}


class TrainingTests(unittest.TestCase):
    def test_numeric_stream_split_and_cursor(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = dataset(Path(temporary) / 'data', poison=True)
            data = Shards(root)
            iterator = data.training(2, seed=17)
            head, cursor = next(iterator)
            self.assertNotIn('prefix', head)
            self.assertNotIn('root', head)

            def signature(stream):
                return [(batch['a'].tolist(), batch['remaining'].tolist(), position)
                        for batch, position in islice(stream, 9)]

            self.assertEqual(signature(iterator), signature(data.training(2, seed=17, cursor=cursor)))
            with self.assertRaises(ValueError):
                next(data.epoch('train', 2, history=True))
            with self.assertRaisesRegex(ValueError, 'restricted to train'):
                next(data.epoch('val', 2, history=True, fields=POLICY_FIELDS))
            path = root / 'manifest.json'
            manifest = json.loads(path.read_text())
            manifest['splits']['test'] = ['./one.npz']
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'Duplicate shard'):
                Shards(root)

    def test_stops_never_enter_bootstrap_and_untrusted_stops_are_removed(self):
        teacher = FixedValue().eval().requires_grad_(False)
        batch = {'end': torch.tensor([True, False, True]), 'z': torch.tensor([2, -1, -1]),
                 'sn': torch.zeros(3, 64, dtype=torch.long), 'mn': torch.zeros(3, META_DIM)}
        batch['sn'][batch['end']] = 99
        values = continuation_values(teacher, batch)
        torch.testing.assert_close(values, torch.tensor([0.0, 0.375, 0.0]))
        self.assertFalse(values.requires_grad)
        self.assertEqual(observed_rows(batch)['z'].tolist(), [2, -1])
        batch['end'].fill_(True)
        self.assertEqual(continuation_values(teacher, batch).tolist(), [0.0] * 3)
        self.assertEqual([len(meta) for meta in teacher.inputs], [1])
        teacher.train()
        with self.assertRaisesRegex(ValueError, 'frozen'):
            continuation_values(teacher, batch)

    def test_reanalysis_rules_perspective_tail_and_frozen_teachers(self):
        board = chess.Board('7k/5K2/6Q1/8/8/8/8/8 w - - 0 1')
        ids, mates, draws, quiet = [], [], [], []
        for move in list(board.legal_moves):
            identifier = action_id(board, move)
            ids.append(identifier)
            board.push(move)
            outcome = board.outcome(claim_draw=False)
            board.pop()
            group = quiet if outcome is None else (draws if outcome.winner is None else mates)
            group.append(identifier)
        top = [mates[0], draws[0], quiet[0]]
        policy = FixedPolicy(top).eval().requires_grad_(False)
        value = FixedValue().eval().requires_grad_(False)
        squares, meta = encode(board)
        meta[9:15] = [0.5, 0.75, 0.4, 0.2, 0.6, 0.3]
        batch = {'root': [board.fen()], 'prefix': [''], 's': torch.as_tensor(squares).long()[None],
                 'm': torch.as_tensor(meta)[None], 'legal': torch.tensor([ids + [-1]]),
                 'a': torch.tensor([quiet[1]]), 'end': torch.tensor([True]), 'z': torch.tensor([2])}
        for elo in (None, 2700):
            value.inputs.clear()
            with patch('offchess.reanalysis.improved_target', wraps=improved_target) as improve:
                target, student_meta = reanalysis_target(policy, value, batch, top_k=3, temperature=0.5,
                                                        child_batch_size=1, target_elo=elo)
            base, scores, selected, _temperature = improve.call_args.args
            self.assertEqual(set(batch['legal'][selected].tolist()), set(top + [quiet[1]]))
            for identifier, expected in ((mates[0], 1), (draws[0], 0), (quiet[0], -0.375), (quiet[1], -0.375)):
                self.assertEqual(scores[0, ids.index(identifier)].item(), expected)
            self.assertTrue(torch.equal(target[~selected], base[~selected]))
            self.assertEqual(target[0, -1].item(), 0.0)
            self.assertAlmostEqual(target.sum().item(), 1.0, places=6)
            self.assertFalse(target.requires_grad)
            self.assertEqual([len(seen) for seen in value.inputs], [1, 1])
            ratings = [0.75, 0.5] if elo is None else [0.9, 0.9]
            expected_child = torch.tensor(ratings + [0.4, 0.2, 0.3, -1.0])
            for seen in value.inputs:
                torch.testing.assert_close(seen[0, 9:15], expected_child)
            torch.testing.assert_close(student_meta, policy.inputs[-1])
            torch.testing.assert_close(student_meta[0, 9:11], torch.tensor(ratings[::-1]))
        self.assertEqual(batch['m'][0, 9].item(), 0.5)
        with self.assertRaisesRegex(ValueError, 'separate'):
            reanalysis_target(policy, policy, batch, top_k=1, temperature=1, child_batch_size=1)
        policy.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, 'frozen'):
            reanalysis_target(policy, value, batch, top_k=1, temperature=1, child_batch_size=1)

    def test_cpu_pipeline_resume_eval_and_legal_inference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = dataset(root / 'data')
            config = root / 'tiny.json'
            config.write_text(json.dumps({'d': 16, 'heads': 2, 'layers': 1, 'dropout': 0.1}))
            common = ['--data', data, '--device', 'cpu', '--threads', 1, '--batch-size', 2]
            initial = ['--config', config, '--seed', 19]
            bc_dir, td_dir = root / 'bc', root / 'td'
            command('bc', *common, *initial, '--out', bc_dir, '--steps', 1)
            first = checkpoint(bc_dir)
            command('bc', '--data', data, '--out', bc_dir, '--resume', '--steps', 3)
            resumed = checkpoint(bc_dir)
            self.assertTrue(any(not torch.equal(weights, resumed['model'][key]) for key, weights in first['model'].items()))
            command('bc', *common, *initial, '--out', root / 'whole', '--steps', 3)
            whole = checkpoint(root / 'whole')
            self.assertEqual(resumed['cursor'], whole['cursor'])
            for key, weights in whole['model'].items():
                self.assertTrue(torch.equal(weights, resumed['model'][key]), key)
            command('td', *common, '--bc', bc_dir, '--out', td_dir, '--steps', 1)
            command('td', '--data', data, '--out', td_dir, '--resume', '--steps', 2)
            fitted = checkpoint(td_dir)
            self.assertTrue(fitted['ema'])
            self.assertTrue(fitted['optimizer']['state'])
            self.assertEqual(fitted['parents']['bc']['step'], 3)
            self.assertTrue(any(not torch.equal(weights, fitted['ema'][key]) for key, weights in fitted['model'].items()))
            with self.assertRaisesRegex(ValueError, 'Expected td checkpoint'):
                command('distill', *common, '--bc', bc_dir, '--td', bc_dir, '--out', root / 'bad', '--steps', 1)
            for mode in ('awr', 'distill'):
                command(mode, *common, '--bc', bc_dir, '--td', td_dir, '--out', root / mode, '--steps', 1)
                student = checkpoint(root / mode)
                self.assertTrue(any(not torch.equal(weights, student['model'][key]) for key, weights in whole['model'].items()))
            metrics = command('eval', '--data', data, '--checkpoint', root / 'distill', '--split', 'val', '--bins', 4)[-1]
            self.assertEqual((metrics['positions'], metrics['known_wdl'], metrics['untrusted_ends']), (3, 2, 1))
            self.assertEqual(sum(bucket['count'] for bucket in metrics['wdl_bins']), 2)
            for key in ('policy_top1', 'wdl_ece', 'wdl_nll', 'value_rmse'):
                self.assertTrue(math.isfinite(metrics[key]))
            prediction = command('infer', '--checkpoint', root / 'distill', '--moves', 'e2e4')[-1]
            board = chess.Board()
            board.push_uci('e2e4')
            self.assertIn(chess.Move.from_uci(prediction['move']), board.legal_moves)
            with patch('offchess.train.torch.save', side_effect=OSError('interrupted')):
                with self.assertRaises(OSError):
                    atomic_save(td_dir / 'last.pt', {})
            self.assertEqual(checkpoint(td_dir)['step'], 2)


if __name__ == '__main__':
    unittest.main()

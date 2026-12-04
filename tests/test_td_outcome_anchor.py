import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from offchess.model import ChessNet
from offchess.objectives import td_loss
from offchess.train import _parser, _settings

if __package__:
    from .test_train import checkpoint, command, dataset
else:
    from test_train import checkpoint, command, dataset


FLAG = '--td-outcome-weight'
KEY = 'td_outcome_weight'


class TDOutcomeAnchorTests(unittest.TestCase):
    def test_loss_and_gradients(self):
        outcomes = torch.tensor([0, 1, 2, 2, -1])
        end = torch.tensor([False, False, False, True, False])
        scalar = torch.tensor([[0.5], [-0.25], [0.25], [-0.5], [0.75]], requires_grad=True)
        wdl = torch.zeros(5, 3, requires_grad=True)
        teacher = torch.tensor([0.25, torch.nan, -0.5, torch.nan, 0.25], requires_grad=True)

        def measure(stops=end, **options):
            loss = td_loss({'value': scalar, 'wdl': wdl}, {'z': outcomes, 'end': stops},
                           teacher, 0.75, **options)
            scalar_grad, wdl_grad, teacher_grad = torch.autograd.grad(
                loss, (scalar, wdl, teacher), allow_unused=True)
            self.assertIsNone(teacher_grad)
            return loss.detach(), scalar_grad, wdl_grad

        targets = torch.tensor([-0.25, 0.5, 1.0, -0.25])
        residual = targets - scalar[[0, 2, 3, 4], 0]
        legacy_td = (residual.square() * torch.tensor([0.25, 0.75, 0.75, 0.25])).mean()
        legacy = legacy_td + 0.25 * cross_entropy(wdl[:4], outcomes[:4])
        base = measure()
        torch.testing.assert_close(base, (legacy.detach(), *torch.autograd.grad(legacy, (scalar, wdl))))
        torch.testing.assert_close(measure(td_outcome_weight=0.0), base, rtol=0, atol=0)

        weight = 0.375
        loss, scalar_grad, wdl_grad = measure(td_outcome_weight=weight)
        errors = torch.zeros_like(scalar)
        errors[:3, 0] = scalar.detach()[:3, 0] - torch.tensor([-1.0, 0.0, 1.0])
        torch.testing.assert_close(loss - base[0], weight * errors.square().sum() / 3)
        torch.testing.assert_close(scalar_grad - base[1], 2 * weight * errors / 3)
        torch.testing.assert_close(wdl_grad, base[2], rtol=0, atol=0)

        all_known_ended = outcomes >= 0
        inactive = measure(all_known_ended, td_outcome_weight=weight)
        self.assertTrue(torch.isfinite(inactive[0]).item())
        torch.testing.assert_close(inactive, measure(all_known_ended), rtol=0, atol=0)

    def test_cli_settings_and_resume(self):
        parser = _parser()

        def settings(*options, saved=None):
            source = ['--bc', 'bc'] if saved is None else ['--resume']
            args = parser.parse_args(['td', '--data', 'data', '--out', 'run', *source, *options])
            return _settings(args, saved)

        default = settings()
        configured = settings('--seed', '19', FLAG, '0.5')
        self.assertEqual((default[KEY], configured[KEY]), (0.0, 0.5))
        legacy = configured.copy()
        del legacy[KEY]
        for stored, weight in ((default, 0.0), (configured, 0.5), (legacy, 0.0)):
            with self.subTest(stored_weight=stored.get(KEY)):
                saved = {'stage': 'td', 'settings': stored}
                expected = {**stored, KEY: weight}
                self.assertEqual(settings(saved=saved), expected)
                self.assertEqual(settings(FLAG, str(weight), saved=saved), expected)
                with self.assertRaises(ValueError):
                    settings(FLAG, '0' if weight else '0.5', saved=saved)

        for invalid in ('-0.25', 'nan', 'inf', '-inf'):
            with self.subTest(invalid=invalid), redirect_stderr(io.StringIO()):
                with self.assertRaises((ValueError, SystemExit)):
                    settings(f'{FLAG}={invalid}')

        for mode in ('bc', 'awr', 'distill', 'eval', 'infer'):
            args = [mode] + ([] if mode == 'infer' else ['--data', 'data'])
            args += ['--checkpoint', 'ckpt'] if mode in ('eval', 'infer') else ['--out', 'run']
            with self.subTest(mode=mode), redirect_stderr(io.StringIO()):
                parser.parse_args(args)
                with self.assertRaises(SystemExit):
                    parser.parse_args([*args, FLAG, '1'])

    def test_cpu_run_changes_scalar_head_not_cursor(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = dataset(root / 'data')
            tiny = {'d': 16, 'layers': 1, 'heads': 2, 'dropout': 0.0}
            config = root / 'tiny.json'
            config.write_text(json.dumps(tiny), encoding='utf8')
            common = ['--data', data, '--device', 'cpu', '--threads', 1, '--amp', 'off',
                      '--batch-size', 4, '--seed', 19, '--eval-steps', 0]
            command('bc', *common, '--config', config, '--out', root / 'bc', '--steps', 1)
            for name, options in (('control', ()), ('anchored', (FLAG, '2'))):
                command('td', *common, '--bc', root / 'bc', '--out', root / name, '--steps', 2, *options)

            control, anchored = (checkpoint(root / name) for name in ('control', 'anchored'))
            self.assertEqual((control['settings'][KEY], anchored['settings'][KEY]), (0.0, 2.0))
            self.assertEqual(control['cursor'], anchored['cursor'])

            model = ChessNet(**tiny).eval()
            model.load_state_dict(control['model'])
            with np.load(data / 'one.npz') as shard:
                outputs = model(torch.from_numpy(shard['s'][:1]).long(),
                                torch.from_numpy(shard['m'][:1]).float())
            weights = {name: param for name, param in model.named_parameters()
                       if param.requires_grad and not name.endswith('bias')}

            def connected(head):
                grads = torch.autograd.grad(outputs[head].sum(), tuple(weights.values()),
                                            allow_unused=True, retain_graph=True)
                return {name for name, grad in zip(weights, grads) if grad is not None}

            scalar_head = connected('value') - connected('wdl')
            self.assertTrue(any(not torch.equal(control['model'][name], anchored['model'][name])
                                for name in scalar_head), 'no scalar-head weight changed')


if __name__ == '__main__':
    unittest.main()

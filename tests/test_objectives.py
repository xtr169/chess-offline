'''CPU regression tests for the model interface, supervision masks and frozen teachers.'''

import math
import unittest

import torch
from torch.nn import functional as F

from offchess.model import ChessNet
from offchess.objectives import awr_loss, bc_loss, improved_target, legal_logits, td_loss


class ObjectiveTests(unittest.TestCase):
    def test_padded_log_softmax_has_finite_dense_target_gradients(self):
        logits = torch.tensor([[5, -60000, 8, 60000], [3, 2, 1, 0]], dtype=torch.float16, requires_grad=True)
        legal = torch.tensor([[3, -1, 1], [-1, -1, -1]], dtype=torch.int16)
        gathered = legal_logits(logits, legal)
        torch.testing.assert_close(gathered[0, [0, 2]], logits[0, [3, 1]].float())
        self.assertEqual(gathered.softmax(1)[0, 1].item(), 0.0)
        target = torch.tensor([[0.75, 0.0, 0.25], [0.0, 0.0, 0.0]])
        loss = -(target * gathered.log_softmax(1)).sum()
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.tensor([[0, -0.25, 0, 0.25], [0, 0, 0, 0]], dtype=logits.dtype))

    def test_bc_masks_and_target_units(self):
        out = {
            'logits': torch.zeros(3, 5, requires_grad=True), 'wdl': torch.zeros(3, 3, requires_grad=True),
            'reply': torch.zeros(3, 5, requires_grad=True), 'remaining': torch.zeros(3, requires_grad=True),
            'material': torch.zeros(3, 3, requires_grad=True),
        }
        missing = float('nan')
        batch = {
            'legal': torch.tensor([[1, -1, 4], [0, 2, -1], [-1, -1, -1]]), 'a': torch.tensor([4, 0, -1]),
            'z': torch.tensor([2, -1, -1]), 'reply': torch.tensor([3, -1, -1]),
            'remaining': torch.tensor([3.0, -1.0, missing]),
            'material': torch.tensor([[10.0, missing, -20.0], [missing] * 3, [missing] * 3]),
        }
        loss = bc_loss(out, batch)
        expected = math.log(2) + math.log(3) + 0.1 * (math.log(5) + math.log(4) - 0.5 + 1.0)
        self.assertAlmostEqual(loss.item(), expected, places=6)
        loss.backward()
        for prediction in out.values():
            self.assertTrue(torch.isfinite(prediction.grad).all().item())
        for field in ('wdl', 'remaining', 'reply', 'material'):
            self.assertEqual(out[field].grad[1:].count_nonzero().item(), 0)
        self.assertLess(out['wdl'].grad[0, 2].item(), 0.0)
        self.assertLess(out['material'].grad[0, 0].item(), 0.0)
        self.assertEqual(out['material'].grad[0, 1].item(), 0.0)
        self.assertGreater(out['material'].grad[0, 2].item(), 0.0)
        self.assertEqual(out['logits'].grad[2].count_nonzero().item(), 0)

    def test_td_perspective_expectile_exact_finals_and_wdl_anchor(self):
        value = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.5, -0.2], requires_grad=True)
        wdl = torch.zeros(6, 3, requires_grad=True)
        missing = float('nan')
        teacher = torch.tensor([0.8, -0.4, missing, missing, missing, -1.0], requires_grad=True)
        batch = {'end': torch.tensor([False, False, True, True, True, True]), 'z': torch.tensor([-1, -1, 2, 0, 1, -1])}
        loss = td_loss({'value': value, 'wdl': wdl}, batch, teacher, tau=0.8)
        regression = (0.2 * 0.8 ** 2 + 0.8 * 0.4 ** 2 + 0.8 + 0.2 + 0.2 * 0.5 ** 2) / 5
        self.assertAlmostEqual(loss.item(), regression + 0.25 * math.log(3), places=6)
        loss.backward()
        torch.testing.assert_close(value.grad, torch.tensor([0.064, -0.128, -0.32, 0.08, 0.04, 0.0]))
        self.assertIsNone(teacher.grad)
        self.assertEqual(wdl.grad[[0, 1, 5]].count_nonzero().item(), 0)
        for row, label in ((2, 2), (3, 0), (4, 1)):
            self.assertLess(wdl.grad[row, label].item(), 0.0)

    def test_awr_caps_and_normalizes_only_usable_played_rows(self):
        logits = torch.tensor([[3., -7., 0.], [-1., 7., 2.], [90., -90., 0.], [0., 2., 0.]], requires_grad=True)
        batch = {
            'legal': torch.tensor([[0, -1, 2], [2, 0, -1], [1, 0, -1], [-1, -1, -1]]),
            'a': torch.tensor([2, 2, 1, -1]), 'end': torch.tensor([False, True, True, False]),
            'z': torch.tensor([-1, 2, -1, 0]),
        }
        current = torch.tensor([0., 0.5, -1., -1.], requires_grad=True)
        following = torch.tensor([0.5, float('nan'), -1., -1.], requires_grad=True)
        loss = awr_loss({'logits': logits}, batch, current, following, beta=1.0, cap=1.5)
        weights = torch.tensor([math.exp(-1), 1.5])
        expected = (weights * F.softplus(torch.tensor([3., -3.]))).sum() / weights.sum()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertIsNone(current.grad)
        self.assertIsNone(following.grad)
        self.assertEqual(logits.grad[2:].count_nonzero().item(), 0)
        self.assertTrue(torch.isfinite(logits.grad).all().item())
        self.assertLess(logits.grad[0, 2].item(), 0.0)

    def test_timeout_only_and_singleton_variance_guard(self):
        out = {
            'logits': torch.tensor([[2., 0.]], requires_grad=True), 'value': torch.zeros(1, requires_grad=True),
            'wdl': torch.zeros(1, 3, requires_grad=True),
        }
        batch = {'legal': torch.tensor([[0, -1, 1]]), 'a': torch.tensor([1]), 'end': torch.tensor([True]), 'z': torch.tensor([-1])}
        following = torch.tensor([float('nan')], requires_grad=True)
        loss = td_loss(out, batch, following, 0.7) + awr_loss(out, batch, out['value'], following)
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        for prediction in out.values():
            torch.testing.assert_close(prediction.grad, torch.zeros_like(prediction))
        self.assertIsNone(following.grad)
        batch['z'] = torch.tensor([2])
        singleton = awr_loss(out, batch, out['value'], following, beta=1e-30, cap=1e-100)
        torch.testing.assert_close(singleton, F.cross_entropy(out['logits'], batch['a']))
        batch['legal'] = torch.empty(1, 0, dtype=torch.long)
        self.assertEqual(awr_loss(out, batch, out['value'], following).item(), 0.0)

    def test_kl_tilt_preserves_tail_mass_and_support(self):
        prior = torch.tensor([[0.2, 0.3, 0.4, 0.1, 0.0], [0.5, 0.2, 0.2, 0.1, 0.0]], requires_grad=True)
        quality = torch.tensor([[0.5 * math.log(3), 0., float('nan'), -100., 100.], [0.] * 5], requires_grad=True)
        selected = torch.tensor([[True, True, False, False, True], [False] * 5])
        original = prior.detach().clone()
        target = improved_target(prior, quality, selected, temperature=0.5)
        torch.testing.assert_close(target[0], torch.tensor([1 / 3, 1 / 6, 0.4, 0.1, 0.0]))
        torch.testing.assert_close(target[~selected], original[~selected], rtol=0, atol=0)
        torch.testing.assert_close((target * selected).sum(1), (original * selected).sum(1))
        torch.testing.assert_close(prior.detach(), original, rtol=0, atol=0)
        self.assertFalse(target.requires_grad)

    def test_kl_underflow_and_zero_mass_selections(self):
        prior = torch.tensor([[1e-250, 0.4, 0.6, 0.0]], dtype=torch.float64)
        quality = torch.tensor([[-10000 + math.log(0.4 / 1e-250), -10000., float('nan'), 10000.]], dtype=prior.dtype)
        selected = torch.tensor([[True, True, False, True]])
        target = improved_target(prior, quality, selected, 1.0)
        torch.testing.assert_close(target, torch.tensor([[0.2, 0.2, 0.6, 0.0]], dtype=prior.dtype), rtol=1e-10, atol=1e-13)
        torch.testing.assert_close(improved_target(prior, quality, prior == 0, 1.0), prior, rtol=0, atol=0)
        cold = improved_target(torch.tensor([[0.1, 0.4, 0.5]]), torch.tensor([[0.6, 0.7, 1.0]]), selected[:, :3], 1e-100)
        torch.testing.assert_close(cold, torch.tensor([[0.0, 0.5, 0.5]]))


class ModelTests(unittest.TestCase):
    def test_eval_contract_detached_wdl_initialization_and_bias_backward(self):
        torch.manual_seed(7)
        model = ChessNet(d=32, layers=1, heads=4, dropout=0.5).eval()
        board = (torch.arange(128).reshape(2, 64) % 13).to(torch.uint8)
        meta = torch.linspace(-1, 1, 30).reshape(2, 15)
        with torch.no_grad():
            model.wdl_head.weight.zero_()
            model.wdl_head.bias.copy_(torch.tensor([1000., 0., -1000.]))
            model.value_residual.bias.fill_(0.75)
            model.init_value_from_wdl()
        # Compare eval repetitions in the same autograd context. PyTorch may
        # select a different CPU SDPA kernel under no_grad (same math, not bits).
        repeated = model(board, meta)
        out = model(board, meta)
        shapes = {'logits': (2, 4352), 'reply': (2, 4352), 'wdl': (2, 3), 'value': (2,), 'remaining': (2,), 'material': (2, 3)}
        self.assertEqual(shapes.keys(), out.keys())
        for name, shape in shapes.items():
            self.assertEqual(tuple(out[name].shape), shape)
            self.assertTrue(torch.isfinite(out[name]).all().item())
            torch.testing.assert_close(out[name], repeated[name], rtol=0, atol=0)
        torch.testing.assert_close(out['value'], torch.full((2,), -1 + 1e-6), atol=1e-7, rtol=0)
        legal = torch.tensor([[0, -1, 4096], [63, 4100, -1]])
        loss = out['value'].sum() - legal_logits(out['logits'], legal).log_softmax(1)[:, 0].mean()
        loss.backward()
        self.assertIsNone(model.wdl_head.weight.grad)
        self.assertGreater(model.value_residual.bias.grad.item(), 0.0)
        self.assertTrue(torch.isfinite(model.square_bias.grad).all().item())
        self.assertGreater(model.square_bias.grad.abs().sum().item(), 0.0)

    def test_conditional_dropout_does_not_drop_rules_or_mutate_inputs(self):
        model = ChessNet(d=16, layers=1, heads=2, dropout=1.0)
        board = torch.zeros(2, 64, dtype=torch.uint8)
        meta = torch.ones(2, 15)
        unknown = meta.clone()
        unknown[:, 9:] = -1
        changed_rules = meta.clone()
        changed_rules[:, 0] = 0
        with torch.no_grad():
            model.train()
            tokens = model._tokens(board, meta)
            torch.testing.assert_close(tokens, model._tokens(board, unknown), rtol=0, atol=0)
            self.assertFalse(torch.equal(tokens, model._tokens(board, changed_rules)))
            model.eval()
            self.assertFalse(torch.equal(model._tokens(board, meta), model._tokens(board, unknown)))
        torch.testing.assert_close(meta, torch.ones_like(meta))

    def test_reply_rank_flip_and_explicit_promotion_order(self):
        torch.manual_seed(11)
        model = ChessNet(d=16, layers=1, heads=2, dropout=0.0)
        board_features, summary = torch.randn(1, 64, 16), torch.randn(1, 16)
        offsets = torch.arange(256, dtype=torch.float32)
        with torch.no_grad():
            model.policy_head.context.weight[-256:].zero_()
            model.policy_head.context.bias[-256:].copy_(offsets)
            model.reply_head.load_state_dict(model.policy_head.state_dict())
            policy = model.policy_head(board_features, summary)
            reply = model.reply_head(board_features, summary)
        flip = torch.arange(64) ^ 56
        pairs = policy[:, :4096].reshape(1, 64, 64)
        torch.testing.assert_close(reply[:, :4096].reshape_as(pairs), pairs.index_select(1, flip).index_select(2, flip))
        for logits in (policy, reply):
            pairs = logits[:, :4096].reshape(1, 64, 64)
            expected = pairs[:, 48:56, 56:64].unsqueeze(-1) + offsets.reshape(1, 8, 8, 4)
            torch.testing.assert_close(logits[:, 4096:].reshape_as(expected), expected)


if __name__ == '__main__':
    unittest.main()

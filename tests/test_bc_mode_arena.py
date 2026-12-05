import json
import tempfile
import unittest
from pathlib import Path

import chess
import torch
from torch import nn

from offchess.bc_mode_picker import BCModePicker
from offchess.paired_arena import run_arena

MATE_FEN = "7k/8/5KQ1/8/8/8/8/8 w - - 0 1"
METRICS = ("decisions", "candidate_children", "network_children", "changed_from_policy")

def child(board, uci):
    result = board.copy()
    result.push_uci(uci)
    return result

class TinyNet(nn.Module):
    def __init__(self, order):
        super().__init__()
        logits = torch.arange(4352, dtype=torch.float32) / 4352
        for rank, uci in enumerate(order):
            move = chess.Move.from_uci(uci)
            white_normal_action_id = 64 * move.from_square + move.to_square
            logits[white_normal_action_id] = 4.0 - 0.01 * rank
        self.logits = nn.Parameter(logits, requires_grad=False)
        self.seen, self.values = [], {}

    def forward(self, inputs, metadata):
        keys = [row.detach().cpu().numpy().tobytes() for row in inputs]
        self.seen.extend(keys)
        value = self.logits.new_tensor([self.values.get(key, 0.0) for key in keys])
        return {"logits": self.logits.repeat(len(keys), 1),
                "wdl": value.new_zeros((len(keys), 3)), "value": value}

class TestBCModeArena(unittest.TestCase):
    def assert_pick(self, picker, board, role, expected):
        before = board.fen(en_passant="fen"), tuple(board.move_stack)
        self.assertEqual(picker.pick([board], role), [expected])
        self.assertEqual((board.fen(en_passant="fen"), tuple(board.move_stack)), before)

    def test_mate_at_rank_four_does_not_change_policy(self):
        board = chess.Board(MATE_FEN)
        moves = "g6g5 g6g4 g6g3 g6g7".split()
        self.assertFalse(child(board, moves[0]).is_game_over())
        self.assertTrue(child(board, moves[3]).is_checkmate())
        net = TinyNet(moves)
        picker = BCModePicker(net, device="cpu", amp=False, batch_size=4)
        self.assert_pick(picker, board, "policy", moves[0])
        self.assertEqual(len(net.seen), 4)  # padded physical batch of one root
        self.assertEqual(len(set(net.seen)), 1)
        self.assert_pick(picker, board, "lookahead4", moves[3])
        before = len(net.seen)
        self.assert_pick(picker, board, "policy", moves[0])
        self.assertEqual(len(net.seen) - before, 4)
        self.assertEqual(tuple(picker.usage["policy"][key] for key in METRICS), (2, 0, 0, 0))

    def test_top_four_minimize_opponent_value(self):
        board = child(child(chess.Board(), "e2e4"), "e7e5")
        moves = "g1f3 f1c4 d2d3 b1c3 a2a3".split()
        values = [0.9, 0.4, 0.0, -0.8, -1.0]
        net = TinyNet(moves)
        probe = BCModePicker(net, batch_size=1)
        for uci, value in zip(moves, values):
            probe.pick([child(board, uci)], "policy")
            net.values[net.seen[-1]] = value
        net.seen.clear()
        picker = BCModePicker(net, batch_size=1)
        self.assert_pick(picker, board, "lookahead4", moves[3])
        self.assertCountEqual([net.values.get(key) for key in net.seen[1:]], values[:4])
        self.assertEqual(tuple(picker.usage["lookahead4"][key] for key in METRICS), (1, 4, 4, 1))

    def test_paired_ledger_and_unresolved_bounds(self):
        openings = [dict(id='normal',eco='C67',name='normal',uci='e2e4 e7e5 g1f3 b8c6 f1b5 g8f6 e1g1 f6e4'),
                    dict(id='mate',eco='C20',name='mate fixture',uci='e2e4 e7e5 f1c4 b8c6 d1h5 a7a6 a2a3 h7h6')]
        picker = BCModePicker(TinyNet(["h5f7"]), batch_size=4)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            report = run_arena(picker, openings, out, cap=2, group_size=2, formal=False, mode="bc4-policy")
            rows = [json.loads(line) for line in (out / "game.jsonl").read_text().splitlines()]
        roles = [("w", "lookahead4", "policy"), ("b", "policy", "lookahead4")]
        ledger = [(row["result"], row["lookahead4_color"].lower()[0], row["white_role"], row["black_role"])
                  for row in rows]
        self.assertCountEqual(ledger, [(result, *pair) for result in ("*", "1-0") for pair in roles])
        self.assertEqual(report['unpaired_wdlu'],dict(W=1,D=0,L=1,U=2))
        self.assertEqual(report['complete_pair_ci95'],[.5,.5])
        self.assertEqual(report['all_game_score_interval'],[.25,.75])

    def test_bc_only_checkpoint(self):
        from offchess.model import ChessNet
        config = dict(d=16,heads=2,layers=1,dropout=0.0)
        net = ChessNet(**config).eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bc.pt"
            checkpoint = {"format":"offchess.training.v1", "stage": "bc", "step":996159, "model_config": config, "model": net.state_dict()}
            torch.save(checkpoint, path)
            loaded = BCModePicker.from_bc(path, device="cpu", amp=False, batch_size=4)
            reference, board = BCModePicker(net), chess.Board()
            for role in ("policy", "lookahead4"):
                self.assert_pick(loaded, board, role, reference.pick([board], role)[0])
            torch.save(dict(checkpoint, stage="rl"), path)
            with self.assertRaises((ValueError, RuntimeError)):
                BCModePicker.from_bc(path, device="cpu", amp=False, batch_size=4)

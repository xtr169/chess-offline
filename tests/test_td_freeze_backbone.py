import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import torch
from offchess.model import ChessNet
from offchess.batches import Shards, EVAL_FIELDS

if __package__:
    from .test_train import checkpoint, command, dataset
else:
    from test_train import checkpoint, command, dataset

HEADS = {"wdl_head", "value_residual"}
ALLOWED = {f"{head}.{part}" for head in HEADS for part in ("weight", "bias")}
MODE, ON, OFF = "td_freeze_backbone", "--td-freeze-backbone", "--no-td-freeze-backbone"


def exact(left, right):
    if torch.is_tensor(left):
        return (left.dtype, left.shape) == (right.dtype, right.shape) and torch.equal(
            left.contiguous().reshape(-1).view(torch.uint8), right.contiguous().reshape(-1).view(torch.uint8))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(exact(left[key], right[key]) for key in left)
    if isinstance(left, (tuple, list)):
        return type(left) is type(right) and len(left) == len(right) and all(map(exact, left, right))
    return left == right


class TDFreezeBackboneTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        config = self.root / "tiny.json"
        config.write_text('{"d": 16, "layers": 1, "heads": 2, "dropout": 0.1}', encoding="utf8")
        self.common = ("--data", dataset(self.root / "data"), "--device", "cpu")
        fresh = ("--batch-size", 2, "--seed", 17)
        bc = self.root / "bc"
        self.bc_args = ("bc", *self.common, *fresh, "--config", config, "--out", bc, "--steps", 1)

        command(*self.bc_args)
        self.model = ChessNet(d=16, layers=1, heads=2, dropout=0.1)
        batch = next(Shards(self.root / "data").epoch("val", 2, fields=EVAL_FIELDS))[0]
        self.inputs = (batch["s"], batch["m"])
        self.base = checkpoint(bc)["model"]
        self.start = ("--bc", bc / "last.pt", *fresh, "--td-outcome-weight", 0.1, "--ema-decay", 0.9)

    def td(self, name, steps, *options):
        directory = self.root / name
        command("td", *self.common, "--out", directory, "--steps", steps, *options)
        return checkpoint(directory)

    def test_default_and_legacy_resume(self):
        for flag in (ON, OFF):
            errors = io.StringIO()
            with redirect_stderr(errors), self.assertRaises(SystemExit):
                command(*self.bc_args, flag)
            self.assertIn(f"unrecognized arguments: {flag}", errors.getvalue())
        old = self.td("legacy", 1, *self.start)
        self.assertIs(old["settings"].pop(MODE), False)
        self.assertTrue(exact(old["model"], self.td("explicit", 1, *self.start, OFF)["model"]))
        self.assertTrue(any(not torch.equal(old["model"][name], self.base[name])
                            for name, _ in self.model.named_parameters() if name not in ALLOWED))
        path = self.root / "legacy" / "last.pt"
        torch.save(old, path)
        with self.assertRaisesRegex(ValueError, MODE):
            self.td("legacy", 2, "--resume", path, ON)
        self.assertIs(self.td("legacy", 2, "--resume", path)["settings"][MODE], False)

    def test_frozen_resume(self):
        @torch.inference_mode()
        def logits(state):
            self.model.load_state_dict(state)
            return self.model.eval()(*self.inputs)["logits"].clone()

        expected_logits = logits(self.base)
        first = self.td("split", 1, *self.start, ON)
        resume = ("--resume", self.root / "split" / "last.pt")
        with self.assertRaisesRegex(ValueError, MODE):
            self.td("split", 2, *resume, OFF)
        second = self.td("split", 2, *resume)
        self.assertEqual(first["step"], 1)
        self.assertGreater(second["step"], first["step"])
        whole = self.td("whole", second["step"], *self.start, ON)
        for previous, saved in ((None, first), (first, second)):
            self.assertIs(saved["settings"][MODE], True)
            self.assertEqual(saved["settings"]["td_outcome_weight"], 0.1)
            optimizer = saved["optimizer"]
            ids = [index for group in optimizer["param_groups"] for index in group["params"]]
            self.assertEqual(len(ids), 4)
            self.assertCountEqual(ids, optimizer["state"].keys())
            self.assertCountEqual([slot["exp_avg"].shape for slot in optimizer["state"].values()],
                                  [self.base[name].shape for name in ALLOWED])
            self.assertEqual({float(slot["step"]) for slot in optimizer["state"].values()}, {saved["step"]})
            for kind in ("model", "ema"):
                state = saved[kind]
                self.assertEqual(state.keys(), self.base.keys())
                for name in state.keys() - ALLOWED:
                    self.assertTrue(exact(state[name], self.base[name]), (saved["step"], kind, name))
                prior = self.base if previous is None else previous[kind]
                changed = {name.split(".")[0] for name in ALLOWED if not torch.equal(prior[name], state[name])}
                self.assertEqual(changed, HEADS, (saved["step"], kind))
                self.assertTrue(exact(logits(state), expected_logits), (saved["step"], kind, "logits"))
        for key in ("step", "model", "ema", "optimizer", "cursor", *(name for name in whole if "rng" in name)):
            self.assertTrue(exact(second[key], whole[key]), key)

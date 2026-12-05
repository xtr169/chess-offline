import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np
import torch
from offchess.encoding import action_id, encode
from offchess.kd4_cache import build_cache
from offchess.kd4_train import make_targets, train_pair
from offchess.model import ChessNet
from offchess.bc_mode_picker import BCModePicker


def write_train(data):
    data.mkdir()
    games = ("e2e4 e7e5", "d2d4 d7d5", "c2c4 g8f6", "g1f3 c7c5",
             "b2b3 b7b6", "g2g3 e7e6", "f2f4 f7f5", "b1c3 b8c6")
    hashes, source = {}, set()
    for index, group in enumerate((games[:2], games[2:])):
        rows = []
        for game in group:
            prefix, reply = game.split()
            board = chess.Board()
            board.push_uci(prefix)
            state, meta = encode(board)
            action = int(action_id(board, board.parse_uci(reply)))
            ids = sorted(action_id(board, move) for move in board.legal_moves)
            legal = np.pad(np.asarray(ids, np.int32), (0, 256 - len(ids)), constant_values=-1)
            rows.append(dict(s=state, m=meta, a=np.int32(action), legal=legal, root=chess.STARTING_FEN,
                             prefix=prefix, game_hash=np.int64(int.from_bytes(hashlib.sha256(game.encode()).digest()[:8], "big") >> 1)))
            source.add((state.tobytes(), action))
        name = f"train-{index:05d}.npz"
        np.savez(data / name, **{key: np.stack([row[key] for row in rows]) for key in rows[0]})
        hashes[name] = hashlib.sha256((data / name).read_bytes()).hexdigest()
    manifest = dict(splits=dict(train=list(hashes), val=[], test=[]), shard_sha256=hashes,
                    counts=dict(train=len(games), val=0, test=0))
    (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return source


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (dict, tuple, list)):
        for item in ((*value, *value.values()) if isinstance(value, dict) else value):
            yield from strings(item)


class KD4Tests(unittest.TestCase):
    def test_targets(self):
        legal = torch.tensor([[7, 19, 42, 66, 93, -1]] * 3 + [[3, 42, 55, 78, 88, -1]])
        prior = torch.tensor([[.125, .25, .5, .125, 0, 0]] * 3 + [[.25, .5, .125, .125, 0, 0]])
        original = prior.clone()
        ctrl, student = make_targets(legal, torch.tensor([93, 93, 42, 88]), prior, torch.full((4,), 42),
                                     torch.tensor([42, 7, 7, 78]), torch.tensor([1., 0., .25, 1.]))
        expected = .75 * original
        expected[torch.arange(4), [4, 4, 2, 4]] += .25
        swapped = expected.clone()
        delta = .75 * (.5 - .125) * torch.tensor([-1., 1.])
        swapped[2, [2, 0]] += .25 * delta
        swapped[3, [1, 3]] += delta
        for actual, want in ((ctrl, expected), (student, swapped), (prior, original)):
            torch.testing.assert_close(torch.as_tensor(actual), want, rtol=0, atol=0)

    def test_cache_and_paired_training(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            bc, data, cache, out = (Path(tmp) / name for name in ("bc.pt", "data", "cache", "out"))
            source = write_train(data)
            config = dict(d=16, heads=2, layers=1, dropout=0)
            net = ChessNet(**config).eval()
            before = {name: value.detach().clone() for name, value in net.state_dict().items()}
            torch.save(dict(format="offchess.training.v1", stage="bc", step=996159, model_config=config, model=before), bc)
            teacher = BCModePicker(net, device="cpu", amp=False, batch_size=64)
            build_cache(teacher, data, cache, nrows=7, seed=20261205, block=2, formal=False)
            info = json.loads((cache / "cache.json").read_text())
            self.assertEqual(info.get("count", info.get("rows", info.get("nrows"))), 7)
            parts = sorted(cache.rglob("*.npz"))
            selected, sizes = [], []
            for path in parts:
                with np.load(path, allow_pickle=False) as part:
                    sizes.append(len(part["a"]))
                    selected.extend((state.tobytes(), int(action))
                                    for state, action in zip(part["s"], part["a"], strict=True))
            self.assertEqual((len(selected), len(set(selected))), (7, 7))
            self.assertLessEqual(set(selected), source)
            self.assertGreater(sum((size + 3) // 4 for size in sizes), 2)
            traces, known = {}, {state for state, _ in source}

            def observe(layer, args):
                if isinstance(layer, (ChessNet, torch.nn.Embedding)) and args and getattr(args[0], "ndim", 0) == 2:
                    batch = tuple(row.tobytes() for row in args[0].detach().cpu().byte().numpy())
                    if known.intersection(batch):
                        traces.setdefault(layer, set()).add(batch)

            options = dict(device="cpu", amp=False, formal=False, batch_size=4)
            with torch.nn.modules.module.register_module_forward_pre_hook(observe):
                train_pair(bc, cache, out, **options)
            self.assertTrue(traces, "No training forward pass received the cached boards")
            for batches in traces.values():
                self.assertCountEqual(map(len, batches), [4, 3])
                self.assertCountEqual([row for batch in batches for row in batch], [state for state, _ in selected])
            heads = {name for name in before if name.startswith('policy_head.')}
            self.assertEqual(len(heads), 3, sorted(heads))
            paths = [path for path in out.rglob("*") if path.suffix in (".pt", ".pth")]
            for role in ("ctrl|control", "student"):
                hits = [path for path in paths if re.search(role, str(path.relative_to(out)), re.I)]
                self.assertEqual(len(hits), 1, (role, paths))
                checkpoint = torch.load(hits[0], map_location="cpu", weights_only=True)
                rows = checkpoint.get("rows", checkpoint.get("rows_seen", checkpoint.get("nrows")))
                self.assertEqual((checkpoint["format"], checkpoint["step"], rows), ("offchess.kd4.v1", 2, 7))
                after = checkpoint["model"]
                self.assertEqual(before.keys(), after.keys())
                changed = {name for name, old in before.items() if old.dtype != after[name].dtype or
                           old.shape != after[name].shape or old.numpy().tobytes() != after[name].detach().numpy().tobytes()}
                self.assertTrue(set() < changed <= heads, changed)
                for key, value in checkpoint.items():
                    if "optim" in key or key == "param_names":
                        self.assertFalse((before.keys() - heads).intersection(strings(value)))
            with self.assertRaises((FileExistsError, ValueError, RuntimeError)):
                train_pair(bc, cache, out, **options)
            parts[0].write_bytes(b"not an npz")
            with self.assertRaises((OSError, ValueError, RuntimeError)):
                train_pair(bc, cache, Path(tmp) / "bad", **options)

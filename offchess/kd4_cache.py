"""Build a shared KD4 cache in one pass over previously BC-used TRAIN rows."""
import json
import os
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
from itertools import islice
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory

import chess
import numpy as np
import torch

from .encoding import action_id, encode
from .ranksearch import _Batch, choose
from .reanalysis import board_at

_PIN = "04b54cc17951ebac79b5486feab63206dfdc869e9bebbcc1ca3bc0e2ae848c45"
_FIELDS = "s m a legal root prefix game_hash".split()
_WIDTH = 256


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _position(data, shard, row, tail):
    board = board_at(_text(data["root"][row]), _text(data["prefix"][row]))
    state, meta = encode(board, white_elo=2400, black_elo=2400)
    where = f"shard {shard} row {row}"
    _check(np.array_equal(state, data["s"][row]) and np.array_equal(meta[:9], data["m"][row, :9])
           and np.array_equal(meta[9:], tail), f"{where}: encoding mismatch")
    moves = list(board.legal_moves)
    by_id = {action_id(board, move): move.uci() for move in moves}
    stored, human = data["legal"][row], data["a"][row]
    ids = stored[stored != -1]
    _check(len(by_id) == len(moves) and np.array_equal(np.sort(ids), sorted(by_id))
           and np.all((ids >= 0) & (ids < 4352)) and np.count_nonzero(ids == human) == 1,
           f"{where}: invalid legal actions or human target")
    slots = np.full(_WIDTH, -1, np.int16)
    slots[:len(stored)] = stored
    return board, by_id, dict(s=np.asarray(state, np.uint8), m=np.asarray(meta, np.float32), legal=slots,
                              a=np.int16(human), source_shard=shard, source_row=row,
                              game_hash=data["game_hash"][row].astype(np.int64))


def _rows(base, train, known, used, seed, remaining):
    tail = encode(chess.Board(), white_elo=2400, black_elo=2400)[1][9:]
    for shard in np.random.default_rng([seed, 0, 0]).permutation(len(train)).tolist():
        name = train[shard]
        payload = (base / name).read_bytes()
        digest = sha256(payload).hexdigest()
        expected = known.get(name)
        _check(expected is None or digest == expected.lower(), f"{name}: SHA-256 mismatch")
        with BytesIO(payload) as stream, np.load(stream, allow_pickle=False) as archive:
            data = {key: archive[key] for key in _FIELDS}
        del payload
        size = len(data["a"])
        _check(all(len(field) == size for field in data.values())
               and data["a"].shape == data["game_hash"].shape == (size,)
               and data["s"].shape == (size, 64) and data["m"].shape == (size, 15)
               and data["legal"].ndim == 2 and data["legal"].shape[1] <= _WIDTH
               and all(data[key].dtype.kind in "iu" for key in ("a", "legal", "game_hash")),
               f"{name}: invalid shard schema")
        picks = np.random.default_rng([seed, 0, shard + 1]).permutation(size)[:remaining]
        if len(picks):
            used.append(dict(index=shard, file=name, n=len(picks), sha256=digest))
        for row in picks:
            yield _position(data, shard, int(row), tail)
        del data
        remaining -= len(picks)
        if not remaining:
            return
    raise ValueError(f"TRAIN exhausted with {remaining} requested rows missing")


def _label(teacher, group):
    boards, maps, records = zip(*group)
    count, batch = len(group), _Batch(64)
    for slot, board in enumerate(boards):
        batch.put(slot, board)
    inputs = batch.tensors(count, teacher.device)
    for key, tensor in zip(("s", "m"), inputs):
        expected = np.stack([record[key] for record in records])
        _check(tensor.shape[0] == 64 and np.array_equal(tensor[:count].float().cpu().numpy(), expected),
               f"physical BC input {key} differs from cache encoding")
    logits = teacher._forward(teacher.bc_net, *inputs)[0]
    _check(logits.shape == (64, 4352), "unexpected BC logit shape")
    slots = torch.as_tensor(np.stack([rec["legal"] for rec in records]), dtype=torch.long, device=logits.device)
    scores = logits[:count].gather(1, slots.clamp_min(0)).float().masked_fill(slots < 0, -torch.inf)
    priors = scores.softmax(dim=1).cpu().numpy()
    scores = scores.cpu().numpy()
    reports = teacher.analyse(list(boards), k=4, roles=("bc",))
    _check(len(reports) == count, "teacher returned the wrong number of rows")
    for rec, by_id, report, score, prior in zip(records, maps, reports, scores, priors):
        valid = rec["legal"] != -1
        ids, values = rec["legal"][valid], score[valid]
        where = f"shard {rec['source_shard']} row {rec['source_row']}"
        _check(np.isfinite(prior).all() and not prior[~valid].any(), f"{where}: invalid legal prior")
        ucis = [by_id[action] for action in ids]
        order = np.lexsort((ucis, -values))[:4]
        moves = list(report["moves"])
        _check(moves == [ucis[pos] for pos in order] and values[ucis.index(moves[0])] == values.max(),
               f"{where}: teacher candidates disagree with raw logits")
        quality, flags = np.asarray(report["q"]["bc"], np.float64), np.asarray(report["win"])
        _check(quality.shape == flags.shape == order.shape and np.isfinite(quality).all()
               and np.all((flags == 0) | (flags == 1)), f"{where}: invalid candidate labels")
        picked = choose(report, "bc", 4)
        best = int(picked) if isinstance(picked, (int, np.integer)) else moves.index(
            picked.uci() if isinstance(picked, chess.Move) else picked)
        _check(0 <= best < len(order), f"{where}: choice outside candidates")
        cand = np.full(4, -1, np.int16)
        stored_q, win = np.zeros(4, np.float32), np.zeros(4, bool)
        cand[:len(order)], stored_q[:len(order)], win[:len(order)] = ids[order], quality, flags
        gain = min(1.0, max(0.0, (quality[best] - quality[0]) / 0.05))
        gate = 0.0 if best == 0 else (1.0 if win[best] else gain)
        rec.update(prior=prior, raw=cand[0], choice=cand[best], gate=np.float32(gate),
                   cand=cand, q=stored_q, win=win)
        yield rec


def _part(stage, rows, info):
    path = stage / f"part-{len(info['parts']):05d}.npz"
    data = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    with path.open("xb") as stream:
        np.savez_compressed(stream, **data)
    info["parts"].append(dict(file=path.name, n=len(rows), sha256=sha256(path.read_bytes()).hexdigest()))
    info["count"] += len(rows)
    info["changed"] += int(np.count_nonzero(data["choice"] != data["raw"]))
    info["positive_gate"] += int(np.count_nonzero(data["gate"] > 0))
    print(f"{path.name} n={len(rows)} total={info['count']}", flush=True)


@torch.inference_mode()
def build_cache(teacher, data_dir, out, *, nrows=200000, seed=20261205, block=4096, formal=True):
    """Publish a new cache directory and return its cache.json contents."""
    nrows, seed, block = map(index, (nrows, seed, block))
    _check(nrows > 0 and block > 0 and seed >= 0, "need positive nrows/block and nonnegative seed")
    base, dest = Path(data_dir), Path(out)
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    payload = (base / "manifest.json").read_bytes()
    digest = sha256(payload).hexdigest()
    manifest = json.loads(payload)
    splits = manifest.get("splits", manifest)
    train, val, test = splits["train"], splits.get("val", []), splits.get("test", [])
    if formal:
        _check(digest == _PIN and (len(train), len(val), len(test)) == (38995, 8, 0), "formal manifest mismatch")
        _check(all(name in manifest['shard_sha256'] for name in train), 'missing training shard digest')
        _check(nrows == 200000 and teacher.batch_size == 64, "formal cache requires 200000 rows and batch size 64")
    paths = [Path(name) for split in (train, val, test) for name in split]
    _check(len(set(paths)) == len(paths) and all(not path.is_absolute() and ".." not in path.parts for path in paths),
           "split filenames must be distinct, relative paths within the dataset")
    info = dict(count=0, parts=[], seed=seed, manifest_sha256=digest, used_shards=[], changed=0, positive_gate=0)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=f".{dest.name}-") as tmp, ExitStack() as restore:
        net = teacher.bc_net
        if isinstance(net, torch.nn.Module) and any(module.training for module in net.modules()):
            for module in net.modules():
                restore.callback(setattr, module, "training", module.training)
            net.eval()
        stage = Path(tmp) / "cache"
        stage.mkdir()
        source = _rows(base, train, manifest.get("shard_sha256") or {}, info["used_shards"], seed, nrows)
        groups = iter(lambda: list(islice(source, 64)), [])
        def labeled_groups():
            for group_index, group in enumerate(groups):
                group_rows = list(_label(teacher, group))
                if group_index == 0:
                    print(f"FIRST_LABEL_BATCH_OK formal={formal} n={len(group_rows)}", flush=True)
                yield from group_rows
        labeled = labeled_groups()
        while rows := list(islice(labeled, block)):
            _part(stage, rows, info)
        _check(info["count"] == nrows, "cache row count mismatch")
        with (stage / "cache.json").open("xb") as stream:
            stream.write(json.dumps(info, separators=(",", ":")).encode("utf-8"))
        if os.name == "nt":
            stage.rename(dest)
        else:
            dest.mkdir()
            try:
                stage.replace(dest)
            except BaseException:
                dest.rmdir()
                raise
    return info

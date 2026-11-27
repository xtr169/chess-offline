'''Shard-local batching. A cursor always points at the next unread row in shuffle order.'''

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .encoding import META_DIM, N_ACTIONS


SHAPES = {
    's': (64,), 'sn': (64,), 'm': (META_DIM,), 'mn': (META_DIM,),
    'a': (), 'legal': None, 'z': (), 'end': (), 'remaining': (),
    'reply': (), 'material': (3,),
}
NUMERIC = tuple(SHAPES)
BC_FIELDS = tuple(name for name in NUMERIC if name not in ('sn', 'mn'))
POLICY_FIELDS = ('s', 'm', 'a', 'legal')
EVAL_FIELDS = POLICY_FIELDS + ('z', 'end')
FLOAT_FIELDS = ('m', 'mn', 'material')
HISTORY = ('root', 'prefix')


@dataclass(frozen=True)
class Cursor:
    epoch: int = 0
    shard: int = 0
    offset: int = 0


def _read(path, fields, history):
    names = fields + (HISTORY if history else ())
    with np.load(path, allow_pickle=False) as archive:
        try:
            arrays = {name: archive[name] for name in names}
        except KeyError as error:
            raise ValueError(f'Missing field in {path}: {error}') from error
    first = arrays[fields[0]]
    if not first.ndim or not len(first):
        raise ValueError(f'Empty or malformed shard: {path}')
    for name, array in arrays.items():
        if not array.ndim or len(array) != len(first):
            raise ValueError(f'Row count mismatch: {path}:{name}')
        if name in HISTORY:
            valid = array.ndim == 1 and array.dtype.kind in 'US'
        elif name == 'legal':
            valid = array.ndim == 2 and array.shape[1] > 0 and array.dtype.kind == 'i'
        else:
            kinds = 'f' if name in FLOAT_FIELDS else ('biu' if name == 'end' else 'iu')
            valid = array.shape[1:] == SHAPES[name] and array.dtype.kind in kinds
        if not valid:
            raise ValueError(f'Invalid shape or dtype: {path}:{name} {array.shape} {array.dtype}')
    return arrays


def _batch(arrays, indices, fields, history):
    batch = {}
    for name in fields:
        dtype = np.float32 if name in FLOAT_FIELDS else (np.bool_ if name == 'end' else np.int64)
        batch[name] = torch.from_numpy(np.array(arrays[name][indices], dtype=dtype, copy=True))
    if 'legal' in batch:
        legal = batch['legal']
        if ((legal < -1) | (legal >= N_ACTIONS)).any() or not (legal >= 0).any(1).all():
            raise ValueError('Invalid legal action list')
        if 'a' in batch:
            actions = batch['a']
            if (actions < 0).any() or not ((legal == actions[:, None]).sum(1) == 1).all():
                raise ValueError('Played action must occur exactly once in legal actions')
    if 'z' in batch and ((batch['z'] < -1) | (batch['z'] > 2)).any():
        raise ValueError('Invalid L/D/W label')
    if history:
        for name in HISTORY:
            batch[name] = [item.decode('utf8') if isinstance(item, bytes) else str(item)
                           for item in arrays[name][indices].tolist()]
    return batch


class Shards:
    def __init__(self, directory):
        root = Path(directory).resolve()
        self.manifest_path = root / 'manifest.json'
        content = self.manifest_path.read_bytes()
        self.digest = hashlib.sha256(content).hexdigest()
        splits = json.loads(content)['splits']
        self.splits = {}
        seen = set()
        for split in ('train', 'val', 'test'):
            names = splits.get(split)
            if not isinstance(names, list):
                raise ValueError(f'Manifest must list shards for {split}')
            paths = []
            for name in names:
                if not isinstance(name, str) or Path(name).is_absolute():
                    raise ValueError(f'Expected relative shard path: {name!r}')
                path = (root / name).resolve()
                if root not in path.parents or path.suffix != '.npz':
                    raise ValueError(f'Invalid shard path: {name}')
                if path in seen:
                    raise ValueError(f'Duplicate shard in manifest splits: {name}')
                seen.add(path)
                paths.append(path)
            self.splits[split] = tuple(paths)

    def epoch(self, split, batch_size, *, seed=0, shuffle=False, cursor=Cursor(), fields=NUMERIC, history=False):
        if split != 'train' and (history or shuffle):
            raise ValueError('History and shuffled sampling are restricted to train')
        paths = self.splits[split]
        if not paths:
            raise ValueError(f'Empty {split} split')
        fields = tuple(fields)
        if not fields or set(fields).difference(NUMERIC):
            raise ValueError('Expected numeric shard fields')
        if batch_size < 1 or seed < 0 or min(cursor.epoch, cursor.shard, cursor.offset) < 0 or cursor.shard >= len(paths):
            raise ValueError('Invalid batch size, seed or cursor')
        epoch = cursor.epoch
        order = np.random.default_rng([seed, epoch, 0]).permutation(len(paths)) if shuffle else range(len(paths))
        for position in range(cursor.shard, len(paths)):
            shard_id = int(order[position])
            arrays = _read(paths[shard_id], fields, history)
            size = len(arrays[fields[0]])
            start = cursor.offset if position == cursor.shard else 0
            if start >= size:
                raise ValueError('Cursor past end of shard')
            rows = np.random.default_rng([seed, epoch, shard_id + 1]).permutation(size) if shuffle else None
            for offset in range(start, size, batch_size):
                stop = min(size, offset + batch_size)
                indices = slice(offset, stop) if rows is None else rows[offset:stop]
                if stop < size:
                    following = Cursor(epoch, position, stop)
                elif position + 1 < len(paths):
                    following = Cursor(epoch, position + 1, 0)
                else:
                    following = Cursor(epoch + 1, 0, 0)
                yield _batch(arrays, indices, fields, history), following
            del arrays, rows

    def training(self, batch_size, *, seed, cursor=Cursor(), fields=NUMERIC, history=False):
        while True:
            for batch, following in self.epoch('train', batch_size, seed=seed, cursor=cursor,
                                               shuffle=True, fields=fields, history=history):
                cursor = following
                yield batch, following

"""CPU acceptance tests for the generated adapter, using real training checkpoints."""
import hashlib
import json
import os
from pathlib import Path

import pytest
import torch

import offchess.stream_move as move
from offchess.train import _load, main
from test_train import game_shard


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, allow_nan=False) + '\n')


@pytest.fixture
def example(tmp_path):
    final = tmp_path / 'prepared'
    final.mkdir()
    source = {'final': str(final), 'stage': str(tmp_path / 'staging'), 'max_games': 5, 'per_game': 4, 'split_seed': 42}
    counts = {}
    splits = {'train': [], 'val': [], 'test': []}
    for split, games in [('train', ['e2e4 c7c5 g1f3 d7d6', 'd2d4 d7d5 c2c4', 'b2b3 e7e5']),
                         ('val', ['c2c4 e7e5']), ('test', ['g1f3 d7d5'])]:
        for i, line in enumerate(games):
            name = f'{split}-{i:06d}.npz'
            game_shard(final / name, line)
            splits[split].append(name)
            counts[name] = len(line.split())
    segments = []
    for i, name in enumerate(splits['train']):
        d = tmp_path / f'seg-{i:06d}'
        d.mkdir()
        names = [name] + splits['val']
        for n in names:
            os.link(final / n, d / n)
        manifest = d / 'manifest.json'
        write(manifest, {'kind': 'offchess.bc.segment.v1', 'source': source, 'bounds': [i, i+1],
                         'splits': {'train': [name], 'val': splits['val'], 'test': []},
                         'shard_counts': {n: counts[n] for n in names}, 'shard_sha256': {n: sha(d/n) for n in names}})
        segments.append(manifest)
    manifest = final / 'manifest.json'
    write(manifest, {'version': 1, 'per_game': 4, 'seed': 42, 'max_games': 5, 'games_seen': 5,
                     'splits': splits, 'shard_counts': counts})
    return tmp_path / 'run' / 'last.pt', segments, manifest


def train(last, manifest, step):
    init = ['--resume'] if last.exists() else ['--config', 'tiny', '--batch-size', '2']
    main(['bc', '--out', str(last.parent), '--data', str(manifest.parent), '--steps', str(step),
          '--threads', '1', '--eval-steps', '0', *init])
    return _load(last, 'bc')[0]


def equal_state(before, after):
    if isinstance(before, torch.Tensor):
        assert torch.equal(before, after)
    elif isinstance(before, dict):
        assert before.keys() == after.keys()
        for k in before:
            equal_state(before[k], after[k])
    elif isinstance(before, (list, tuple)):
        assert type(before) is type(after) and len(before) == len(after)
        for a, b in zip(before, after):
            equal_state(a, b)
    else:
        assert before == after


def test_manual_entry_through_final_epoch(example):
    last, (a, b, c), canonical = example
    train(last, a, 2)
    move.move_checkpoint(last, a, b)
    receipt_b = last.with_name(f'last.pt.to-{sha(b)}.json')
    sb = train(last, b, 4)  # stock trainer drops embedded receipt
    assert 'handoff' not in sb
    receipt_b.unlink()  # reproduce the actual second batch: verified manual entry, no generic sidecar
    prior_hash = sha(last)
    for kwargs in ({}, {'expected_start_step': 1}, {'expected_start_step': True}):
        with pytest.raises(ValueError):
            move.move_checkpoint(last, b, c, **kwargs)
        assert sha(last) == prior_hash
    move.move_checkpoint(last, b, c, expected_start_step=2)
    sc = _load(last, 'bc')[0]
    for k in sb.keys() - {'dataset', 'cursor'}:
        equal_state(sb[k], sc[k])
    assert sc['step'] == 4 and sc['cursor'] == dict(epoch=0, shard=0, offset=0)
    assert sha(last.with_name(f'before-4-{sha(b)[:16]}.pt')) == prior_hash
    train(last, c, 5)
    final_doc = json.loads(canonical.read_text())
    write(canonical, {**final_doc, 'games_seen': 4})
    with pytest.raises(ValueError, match='incomplete'):
        move.move_checkpoint(last, c, canonical, final=True)
    write(canonical, final_doc)
    move.move_checkpoint(last, c, canonical, final=True)
    saved = _load(last, 'bc')[0]
    assert saved['step'] == 5 and saved['cursor'] == dict(epoch=1, shard=0, offset=0)
    assert saved['dataset'] == {'manifest': str(canonical), 'sha256': sha(canonical)}
    assert train(last, canonical, 6)['cursor']['epoch'] == 1


def test_reject_gap_or_unfinished_and_recover_after_interrupted_save(example, monkeypatch):
    last, (a, b, c), _ = example
    train(last, a, 1)
    before = sha(last)
    with pytest.raises(ValueError, match='epoch end'):
        move.move_checkpoint(last, a, b)
    assert sha(last) == before
    train(last, a, 2)
    before = sha(last)
    with pytest.raises(ValueError, match='discontinuous'):
        move.move_checkpoint(last, a, c)
    doc = json.loads(b.read_text())
    write(b, {**doc, 'shard_sha256': {**doc['shard_sha256'], doc['splits']['val'][0]: '0' * 64}})
    with pytest.raises(ValueError, match='validation'):
        move.move_checkpoint(last, a, b)
    write(b, doc)
    assert sha(last) == before
    def crash(*args):
        raise OSError('simulated interrupted checkpoint write')
    with monkeypatch.context() as m:
        m.setattr(move, 'atomic_save', crash)
        with pytest.raises(OSError, match='interrupted'):
            move.move_checkpoint(last, a, b)
    bak = last.with_name(f'before-2-{sha(a)[:16]}.pt')
    receipt = last.with_name(f'last.pt.to-{sha(b)}.json')
    assert sha(last) == sha(bak) == before and receipt.is_file()
    durable = json.loads(receipt.read_text())
    write(receipt, {**durable, 'step': 10})
    with pytest.raises(ValueError, match='conflicting handoff receipt'):
        move.move_checkpoint(last, a, b)
    write(receipt, durable)
    move.move_checkpoint(last, a, b)
    assert sha(bak) == before and sha(last) != before
    with pytest.raises(ValueError, match='dataset mismatch'):
        move.move_checkpoint(last, a, b)

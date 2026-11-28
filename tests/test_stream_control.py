"""Regression checks for BC chronology, the producer manifest format, and dataset waits."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import stream_bc as ctl
from offchess.stream_views import Views, _NotReady, _RAW, _PARAMS


def test_cursor_counts_follow_real_shuffle(monkeypatch):
    from offchess.batches import Cursor, Shards
    from test_train import dataset
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        root = dataset(Path(tmp) / 'fixture')
        data = Shards(root)
        doc = json.loads(data.manifest_path.read_text())
        doc['shard_counts'] = {'one.npz': 4, 'two.npz': 3}
        monkeypatch.setattr(ctl, 'BATCH', 2)
        for epoch in (0, 1, 2):
            view = ctl.layout(data.manifest_path, data.digest, doc, 24529,
                              first_epoch=1 if epoch else 0)
            start = view.origin + (epoch - view.first_epoch) * view.span
            for step, (_, c) in enumerate(data.epoch('train', 2, seed=42, shuffle=True,
                                                      cursor=Cursor(epoch, 0, 0), fields=('a',)), start+1):
                assert ctl.cursor_step(view, (c.epoch, c.shard, c.offset)) == step
        with pytest.raises(RuntimeError):
            ctl.cursor_step(view, (0,0,0))  # canonical epoch 1 must never start at epoch 0
        with pytest.raises(RuntimeError):
            ctl.cursor_step(view, (2,0,1))


def test_manual_boundary_requires_exact_live_checkpoint(tmp_path):
    from offchess.stream_move import _manifest
    manifest0=tmp_path/'seg-000000'/'manifest.json'
    class ManifestReader:
        final=tmp_path/'canonical'/'manifest.json'
        def check(self, path, expected_lo):
            _, doc, _ = _manifest(path)
            assert doc['bounds'][0] == expected_lo
            return doc, (ctl.FIRST_SHA if expected_lo==0 else ctl.SECOND_SHA)
    for index,(lo,hi,short) in enumerate([(0,512,17), (512,1536,30)]):
        dest=ctl.segment_file(manifest0.parent,index)
        dest.parent.mkdir()
        names=[f'train-{j:06d}.npz' for j in range(lo,hi)]
        dest.write_text(json.dumps({'kind':'offchess.bc.segment.v1','source':{'same':True},
            'bounds':[lo,hi],'splits':{'train':names},
            'shard_counts':{n:(3840 if j<short else 4096) for j,n in enumerate(names)}}))
    manifest1=ctl.segment_file(manifest0.parent,1)
    good=ctl.State(manifest1,ctl.SECOND_SHA,24529,(1,0,0),())
    assert ctl.recover(ctl.Chain(ManifestReader(),manifest0.parent),tmp_path/'last.pt',good).end==24529
    for bad in [ctl.State(manifest0,ctl.FIRST_SHA,8175,(1,0,0),()),
                ctl.State(manifest1,ctl.SECOND_SHA,24529,(0,0,0),()),
                ctl.State(manifest1,'0'*64,24529,(1,0,0),())]:
        with pytest.raises(RuntimeError):
            ctl.recover(ctl.Chain(ManifestReader(),manifest0.parent),tmp_path/'last.pt',bad)


def test_canonical_matches_real_field_names_and_refuses_swapped_shard_counts(tmp_path):
    v=object.__new__(Views);v._cache={};v.final=tmp_path/'manifest.json'
    a,b=io.BytesIO(),io.BytesIO()
    np.savez_compressed(a, a=np.zeros(1,np.int16)); np.savez_compressed(b, a=np.zeros(2,np.int16))
    raw1,raw2=a.getvalue(),b.getvalue(); groups={}; counts={}
    for split,n in [('train',512),('val',8),('test',1)]:
        groups[split]=[f'{split}-{i:06d}.npz' for i in range(n)]
        for i,name in enumerate(groups[split]):
            (tmp_path/name).write_bytes(raw1 if i else raw2);counts[name]=1 if i else 2
    totals={k:sum(counts[n] for n in group) for k,group in groups.items()}
    doc={**_PARAMS,'sources':[{**_RAW,'bytes_read':100,'prefix_sha256':hashlib.sha256(b'prefix').hexdigest(),'sha256':None}],
         'splits':groups,'shard_counts':counts,'counts':totals,'positions':sum(totals.values())}
    v.final.write_text(json.dumps(doc));assert v._canonical()==512
    counts['train-000000.npz'],counts['train-000001.npz']=1,2  # same aggregate, wrong individuals
    v.final.write_text(json.dumps(doc))
    with pytest.raises(ValueError):v._canonical()
    counts['train-000000.npz'],counts['train-000001.npz']=2,1;doc['positions']-=1
    v.final.write_text(json.dumps(doc))
    with pytest.raises(ValueError):v._canonical()


def test_unclosed_last_shard_does_not_publish(tmp_path):
    v=object.__new__(Views);v._root=tmp_path/'views';v._root.mkdir();v._stage=tmp_path/'stage';v._stage.mkdir()
    (v._stage/'train-002559.npz').touch();(v._stage/'val-000008.npz').touch()
    with pytest.raises(_NotReady):v._one(2,1536,v._stage,None,create=True)
    assert not (v._root/'seg-000002').exists()

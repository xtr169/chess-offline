"""Refuse an unverified transplant; allow a real epoch-boundary op without losing optimizer or RNG."""
import hashlib, importlib.util, json,os
from pathlib import Path
import pytest, torch
from offchess.train import _load, main
from test_train import dataset
spec=importlib.util.spec_from_file_location('manual_op',Path(__file__).resolve().parents[1]/'ops/autodl-2026-10/manual_seg1.py'); op=importlib.util.module_from_spec(spec);spec.loader.exec_module(op)
def test_real_manual_bridge(tmp_path):
    stage=dataset(tmp_path/'origin'); root=tmp_path/'views';root.mkdir(); source={'stage':str(stage),'final':str(tmp_path/'notpublished')};old,new=[root/k for k in ('one','two')]; manifests=[]
    for i,(d,oldname,rows) in enumerate([(old,'one.npz',4),(new,'two.npz',3)]):
        d.mkdir(); name=f'train-{i:06d}.npz';os.link(stage/oldname,stage/name);os.link(stage/name,d/name); val='val-000000.npz';
        if i==0: os.link(stage/'three.npz',stage/val)
        os.link(stage/val,d/val);m={'kind':'offchess.bc.segment.v1','source':source,'bounds':[i,i+1],'splits':{'train':[name],'val':[val],'test':[]},'shard_counts':{name:rows,val:2},'shard_sha256':{k:op.digest(d/k) for k in (name,val)}};f=d/'manifest.json'; f.write_text(json.dumps(m));manifests.append(f)
    o,n=manifests;run=tmp_path/'run';args=['bc','--out',str(run),'--steps','2','--batch-size','2','--eval-steps','0','--threads','1'];main(args+['--data',str(old),'--config','tiny']);last=run/'last.pt';pin=tmp_path/'saved.pt';os.link(last,pin);before,_=_load(last,'bc'); opts={'pin_hash':op.digest(pin),'old_hash':op.digest(o),'new_hash':op.digest(n),'bounds':(0,1,2),'base_step':2};
    with pytest.raises(ValueError): op.move_once(last,pin,o,n,**dict(opts,bounds=(0,2,3)))
    assert last.samefile(pin);assert op.move_once(last,pin,o,n,**opts)==2;after,_=_load(last,'bc'); assert not last.samefile(pin) and op.digest(pin)==opts['pin_hash'];assert before['step']==after['step']==2 and after['cursor']=={'epoch':0,'shard':0,'offset':0}; assert torch.equal(after['rng']['torch'],before['rng']['torch']);assert all(torch.equal(v,after['model'][k]) for k,v in before['model'].items());assert all(torch.equal(before['optimizer']['state'][k]['exp_avg'],v['exp_avg']) for k,v in after['optimizer']['state'].items());main(['bc','--resume','--data',str(new),'--out',str(run),'--steps','3','--eval-steps','0','--threads','1']);assert _load(last,'bc')[0]['step']==3

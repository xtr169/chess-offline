"""Read the actual production boundary; migrate ONLY an independent COPY in private scratch."""
import sys, tempfile, shutil, json, os, hashlib, time
from pathlib import Path
import torch
from scripts import stream_bc as op
from offchess.stream_views import Views
from offchess.stream_move import move_checkpoint
from offchess.train import _load

def eq(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(eq(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(eq(x,y) for x,y in zip(a,b))
    return a==b

def run():
    b=op.BASE;j=op.JOB;last=op.RUN/'last.pt';first=b/'data/bc-stream-2026-10-30m/seg-000000';pin=j/'handoff-audit/initial-bc-8175.pt'
    assert not (j/'continuation.release').exists() and op.text(j/'manual-1.done')=='24529' and op.text(j/'release')==op.MANUAL
    stamp=op.file_id(last); torch.set_num_threads(2)
    op.producer();started=op.decimal_file(j/'started_epoch');op.manual_evidence(first,pin,started,started+32*3600)
    views=Views(b,first); chain=op.Chain(views,first);before=op.checkpoint(last);old=op.recover(chain,last,before)
    assert old.end==before.step==24529 and before.cursor==(1,0,0) and chain.number==1
    print('native read-only preflight verified live end',before.step,'source hashes',op.FIRST_SHA,old.sha,flush=True)
    # Never create a seg-* directory in the production dataset from QA, never use the trainer/GPU.
    with tempfile.TemporaryDirectory(dir=Path.cwd(),prefix='shadow-') as temp:
        work=Path(temp);view=work/'shadow-view';view.mkdir(); source=views._active();assert source is not None and (source/'train-002560.npz').is_file()
        doc=views._view(view,source,1536,2560,link=True); m=view/'manifest.json';m.write_text(json.dumps(doc,sort_keys=True,indent=2)+'\n');dest=work/'last.pt';shutil.copyfile(last,dest);assert not dest.samefile(last)
        move_checkpoint(dest,old.manifest,m,expected_start_step=old.origin);z=op.checkpoint(dest); layout=op.layout(m,hashlib.sha256(m.read_bytes()).hexdigest(),doc,old.end,0);op.verify_state(z,layout);op.receipt(dest,old,layout)
        prev=_load(last,'bc')[0];nxt=_load(dest,'bc')[0]; compare=sorted(prev.keys()-{'cursor','dataset'});assert all(eq(prev[k],nxt[k]) for k in compare)
        assert z.step==24529 and z.cursor==(0,0,0) and stamp==op.file_id(last) and op.checkpoint(last)==before
        print('NATIVE_PREFLIGHT_OK',json.dumps({'step':z.step,'new_cursor':z.cursor,'range':doc['bounds'],'rows':doc['counts']['train'],'target':layout.end,'segment_sha':layout.sha,'compared':compare,'live_inode_unchanged':True,'release_published':(j/'continuation.release').exists()}),flush=True)
if __name__=='__main__':run()

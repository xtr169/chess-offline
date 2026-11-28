"""One-time operations runbook: bridge two explicitly verified immutable BC views; never reset weights."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import subprocess
from offchess.train import _load, atomic_save

def require(ok, msg):
    if not ok: raise ValueError(msg)
def digest(path):
    with path.open('rb') as f: return hashlib.sha256(f.read()).hexdigest() if path.stat().st_size<1<<20 else hashlib.file_digest(f,'sha256').hexdigest()
def note(path, text):
    tmp=path.with_name('.'+path.name+'.tmp');tmp.write_text(text+'\n');os.replace(tmp,path)
def move_once(last,pin,old,new,*,old_hash,new_hash,pin_hash,bounds,base_step):
    require(last.samefile(pin) and digest(pin)==pin_hash,'unexpected live or pinned checkpoint'); require(digest(old)==old_hash and digest(new)==new_hash,'manifest changed')
    a,b=[json.loads(x.read_text()) for x in (old,new)];lo,mid,end=bounds
    require(a['kind']==b['kind']=='offchess.bc.segment.v1' and a['source']==b['source'] and a['bounds']==[lo,mid] and b['bounds']==[mid,end],'source/segment identity'); require(a['splits']['val']==b['splits']['val'] and not a['splits']['test'] and not b['splits']['test'],'held-out identity');stage=Path(a['source']['stage']);stage=stage if stage.is_dir() else Path(a['source']['final']);
    for obj,root,i,k in [(a,old.parent,lo,mid),(b,new.parent,mid,end)]:
        require(obj['splits']['train']==[f'train-{x:06d}.npz' for x in range(i,k)],'gapped/overlapping train shards');require(all((root/f).samefile(stage/f) for f in obj['splits']['train']+obj['splits']['val']),'not the verified source inodes')
    require(all(a['shard_sha256'][v]==b['shard_sha256'][v] and (old.parent/v).samefile(new.parent/v) for v in a['splits']['val']),'validation drift')
    ck,_=_load(last,'bc');bs=ck['settings']['batch_size']; require(ck['dataset']=={'manifest':str(old),'sha256':old_hash} and ck['step']==base_step and ck['cursor']=={'epoch':1,'shard':0,'offset':0},'not exactly at end of previous view'); require(lo==0 and sum((a['shard_counts'][n]+bs-1)//bs for n in a['splits']['train'])==base_step and ck['optimizer']['state'] and ck['rng'],'checkpoint is not a full first epoch');
    # The only two changes are the dataset identity and its LOCAL cursor. Preserve the full optimizer/model/RNG/global step.
    ck['dataset']={'manifest':str(new),'sha256':new_hash};ck['cursor']={'epoch':0,'shard':0,'offset':0}; atomic_save(last,ck)
    return sum((b['shard_counts'][n]+bs-1)//bs for n in b['splits']['train'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--job',type=Path,required=True);p.add_argument('--first',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--hours',type=int,required=True);args=p.parse_args();b=args.base;j=args.job;old=args.first/'manifest.json';new=args.first.parent/'seg-000001/manifest.json';last=args.run/'last.pt';deadline=int((j/'started_epoch').read_text())+args.hours*3600
    require(b==Path('/root/autodl-tmp/chess-offline') and j==b/'jobs/bc-2026-10-30m' and args.run==b/'runs/bc-2026-10-30m' and args.hours==32 and time.time()<deadline,'run identity or deadline');require((j/'status').read_text().strip()=='BC_STREAM','requires original single cloud supervisor'); require(not (j/'manual-1.start.json').exists(),'already used one-shot');pin=j/'handoff-audit/initial-bc-8175.pt'
    n=move_once(last,pin,old,new,old_hash='e399e5d816e568a15401cbc081f7b9de7532708193c9a0561cca108f7db487b6',new_hash='1ec4cb17d5f9356eef9655a5223ba8ce5bcd97da86130eb8ad3146985e5e208b',pin_hash='d9f98aeffb8065d7e8f49eb646c6758caaab5e29d935fd9e21bcc26321c286dc',bounds=(0,512,1536),base_step=8175); end=8175+n;require(end==24529,'unexpected number of steps'); note(j/'manual-1.start.json',json.dumps({'from_step':8175,'target_step':end,'range':[512,1536],'manifest':str(new),'rollback':str(pin),'started_at':time.time()}));print('MANUAL_SEGMENT_1 resume step=8175 train [512,1536) end_step='+str(end),flush=True)
    cmd=[sys.executable,'-u','-m','offchess.train','bc','--resume','--data',str(new.parent),'--out',str(args.run),'--config',str(b/'code/configs/pro6000-100m.json'),'--device','cuda:0','--amp','bf16','--threads','2','--batch-size','256','--lr','.0001','--weight-decay','.01','--seed','42','--tensorboard','--log-every','25','--eval-every','500','--eval-steps','8','--save-every','500']
    subprocess.run(cmd+['--steps','8200'],check=True);subprocess.run(cmd+['--steps',str(end)],check=True); note(j/'manual-1.done',str(end));print('MANUAL_SEGMENT_1 finished; waiting in cloud for audited next release',flush=True)
    # Same remote supervisor/lock; never re-run this segment, nor start a new stage without a verified release.
    marker=j/'continuation.release'
    while time.time()<deadline and not marker.is_file(): time.sleep(5)
    if time.time()>=deadline: return
    h=marker.read_text().strip();require(len(h)==40 and set(h)<=set('0123456789abcdef'),'invalid continuation release');root=j/('release-'+h);require(subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()==h and not subprocess.check_output(['git','-C',str(root),'status','--porcelain'],text=True).strip(),'unclean continuation checkout'); require(root.resolve()!=Path(__file__).resolve().parents[2],'refuse recursive manual release');os.chdir(root);os.environ['PYTHONPATH']=str(root);os.execv(sys.executable,[sys.executable,'-u',str(root/'scripts/stream_bc.py'),*sys.argv[1:]])
if __name__=='__main__':main()

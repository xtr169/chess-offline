"""Ops bootstrap: immutable verified view of a prefix of train shards and fixed val shards."""
import hashlib,json,os,sys,zipfile,stat,time,tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
base=Path('/root/autodl-tmp/chess-offline'); j=base/'jobs/bc-2026-10-30m'; producer=base/'jobs/prepare-2026-10-30m'; final=base/'data/rated-2026-10-30m-v1'; root=base/'data/bc-stream-2026-10-30m'; root.mkdir(mode=0o700,exist_ok=True);out=root/'seg-000001';assert not out.exists();
assert (producer/'status').read_text().strip()=='RUNNING'; stages=list((base/'data').glob('.offchess-prepare-*/dataset')); assert len(stages)==1; stage=stages[0]; raw=base/'data/raw/.fetch-2026-10'; sha='043906ebfade1bfeb7c00087590fac505370936c028525e4722e2dbd4986ae86';assert (raw/'status').read_text().strip()=='VERIFIED' and (raw/'verified.sha256').read_text().split()[0]==sha
splits={'train':[f'train-{i:06d}.npz' for i in range(512,1536)],'val':[f'val-{i:06d}.npz' for i in range(8)],'test':[]}; assert (stage/'train-001536.npz').is_file() and (stage/'val-000008.npz').is_file(), 'need following shard in both splits to establish completion'
required={k+'.npy' for k in ('s','sn','m','mn','a','z','end','remaining','reply','material','root','prefix','game_hash','legal')}
with tempfile.TemporaryDirectory(dir=root,prefix='.snapshot-') as tmp:
 t=Path(tmp)/'verified';t.mkdir();
 def check(name):
  src=stage/name;p=t/name;assert stat.S_ISREG(src.lstat().st_mode) and not src.is_symlink();os.link(src,p); a=p.stat(); assert a.st_size>0
  with zipfile.ZipFile(p) as z:
   assert len(z.namelist())==len(required) and set(z.namelist())==required and z.testzip() is None,name
  with np.load(p,allow_pickle=False) as z: n=len(z['a']); assert 0<n<=4096
  with p.open('rb') as f: h=hashlib.file_digest(f,'sha256').hexdigest()
  b=p.stat();assert (a.st_ino,a.st_size,a.st_mtime_ns)==(b.st_ino,b.st_size,b.st_mtime_ns); return (name,n,h)
 with ThreadPoolExecutor(4) as pool: verified=list(pool.map(check,splits['train']+splits['val']))
 ns={x:n for x,n,h in verified};hashes={x:h for x,n,h in verified};m={'version':1,'kind':'offchess.bc.segment.v1','source':{'archive_sha256':sha,'prepare_git':'6bb1fb0dbd99fde7e836434f115e5ad864779247','max_games':30000000,'per_game':4,'split_seed':42,'stage':str(stage),'final':str(final)},'bounds':[512,1536],'splits':splits,'shard_counts':ns,'shard_sha256':hashes,'counts':{s:sum(ns[k] for k in ls) for s,ls in splits.items()}}; body=(json.dumps(m,sort_keys=True,indent=2)+'\n').encode();(t/'manifest.json').write_bytes(body);os.rename(t,out);steps=sum((ns[k]+255)//256 for k in splits['train']);(j/'manual-seg1.steps').write_text(str(steps)+'\n'); print('PUBLISHED',out,'counts',m['counts'],'epoch_steps',steps,'manifest_sha256',hashlib.sha256(body).hexdigest(),flush=True)

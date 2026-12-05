"""Fixed cloud driver; all paths are explicit, no auto-resume or stage discovery."""
import argparse
import gc
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import tempfile

import chess
import numpy as np
import torch

BCSHA='6daecd148cc3a9ac06f68e70f8d4c1dfec36beedb219c2ee47fafaa471812ab2'
DATA='04b54cc17951ebac79b5486feab63206dfdc869e9bebbcc1ca3bc0e2ae848c45'
BOOKS=Path(__file__).resolve().parents[1]/'benchmarks'


def save(path, value):
    with path.open('x',encoding='utf8') as f: json.dump(value,f,sort_keys=True,indent=2,allow_nan=False); f.write('\n')


def get(path): return json.loads(path.read_text(encoding='utf8'))


def book():
    from run_bc_mode import panels, _history
    olds=panels()+get(BOOKS/'rankprobe-v1/openings.json'); new=get(BOOKS/'distill-rank4-200k-v1/openings.json')
    a,b=[_history(x) for x in olds],[_history(x) for x in new]
    assert len(olds)==128 and len(new)==len({x['eco'] for x in new})==len({h[-1] for h in b})==64
    assert not {x['eco'] for x in olds}&{x['eco'] for x in new} and not {h[-1] for h in a}&{k for h in b for k in h} and not {h[-1] for h in b}&{k for h in a for k in h[7:]}
    return new


def first256(path):
    meta=get(path/'cache.json'); part=path/meta['parts'][0]['file']; h=hashlib.sha256()
    with np.load(part,allow_pickle=False) as z:
        d={k:z[k][:256] for k in ('s','m','legal','a','prior','raw','choice','gate','cand','q','win','source_shard','source_row','game_hash')}
    assert len(d['a'])==256
    for i in range(256):
        mask=d['legal'][i]>=0
        for k in sorted(d):
            row=d[k][i];h.update(np.asarray(row[mask] if k in ('legal','prior') else row).tobytes())
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('mode',choices=('preflight','cache','train','val','arena','verify'))
    for name in ('job','run','bc','data','oldrows'): ap.add_argument(name,type=Path)
    a=ap.parse_args();j,r,k,d=a.job,a.run,a.bc,a.data; cache=j/'cache'; out=j/'acceptance'; openings=book()
    torch.manual_seed(42);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    from offchess.bc_mode_picker import BCModePicker
    from offchess.kd4_cache import build_cache
    from offchess.kd4_train import train_pair
    if a.mode=='preflight':
        teacher=BCModePicker.from_bc(k,device='cuda:0',amp=True,batch_size=64)
        with a.oldrows.open() as f: rows=[json.loads(s) for s in islice(f,32)]
        boards=[]
        for row in rows:
            b=chess.Board(row['fen']);b.push_uci(row['setup']);boards.append(b)
        assert len(boards)==32 and teacher.pick(boards,'policy')==[x['raw_bc_top1']['move'] for x in rows]
        assert teacher.pick(boards,'lookahead4')==[x['decisions']['4']['bc']['move'] for x in rows]
        with tempfile.TemporaryDirectory(dir=j) as td:
            cp=Path(td)/'cache';tp=Path(td)/'try'; build_cache(teacher,d,cp,nrows=256,seed=20261205,block=256,formal=False)
            del teacher;gc.collect();torch.cuda.empty_cache(); train_pair(k,cp,tp,device='cuda:0',amp=True,formal=False,batch_size=256)
            proof={}
            for arm in ('student','control'):
                p=torch.load(tp/arm/'last.pt',map_location='cpu',weights_only=True,mmap=True)
                assert p['role']==arm and (p['rows'],p['step'])==(256,1);proof[arm]={'rows':p['rows'],'step':p['step']};del p
            report=dict(parent=BCSHA,teacher_probe_both_exact=32,source_rows=256,changed=get(cp/'cache.json')['changed'],first256_sha256=first256(cp),throwaway_one_step=proof)
            save(j/'native-firstbatch.json',report);print('NATIVE_PREFLIGHT_OK',report,flush=True)
    elif a.mode=='cache':
        teacher=BCModePicker.from_bc(k,device='cuda:0',amp=True,batch_size=64);build_cache(teacher,d,cache,nrows=200000,seed=20261205,block=4096,formal=True)
        m=get(cache/'cache.json');assert m['count']==200000 and m['manifest_sha256']==DATA and first256(cache)==get(j/'native-firstbatch.json')['first256_sha256']
        print('CACHE_SEALED',m['count'],m['changed'],len(m['parts']),flush=True)
    elif a.mode=='train':
        train_pair(k,cache,r,device='cuda:0',amp=True,formal=True,batch_size=256)
    elif a.mode=='val':
        from offchess.batches import Shards
        from offchess.model import ChessNet
        from offchess.train import evaluate
        ds=Shards(d); assert ds.digest==DATA and len(ds.splits['val'])==8 and not ds.splits['test']; report={}
        for arm in ('bc','control','student'):
            p=torch.load(k if arm=='bc' else r/arm/'last.pt',map_location='cpu',mmap=True,weights_only=True);net=ChessNet(**p['model_config']);net.load_state_dict(p['model'],strict=True);del p
            net=net.to('cuda:0').eval().requires_grad_(False);v=evaluate(net,ds,'val',batch_size=256,steps=1000,device=torch.device('cuda:0'),amp=True)
            assert v['positions']==32317 and v['known_wdl']==21675;report[arm]=v;del net;gc.collect();torch.cuda.empty_cache()
        for arm in ('control','student'):
            for field in ('wdl_nll','value_rmse','value_mae','end_value_mae'): assert report[arm][field]==report['bc'][field],(arm,field)
        save(j/'fixed-val.json',report)
    elif a.mode=='arena':
        from eval_kd4 import evaluate_and_play
        evaluate_and_play(k,r,cache,a.oldrows,openings,out,device='cuda:0',amp=True,formal=True)
    else:
        results={}
        for mode in ('kd-student-bc','kd-student-control'):
            z=get(out/mode/'arena.json');assert z['formal'] and z['n_pairs']==64 and z['n_games']==128 and len(list((out/mode/'games').glob('*.pgn')))==128;results[mode]={key:z[key] for key in ('complete_pairs','complete_pair_score','complete_pair_ci95','all_game_score_interval','unpaired_wdlu')}
        meta=get(cache/'cache.json');assert meta['count']==sum(x['n'] for x in meta['parts'])==200000
        for arm in ('student','control'):
            p=torch.load(r/arm/'last.pt',map_location='cpu',mmap=True,weights_only=True);assert (p['role'],p['step'],p['rows'])==(arm,782,200000);del p
        save(j/'accepted.json',dict(parent=BCSHA,rows_each=meta['count'],steps_each=782,changed_labels=meta['changed'],raw_only_arenas=results));print('AUDITED_MATCHED_PILOT',results,flush=True)

if __name__=='__main__': main()

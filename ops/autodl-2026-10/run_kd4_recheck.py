"""Orchestration of the fixed raw-only replication. Only new job directories are writable."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

BOOKS = Path(__file__).resolve().parents[1]/'benchmarks'
BENCH = BOOKS/'kd4-recheck-1024-v1'
MODES = {'kd-student-bc':'bc', 'kd-student-control':'control'}


def load(path): return json.loads(path.read_text(encoding='utf-8'))

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def dump(path,data):
    with path.open('x',encoding='utf-8') as f: json.dump(data,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')


def read_book():
    from run_bc_mode import _history
    old=sum((load(BOOKS/n/'openings.json') for n in ('rankprobe-v1','bc-rank4-policy-v1','distill-rank4-200k-v1')),[])
    new=load(BENCH/'openings.json'); assert len(old)==192 and len(new)==len({o['id'] for o in new})==1024
    oh,nh=[_history(x) for x in old],[_history(x) for x in new]
    assert len({h[-1] for h in nh})==1024 and not {h[-1] for h in oh}&{p for h in nh for p in h} and not {h[-1] for h in nh}&{p for h in oh for p in h[7:]}
    assert Counter(x['eco'][0] for x in new)==dict(A=133,B=207,C=437,D=157,E=90)
    return new


def summarize_all(j,book):
    from offchess.recheck_stats import summarize
    out=j/'summary'; out.mkdir(exist_ok=False); results={}
    for mode,opponent in MODES.items():
        root=j/'results'/mode; blocks=sorted(root.glob('block-*')); assert len(blocks)==16
        games=[]; network_decisions=0
        for idx,b in enumerate(blocks):
            z=load(b/'audit.json'); assert z['n_games']==128 and z['extra_nodes']==0
            assert {g['opening_id'] for g in z['games']}=={o['id'] for o in book[idx*64:(idx+1)*64]}
            for name,digest in z['artifacts_sha256'].items(): assert sha(b/name)==digest,(mode,idx,name)
            assert len(list((b/'games').glob('*.pgn')))==128 and len(z['games'])==128
            assert all(u['extra_nodes']==0 for u in z['picker_usage_delta'].values()); network_decisions+=sum(x['decisions'] for x in z['picker_usage_delta'].values()); games.extend(z['games'])
        s=summarize(book,games,opponent,formal=True); assert s['n_games']==2048 and s['n_pairs']==1024; s['actual_root_decisions']=network_decisions; s['actual_child_nodes']=0; s['verified_pg_count']=len(games); dump(out/(mode+'.json'),s)
        results[mode]={k:s[k] for k in ('n_games','n_pairs','complete_pairs','unpaired_wdlu','complete_pair_score','complete_pair_ci95','all_game_score_interval','eco_ci95')}
    dump(out/'both-endpoints.json',dict(verified_games=4096,old_pilot_included=False,book_sha256=sha(BENCH/'openings.json'),arms=results))


def archive(j):
    res=j/'results'; summ=j/'summary'; assert load(summ/'both-endpoints.json')['verified_games']==4096
    assert (j/'label-funnel.json').is_file() and (res/'play-receipt.json').is_file(); file=j/'KD4-recheck-4096games.zip'
    with ZipFile(file,'x',ZIP_DEFLATED) as z:
        for f in [*sorted(summ.glob('*.json')),j/'label-funnel.json',res/'play-receipt.json',j/'inputs.sha256',j/'revision',BENCH/'openings.json',BENCH/'seal.json',Path(__file__).resolve().parents[2]/'docs/kd4-recheck-1024.md']:
            z.write(f,f.name)
        for mode in MODES:
            blocks=sorted((res/mode).glob('block-*')); games=sorted((res/mode).glob('block-*/games/*.pgn')); assert len(blocks)==16 and len(games)==2048
            for b in blocks:
                for f in [b/'game.jsonl',b/'arena.json',b/'audit.json',*sorted((b/'games').glob('*.pgn'))]: z.write(f,f.relative_to(res).as_posix())
            z.writestr(mode+'/all-games.pgn','\n'.join(f.read_text().rstrip()+'\n' for f in games))
    with ZipFile(file) as z: assert z.testzip() is None


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('phase',choices=('play','summarize','diagnose','archive'))
    for arg in ('job','bc','run','prior','data'): ap.add_argument(arg,type=Path)
    a=ap.parse_args(); book=read_book()
    if a.phase=='summarize': return summarize_all(a.job,book)
    if a.phase=='archive': return archive(a.job)
    import torch
    torch.manual_seed(42);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8' and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if a.phase=='play':
        from recheck_play import run_recheck
        previous=a.prior/'acceptance/puzzles.json'; assert sha(previous)==load(a.prior/'acceptance/summary.json')['puzzles_sha256']
        run_recheck(a.bc,a.run,a.prior/'cache',book,previous,a.job/'results')
    else:
        from kd4_label_funnel import diagnose
        from offchess.model import ChessNet
        path=a.run/'student/last.pt';assert sha(path)=='d31fe6fc0176f6481d50590025ce96bd00b90a5e8a9c97037db2ddf3bde8c5a8';p=torch.load(path,weights_only=True,mmap=True,map_location='cpu');assert (p['role'],p['step'],p['rows'])==('student',782,200000)
        student=ChessNet(**p['model_config']);student.load_state_dict(p['model'],strict=True);del p;student.to('cuda:0').eval().requires_grad_(False)
        diagnose(student,a.prior/'cache',a.data,a.job/'label-funnel.json',device='cuda:0',amp=True,formal=True)

if __name__=='__main__': main()

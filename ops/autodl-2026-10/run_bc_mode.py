"""Read-only fixed-endpoint trial: identical online BC weights, different inference rules."""
import argparse
from collections import Counter
from itertools import islice
import json
import os
from pathlib import Path

import chess

BOOKS = Path(__file__).resolve().parents[1] / 'benchmarks'


def _history(line):
    b = chess.Board(); keys = []
    for u in line['uci'].split():
        assert u != '0000' and b.outcome(claim_draw=False) is None
        b.push_uci(u); keys.append(' '.join(b.fen().split()[:4]))
    assert 8 <= len(keys) <= 14 and len(keys) == len(set(keys)) and not b.is_check() and b.outcome(claim_draw=False) is None
    return keys


def panels():
    old = json.loads((BOOKS/'rankprobe-v1/openings.json').read_text())
    new = json.loads((BOOKS/'bc-rank4-policy-v1/openings.json').read_text())
    oh = [_history(x) for x in old]; nh = [_history(x) for x in new]
    assert len(new) == len({x['id'] for x in new}) == len({x['eco'] for x in new}) == len({h[-1] for h in nh}) == 64
    assert len(old) == 64 and not {x['eco'] for x in old} & {x['eco'] for x in new}
    assert not {h[-1] for h in oh} & {k for h in nh for k in h}
    assert not {h[-1] for h in nh} & {k for h in oh for k in h[7:]}
    assert Counter(x['eco'][0] for x in new) == dict(A=13,B=13,C=13,D=13,E=12)
    return new


def dump(path, data):
    with path.open('x',encoding='utf8') as f: json.dump(data,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('mode',choices=['play','audit']); ap.add_argument('bc',type=Path); ap.add_argument('out',type=Path); ap.add_argument('--control',type=Path)
    a = ap.parse_args(); openings = panels()
    if a.mode=='audit':
        from audit_bc_mode import audit
        audit(a.out, openings); return
    import torch
    from offchess.bc_mode_picker import BCModePicker
    from offchess.paired_arena import run_arena
    torch.manual_seed(42); torch.set_num_threads(2); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    picker=BCModePicker.from_bc(a.bc,device='cuda:0',amp=True,batch_size=64)
    assert a.control and not picker.bc_net.training and not any(p.requires_grad for p in picker.bc_net.parameters())
    with a.control.open() as f: rr=[json.loads(s) for s in islice(f,32)]
    assert len(rr)==32; boards=[]
    for r in rr:
        b=chess.Board(r['fen']); b.push_uci(r['setup']); boards.append(b)
    prev={'policy':[r['raw_bc_top1']['move'] for r in rr], 'lookahead4':[r['decisions']['4']['bc']['move'] for r in rr]}
    for role in prev:
        actual=picker.pick(boards,role); assert actual==prev[role],(role, list(zip(actual,prev[role])))
    control={r:dict(cs) for r,cs in picker.usage.items()}
    dump(a.out/'control.json',dict(n=32,both_exact=True,lookup='previous fixed puzzle rows, not new opening book',usage=control))
    print('NATIVE_CONTROL_EXACT: raw policy 32/32; lookahead4 32/32; one read-only BC checkpoint',flush=True)
    run_arena(picker,openings,a.out,cap=512,group_size=16,formal=True,mode='bc4-policy')
    usage={r:{k:v-control[r][k] for k,v in cs.items()} for r,cs in picker.usage.items()}
    dump(a.out/'usage.json',usage)


if __name__ == '__main__':
    main()

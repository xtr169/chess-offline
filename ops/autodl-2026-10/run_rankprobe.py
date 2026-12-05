"""Registered read-only invocation for the BC/heads puzzle diagnostic and 64 paired openings."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / 'benchmarks' / 'rankprobe-v1'


def panels():
    p = json.loads((HERE / 'puzzles.json').read_text())
    o = json.loads((HERE / 'openings.json').read_text())
    assert Counter(x['kind'] for x in p) == {'mate1': 256, 'mate2': 256, 'other': 512}
    assert len({x['id'] for x in p}) == len({x['game'] for x in p}) == len(p) == 1024
    assert all(len(x['game']) == 8 and x['game'].isalnum() for x in p)
    assert len(o) == len({x['id'] for x in o}) == len({x['eco'] for x in o}) == 64
    return p, o


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=('tactics', 'arena', 'audit'))
    ap.add_argument('bc', type=Path); ap.add_argument('heads', type=Path)
    ap.add_argument('out', type=Path)
    a = ap.parse_args(); puzzles, openings = panels()
    if a.mode == 'audit':
        from audit_rankprobe import audit
        audit(a.out, puzzles, openings)
        return
    import torch
    from offchess.ranksearch import RankSearch
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_bf16_supported() or os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise RuntimeError('Expected native BF16 and registered cuBLAS workspace')
    ranker = RankSearch.from_files(a.bc, a.heads, device='cuda:0', amp=True, batch_size=64)
    if a.mode == 'tactics':
        from offchess.tactic_probe import run_tactics
        run_tactics(ranker, puzzles, a.out, group_size=32)
    else:
        from offchess.paired_arena import run_arena
        run_arena(ranker, openings, a.out, cap=512, group_size=16, formal=True)


if __name__ == '__main__':
    main()

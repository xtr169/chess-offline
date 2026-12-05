"""Independent PGN and cohort audit; no CUDA, model or reference-based play."""
import json
from collections import Counter
from pathlib import Path

import chess
import chess.pgn


def audit(out, puzzles, openings):
    out = Path(out)
    for name in ('tactics.json', 'arena.json'):
        assert isinstance(json.loads((out / name).read_text()), dict)
    rows = [json.loads(t) for t in (out / 'tactics-rows.jsonl').read_text().splitlines()]
    assert len(rows) == len(puzzles) == 1024
    tactic_summary = json.loads((out / 'tactics.json').read_text())
    puzzle_map = {p['id']: p for p in puzzles}
    assert len({r['id'] for r in rows}) == 1024 and {r['id'] for r in rows} == set(puzzle_map)
    for subset, expected in [(rows, tactic_summary['overall'])] + [([r for r in rows if r['kind']==kind], v) for kind,v in tactic_summary['by_kind'].items()]:
        assert sum(r['moves'][0] in r['accepted'] for r in subset) == expected['raw_bc']['top1']['correct']
        for k in (4,8):
            K=str(k); coverage=sum(bool(set(r['moves'][:k]).intersection(r['accepted'])) for r in subset)
            assert coverage == expected['raw_bc']['coverage'][K]['covered']
            for role in ('bc','heads','wdl'):
                fixed=broken=correct=0
                for r in subset:
                    assert all(r[n] == puzzle_map[r['id']][n] for n in ('game','fen','setup','ref','kind'))
                    idx=max(range(min(k,len(r['moves']))),key=lambda i:(r['win'][i],r['q'][role][i],-i))
                    pick=r['moves'][idx]; was=r['moves'][0] in r['accepted']; now=pick in r['accepted']
                    assert pick==r['decisions'][K][role]['move']
                    fixed+=now and not was; broken+=was and not now; correct+=now
                e=expected['reranked'][K][role]; assert (fixed,broken,correct,fixed-broken,len(subset)) == (e['fixed'],e['broken'],e['correct'],e['net'],e['total'])
    # Match actual move sequences to sealed histories; neither PGN tags nor the arena's counters prove a fair swap.
    by_prefix = {tuple(x['uci'].split()): x['id'] for x in openings}
    histories = dict()
    for fn in out.rglob('*.pgn'):
        with fn.open(encoding='utf8') as f:
            game = chess.pgn.read_game(f)
            assert game is not None and not game.errors and chess.pgn.read_game(f) is None, fn
        moves = list(game.mainline_moves()); line = tuple(m.uci() for m in moves)
        assert game.board().fen() == chess.STARTING_FEN
        # A few different opening lengths may give overlapping prefixes. Use the declared ID if ambiguous.
        matched = [(k, v) for k, v in by_prefix.items() if line[:len(k)] == k]
        if len(matched) != 1:
            tags = set(game.headers.values())
            matched = [(k, v) for k, v in matched if str(v) in tags]
        assert len(matched) == 1, (fn, matched)
        pref, pair = matched[0]; white, black = (game.headers[c].lower() for c in ('White','Black'))
        heads_white, heads_black = 'heads' in white, 'heads' in black
        assert heads_white != heads_black and 'bc' in (black if heads_white else white)
        key = (pair, heads_white); assert key not in histories
        b = game.board()
        for m in moves:
            assert b.outcome(claim_draw=False) is None and b.is_legal(m)
            b.push(m)
        rule = b.outcome(claim_draw=False); extra = len(moves)-len(pref)
        assert 0 <= extra <= 512
        result = game.headers['Result']
        assert (rule is None and extra == 512 and result == '*') or (rule is not None and rule.result() == result), fn
        tag = 'U' if result == '*' else 'D' if result == '1/2-1/2' else 'W' if (result=='1-0')==heads_white else 'L'
        histories[key] = tag
    assert len(histories) == 128 and all((p['id'], c) in histories for p in openings for c in (False,True))
    out_counts={g: sum(v == g for v in histories.values()) for g in 'WDLU'}
    report_arena = json.loads((out/'arena.json').read_text())
    assert report_arena['formal'] and report_arena['n_pairs']==64 and report_arena['n_games']==128
    assert out_counts==report_arena['unpaired_wdlu']
    rc = [json.loads(line) for line in (out/'game.jsonl').read_text().splitlines()]
    assert len(rc)==len({r['game_id'] for r in rc})==128
    for r in rc:
        with (out/r['pgn']).open() as f: header=chess.pgn.read_headers(f)
        assert header is not None and header['Result']==r['result'] and header['White']==r['white_role'] and header['OpeningID']==str(r['pair_id'])
    score={'W':1.0,'D':0.5,'L':0.0}; pairs=[]
    for p in openings:
        two=[histories[(p['id'],c)] for c in (False,True)]
        if 'U' not in two:
            pairs.append(sum(score[x] for x in two)/2)
    mean = sum(pairs)/len(pairs) if pairs else None
    assert len(pairs) == report_arena['complete_pairs'] and mean == report_arena['complete_pair_score']
    points=out_counts['W']+0.5*out_counts['D']
    assert report_arena['all_game_score_interval'] == [points/128,(points+out_counts['U'])/128]
    assert report_arena['methods']['bootstrap']['unit']=='complete two-game pair'
    report={'pgn_count':len(histories),'puzzle_rows':len(rows),'opening_pairs':64,'complete_pairs':len(pairs),'heads_counts_from_replayed_pgn':out_counts,'complete_pair_score':mean}
    with (out / 'independent-audit.json').open('x') as f: json.dump(report,f,sort_keys=True,allow_nan=False); f.write('\n')
    print(report)

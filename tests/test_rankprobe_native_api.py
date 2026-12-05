"""Small genuine ChessNet checkpoint round-trip; never use the trained artifacts in CI."""
import copy
import tempfile
import unittest
from pathlib import Path

import chess
import torch
from offchess.model import ChessNet
from offchess.ranksearch import RankSearch
from offchess.paired_arena import run_arena
from offchess.tactic_probe import run_tactics


class NativeApi(unittest.TestCase):
    def test_checkpoint_to_two_capped_pgns(self):
        cfg=dict(d=16,heads=2,layers=1,dropout=0.0)
        n=ChessNet(**cfg); t=copy.deepcopy(n)
        with torch.no_grad(): t.value_residual.bias.add_(0.3)
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)
            for name,net,st,step in [('bc',n,'bc',996159),('heads',t,'td',10000)]:
                torch.save(dict(format='offchess.training.v1',model_config=cfg,stage=st,step=step,model=net.state_dict(),settings={'td_freeze_backbone':True,'td_outcome_weight':.1}),d/f'{name}.pt')
            rank=RankSearch.from_files(d/'bc.pt',d/'heads.pt',device='cpu',amp=False,batch_size=4)
            self.assertFalse(rank.bc_net.training or rank.heads_net.training)
            p=[dict(id='smoke',game='notreal1',fen=chess.STARTING_FEN,setup='e2e4',ref='c7c5',kind='other',rating=1500)]
            o=[dict(id='smoke',name='test Ruy Lopez',eco='C67',uci='e2e4 e7e5 g1f3 b8c6 f1b5 g8f6 e1g1 f6e4')]
            s=run_tactics(rank,p,d/'out',group_size=1)
            a=run_arena(rank,o,d/'out',formal=False,cap=2,group_size=2)
            self.assertEqual(s['overall']['total'],1)
            self.assertEqual(a['unpaired_wdlu']['U'],2); self.assertEqual(a['complete_pairs'],0)
            self.assertIsNone(a['complete_pair_score']); self.assertEqual(a['all_game_score_interval'],[0.,1.])
            self.assertEqual(len(list((d/'out'/'games').glob('*.pgn'))),2)

"""Tiny real optimizer updates before/after a cross-manifest transaction (native cloud and local)."""
import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
import torch
from offchess import extension_move as move
from offchess.train import main as train
from test_train import game_shard

def _emulated_links():
    # PRoot relocates names into .l2s backing files and changes ctimes while
    # reading them. It does not provide the immutable POSIX inode semantics this
    # test is intended to attest. The deployment requires this test (not a skip)
    # on the native Linux training host.
    with tempfile.TemporaryDirectory() as probe:
        p=Path(probe); a=p/'probe'; a.touch(); os.link(a,p/'other')
        found=any(x.name.startswith('.l2s.') for x in p.iterdir())
        (p/'other').unlink(); a.unlink()
        return found

class SuffixRoundTrip(unittest.TestCase):
    def test_boundary_then_real_resume_on_new_train_only(self):
        if _emulated_links(): self.skipTest('native Linux immutable hard-link/ctime semantics required')
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root=Path(tmp); old=root/'old'; new=root/'new';run=root/'run';old.mkdir();new.mkdir()
            vt='val-000000.npz'; tt='train-000000.npz'
            game_shard(old/vt,'e2e4 c7c5');os.link(old/vt,new/vt)
            for base,line in ((old,'e2e4 c7c5 g1f3 d7d6'),(new,'d2d4 d7d5 c2c4')):
                game_shard(base/tt,line); hashes={n:hashlib.sha256((base/n).read_bytes()).hexdigest() for n in (vt,tt)}
                m={'splits':{'train':[tt],'val':[vt],'test':[]},'shard_counts':{tt:len(line.split()),vt:2},'shard_sha256':hashes}
                (base/'manifest.json').write_text(json.dumps(m))
            def invoke(base,step,resume=False):
                opts=['--resume'] if resume else ['--config','tiny','--batch-size','2','--lr','.0001','--seed','42']
                train(['bc','--device','cpu','--threads','1','--data',str(base),'--out',str(run),'--steps',str(step),'--eval-steps','1',*opts]);
            invoke(old,2);last=run/'last.pt';backup=root/'frozen-proof.pt';import shutil;shutil.copyfile(last,backup)
            om=old/'manifest.json';nm=new/'manifest.json';h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            opts=dict(old_sha=h(om),new_sha=h(nm),boundary=2)
            with self.assertRaises(ValueError):invoke(new,3,True)
            qa=move.preflight(root/'qa',backup,om,nm,**opts);self.assertTrue(qa['wrong_boundary_rejected'] and qa['wrong_resume_rejected'] and qa['source_unchanged'])
            rec=move.migrate(last,om,nm,**opts);self.assertTrue(rec['preserved']); val=torch.load(last,map_location='cpu',weights_only=True);self.assertEqual(val['cursor'],dict(epoch=0,shard=0,offset=0));self.assertEqual(val['step'],2)
            self.assertEqual(rec,move.migrate(last,om,nm,**opts));invoke(new,3,True);out=torch.load(last,map_location='cpu',weights_only=True);self.assertEqual(out['step'],3);self.assertEqual(out['dataset']['sha256'],h(nm));self.assertEqual(out['cursor'],dict(epoch=0,shard=0,offset=2));
            with self.assertRaises(ValueError):move.migrate(last,om,nm,**opts)

    def test_exact_tensor_bits_include_error_and_signed_zero(self):
        self.assertTrue(move.eq_state({'x': torch.tensor([float('nan'),-0.])},{'x': torch.tensor([float('nan'),-0.])}))
        self.assertFalse(move.eq_state(torch.tensor([-0.]),torch.tensor([0.])))
        self.assertFalse(move.eq_state({'steps':[2]},{'steps':[2.]}))

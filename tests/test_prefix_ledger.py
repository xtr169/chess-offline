import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from offchess.bc_prefix_ledger import completed_prefix

class CloseLedger(unittest.TestCase):
    def test_full_tail_and_repeated_or_incomplete_log(self):
        with TemporaryDirectory() as d:
            p = Path(d)/'log'; train=lambda s,n: json.dumps(dict(stage='bc',event='train',step=s,positions_since_log=n))+'\n'
            good=train(1,256)+json.dumps({'event':'eval','step':1})+'\n'+train(2,3)
            p.write_text(good); self.assertEqual(completed_prefix(p,2,259),(2,259))
            for bad,s,n in [(good+train(2,3),2,262),(good,2,512),(good,3,259),(good[:-1],2,259),(train(1,257),1,257)]:
                p.write_text(bad)
                with self.assertRaises(ValueError): completed_prefix(p,s,n)

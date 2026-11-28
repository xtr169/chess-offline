"""Finite native CPU-only acceptance. Disposable processes only; never pass this helper production PIDs."""
import contextlib
import hashlib
import json
import os
import select
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from offchess import linux_pidfd as pf
from test_prefix_ledger import CloseLedger
from test_cross_suffix import SuffixRoundTrip
from fixture_auto80_gate import FullCloudGate
from offchess import extension_gate as gate

class KernelHandles(unittest.TestCase):
    def test_close_boundary_not_process_group(self):
        # Exercise the actual kernel & Conda bridge. Child finishes by itself while its
        # parent is parked. Only local CPU test processes have handles in this test.
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            childsrc='''import sys,time,pathlib
r=pathlib.Path(sys.argv[1]); stop=time.monotonic()+10
while not (r/'finish').exists():
 if time.monotonic()>stop: raise SystemExit(93)
 time.sleep(.02)
(r/'clean').write_text('end')
'''
            parent='''import sys,pathlib,subprocess,os
r=pathlib.Path(sys.argv[1]); c=subprocess.Popen([sys.executable,'-c',sys.argv[2],str(r)]);(r/'pid').write_text(str(c.pid)); rc=c.wait();(r/'would-replay').write_text(str(rc))
'''
            p=subprocess.Popen([sys.executable,'-c',parent,str(d),childsrc],start_new_session=True)
            own=pf.pidfd_open(p.pid); ch=None
            try:
                limit=time.monotonic()+5
                while not (d/'pid').is_file() or not (d/'pid').read_text():
                    if time.monotonic()>limit: self.fail('fixture failed to spawn child')
                    time.sleep(.02)
                cid=int((d/'pid').read_text()); ch=pf.pidfd_open(cid); pf.pidfd_send_signal(own,0);pf.pidfd_send_signal(ch,0)
                self.assertNotIn(cid,(p.pid,os.getpid())); self.assertEqual(os.getsid(cid),p.pid)
                pp,pi=gate.pin_process(p.pid);cp,ci=gate.pin_process(cid); history=[]
                try:
                    def emit(phase,**facts):
                        history.append(phase)
                        if phase=='DRAINING': (d/'finish').touch()
                    self.assertEqual(gate.park_child_drain(pp,pi,cp,ci,emit=emit,deadline=time.time()+6),0)
                finally:
                    os.close(pp);os.close(cp)
                self.assertEqual(history,['DRAINING','DRAINED']); self.assertTrue((d/'clean').is_file())
                fields=Path(f'/proc/{cid}/stat').read_text().rsplit(')',1)[1].split(); self.assertEqual((fields[0],int(fields[1]),int(fields[49])),('Z',p.pid,0));self.assertFalse((d/'would-replay').exists()); pf.pidfd_send_signal(own,signal.SIGKILL);self.assertEqual(p.wait(timeout=3),-signal.SIGKILL)
            finally:
                if p.poll() is None:
                    pf.pidfd_send_signal(own,signal.SIGKILL);p.wait(timeout=3)
                os.close(own)
                if ch is not None:os.close(ch)

if __name__=='__main__':
    unittest.main(verbosity=2)

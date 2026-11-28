"""Cloud-kernel integration: the real gate, but a disposable CPU-only fake production tree."""
import fcntl
import hashlib
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from offchess import extension_gate as gate
from offchess.linux_pidfd import pidfd_open, pidfd_send_signal

class FullCloudGate(unittest.TestCase):
    def test_natural_final_save_before_retire_and_exclusive_ownership(self):
        # No live path is ever passed to wait_and_drain; all roots, command strings
        # and locks below resolve into a freshly-created temp directory.
        with tempfile.TemporaryDirectory() as temp:
            b=Path(temp);j=b/'jobs/prefix';run=b/'runs/prefix';root=j/('release-'+gate.CONT);manual=j/('release-'+gate.MANUAL); seg=b/'data/views'; first=seg/'seg-000000';last=seg/'seg-000023'; script=root/'scripts/stream_bc.py';launch=j/'first_start.sh';log=j/'train.log'; lock=j/'controller.lock'; canon=b/'data/original'; py=sys.executable
            for d in (run,manual,first,last,script.parent,root/'offchess',canon):d.mkdir(parents=True)
            for name,value in [('release',gate.MANUAL),('continuation.release',gate.CONT),('started_epoch','1795834740'),('status','BC_STREAM')]: (j/name).write_text(value+'\n')
            target='373626';ctrl=(py,'-u',str(script),'--base',str(b),'--job',str(j),'--first',str(first),'--run',str(run),'--hours','32');train=(py,'-u','-m','offchess.train','bc','--resume','--data'); opts=('--out',str(run),'--steps');cmd=train+(str(last),)+opts+(target,)
            (root/'offchess/__init__.py').touch();(root/'offchess/train.py').write_text(f'''import os,time\nfrom pathlib import Path\nr=Path({str(run)!r}); (r/'trainer.pid').write_text(str(os.getpid())); limit=time.time()+25\nwhile not (r/'finish').exists():\n if time.time()>limit:raise SystemExit(91)\n time.sleep(.02)\n(r/'last.pt').write_text('clean EOF 373626')\n''');script.write_text(f'''import os,fcntl,subprocess\nfrom pathlib import Path\nj=Path({str(j)!r});d=os.open(j,os.O_RDONLY|os.O_DIRECTORY);fcntl.flock(d,fcntl.LOCK_EX); (j/'ctl.pid').write_text(str(os.getpid()));subprocess.run({list(cmd)!r},check=True,pass_fds=(d,));(j/'old-replay').touch()\n''');
            import shlex
            launch.write_text(f'''#!/bin/bash\nset -e;umask 077; cd {manual}; exec 9>{lock}; flock -n 9; echo $$ >{j/'pid'}; trap 'rc=$?; if ((rc)); then echo FAILED >{j/'status'}; echo "$(date -Is) FAILED"; echo "exit=$rc"; fi' EXIT\ncd {root};export PYTHONPATH={root}; {shlex.join(ctrl)}\n''');
            subst=dict(B=b,J=j,RUN=run,ROOT=root,SCRIPT=script,LAUNCH=launch,LOCK=lock,SEGMENTS=seg,FINAL_DATA=str(canon),FINAL_SEG=str(last),PY=py,CTRL=ctrl,TRAIN=train,OPTIONS=opts)
            handles=[]; pair=[]; hist=[]
            try:
                with log.open('ab') as output, open('/dev/null','rb') as inp:
                    subprocess.run(['setsid','-f','bash',str(launch)],check=True,stdin=inp,stdout=output,stderr=output,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'})
                deadline=time.time()+20
                for path in [j/'pid',j/'ctl.pid',run/'trainer.pid']:
                    while not path.exists() or not path.read_text().strip():
                        if time.time()>deadline:self.fail('fixture did not start: '+log.read_text())
                        time.sleep(.02)
                    handles.append(pidfd_open(int(path.read_text())))
                with patch.multiple(gate,**subst):
                    self.assertEqual(gate.identify()['dispatched_steps'],373626)
                    def emit(phase,**facts):
                        hist.append(phase)
                        if phase=='DRAINING': (run/'finish').touch()
                    def proof():
                        self.assertEqual((run/'last.pt').read_text(),'clean EOF 373626'); self.assertFalse((j/'old-replay').exists());return True
                    pair=gate.wait_and_drain(before_retire=proof,emit=emit,deadline=deadline)
                self.assertEqual(hist,['ARMED','DRAINING','DRAINED','RETIRING','LEGACY_EXIT','LOCKED']);self.assertEqual((j/'status').read_text().strip(),'FAILED');self.assertFalse((j/'old-replay').exists());self.assertEqual(len(pair),2)
                for x in (lock,j):
                    fd=os.open(x,os.O_RDONLY)
                    try:
                        with self.assertRaises(BlockingIOError):fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    finally:os.close(fd)
            finally:
                for fd in pair:os.close(fd)
                for fd in reversed(handles):
                    try:pidfd_send_signal(fd,signal.SIGKILL)
                    except ProcessLookupError:pass
                    os.close(fd)

"""Low-priority, read-only preflight of the same original archive before extending it."""
import hashlib
import json
import os
import time
from pathlib import Path

BASE = Path('/root/autodl-tmp/chess-offline')
JOB = BASE/'jobs/prepare-2026-10-30m-to-80m'
RAW = BASE/'data/raw/lichess_db_standard_rated_2026-10.pgn.zst'
DIGEST = '043906ebfade1bfeb7c00087590fac505370936c028525e4722e2dbd4986ae86'
SIZE = 30_982_323_881


def stamp(st):
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def main():
    from fcntl import flock, LOCK_EX, LOCK_NB
    with (JOB/'source-check.lock').open('a') as lock, RAW.open('rb') as source:
        flock(lock, LOCK_EX | LOCK_NB)
        proof = JOB/'source-check.json'
        assert not proof.exists()
        expected = stamp(os.fstat(source.fileno())); assert expected[2] == SIZE
        h = hashlib.sha256(); start = time.monotonic(); wall = time.time(); done = 0
        print('Verifying monthly archive (200 MiB/s read cap); pid', os.getpid(), flush=True)
        while data := source.read(4 << 20):
            h.update(data); done += len(data)
            delay = done / (200 * 2**20) - (time.monotonic() - start)
            if delay > 0: time.sleep(delay)
        assert done == SIZE and h.hexdigest() == DIGEST and stamp(RAW.stat()) == expected == stamp(os.fstat(source.fileno()))
        record = dict(archive=RAW.name, sha256=h.hexdigest(), size_bytes=done, stat=expected, started=wall, finished=time.time())
        tmp=proof.with_suffix('.tmp'); tmp.write_text(json.dumps(record)+'\n'); os.replace(tmp,proof)
        print('Verified:', record, flush=True)


if __name__ == '__main__':
    main()

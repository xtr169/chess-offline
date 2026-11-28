"""One-shot Linux gate for the original BC launcher. Import from the NEW release.

deadline is an absolute Unix timestamp covering discovery, drain, authentication
and takeover. emit must synchronously persist in the NEW job. before_retire must
raise on failed authentication and return None or True on success. Both callbacks
must be bounded; neither may manipulate the legacy processes or locks.

Arm before the final dispatch. Sampling cannot undo an epoch that already
started, guarantee scheduling, or defend against an outside SIGCONT. A missed
window is a refusal, never permission to launch. No failure path resumes anyone.

Requires the same container/procfs, pidfds and ordinary Linux flock. Normal child
exit is read from its unreaped zombie while its verified parent is parked. Shell
exit is witnessed by its pidfd and its own EXIT-trap log. No ptrace, privileged
getfd, connector or remote process execution. No release marker is changed.

On success pass_fds=returned_pair to the trainer. Close the supervisor's copies
only after successful spawn; do NOT use LOCK_UN on shared open file descriptions.
"""

import errno
import fcntl
import math
import os
import re
import select
import signal
import stat
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import NamedTuple

from .linux_pidfd import pidfd_open, pidfd_send_signal


B = Path("/root/autodl-tmp/chess-offline")
J = B / "jobs/bc-2026-10-30m"
RUN = B / "runs/bc-2026-10-30m"
MANUAL = "3f52087bfb43b820937d58a1933a84350b32e8cd"
CONT = "3ad47a1f02edfd8aea7f7b91d3201580331d9a75"
ROOT = J / ("release-" + CONT)
SCRIPT = ROOT / "scripts/stream_bc.py"
LAUNCH = J / "first_start.sh"
LOCK = J / "controller.lock"
SEGMENTS = B / "data/bc-stream-2026-10-30m"
FINAL_DATA = str(B / "data/rated-2026-10-30m-v1")
FINAL_SEG = str(SEGMENTS / "seg-000023")
TARGET = 373626
PY = str(B / ".venv/bin/python")
CTRL = (PY, "-u", str(SCRIPT), "--base", str(B), "--job", str(J),
        "--first", str(SEGMENTS / "seg-000000"), "--run", str(RUN), "--hours", "32")
TRAIN = (PY, "-u", "-m", "offchess.train", "bc", "--resume", "--data")
OPTIONS = ("--out", str(RUN), "--config", str(B / "code/configs/pro6000-100m.json"),
           "--device", "cuda:0", "--amp", "bf16", "--threads", "2", "--batch-size",
           "256", "--lr", ".0001", "--weight-decay", ".01", "--seed", "42",
           "--tensorboard", "--log-every", "25", "--eval-every", "500",
           "--eval-steps", "8", "--save-every", "500", "--steps")
PROC = Path("/proc")
GONE = (FileNotFoundError, ProcessLookupError)


class GateError(RuntimeError):
    pass


def _need(ok, message):
    if not ok:
        raise GateError(message)


def _end(deadline):
    _need(isinstance(deadline, (int, float)) and math.isfinite(deadline),
          "deadline must be a finite Unix timestamp")
    end = time.monotonic() + (deadline - time.time())
    _left(end)
    return end


def _left(end):
    seconds = end - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("extension gate deadline expired")
    return seconds


def _own(stack, fd):
    stack.callback(os.close, fd)
    return fd


def _inode(st):
    return st.st_dev, st.st_ino


def _mark(path):
    st = path.lstat()
    _need(stat.S_ISREG(st.st_mode) and path.resolve(strict=True) == path,
          f"not an exact regular file: {path}")
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _text(path):
    stamp = _mark(path)
    _need(stamp[2] <= 4096, f"oversized marker: {path}")
    with path.open("rb") as stream:
        raw = stream.read(4097)
    _need(len(raw) == stamp[2] and _mark(path) == stamp, f"unstable marker: {path}")
    return raw.decode("ascii").strip()


def _number(path):
    value = _text(path)
    _need(re.fullmatch(r"[1-9][0-9]*", value), f"invalid decimal in {path}")
    return int(value)


def _events(fds, seconds):
    poller = select.poll()
    for fd in fds:
        poller.register(fd, select.POLLIN)
    events = poller.poll(math.ceil(min(seconds, 86400) * 1000))
    _need(not any(mask & (select.POLLNVAL | select.POLLERR) for _, mask in events),
          "invalid or errored pidfd")
    return {fd for fd, _ in events}


def _wait(fd, end, guards=()):
    while True:
        ready = _events((fd, *guards), _left(end))
        _need(not ready.intersection(guards), "a required supervisor exited")
        if fd in ready:
            return


class ProcessInfo(NamedTuple):
    pid: int
    start_ticks: int
    ppid: int
    pgrp: int
    session: int
    tty: int
    argv: tuple
    cwd: str
    cwd_inode: tuple
    exe_inode: tuple


def _stat(pid):
    raw = (PROC / str(pid) / "stat").read_bytes()
    head, sep, tail = raw.rpartition(b") ")
    number, opening, _ = head.partition(b" (")
    fields = tail.split()
    _need(sep and opening and int(number) == pid and len(fields) >= 50,
          f"malformed stat for {pid}")
    key = (pid, int(fields[19]), *(int(value) for value in fields[1:5]))
    return key, fields[0], int(fields[49])


def _bound(fd, pid):
    lines = (PROC / "self/fdinfo" / str(fd)).read_bytes().splitlines()
    values = [line.split()[1] for line in lines if line.startswith(b"Pid:")]
    if values == [b"-1"]:
        raise ProcessLookupError(f"pidfd for {pid} was reaped")
    _need(values == [str(pid).encode()], f"descriptor is not a pidfd for {pid}")


def _snapshot(fd, pid):
    _bound(fd, pid)
    key, state, _ = _stat(pid)
    if state in (b"Z", b"X", b"x"):
        raise ProcessLookupError(f"{pid} is no longer live")
    root = PROC / str(pid)
    raw = (root / "cmdline").read_bytes()
    cwd = os.readlink(root / "cwd")
    cwd_id = _inode((root / "cwd").stat())
    exe_id = _inode((root / "exe").stat())
    status = dict(line.split(b":", 1) for line in (root / "status").read_bytes().splitlines()
                  if b":" in line)
    after, state, _ = _stat(pid)
    _bound(fd, pid)
    if state in (b"Z", b"X", b"x") or _events((fd,), 0):
        raise ProcessLookupError(f"{pid} exited during inspection")
    _need(key == after and raw.endswith(b"\0") and raw != b"\0", f"unstable process {pid}")
    _need(int(status[b"TracerPid"]) == 0 and
          tuple(map(int, status[b"Uid"].split())) == (os.geteuid(),) * 4,
          f"traced process or unexpected credentials: {pid}")
    argv = tuple(map(os.fsdecode, raw[:-1].split(b"\0")))
    return ProcessInfo(*key, argv, cwd, cwd_id, exe_id)


def pin_process(pid):
    """pin_process(pid) -> (owned pidfd, ProcessInfo); caller closes the fd."""
    _need(type(pid) is int and pid > 1, "refusing system PID")
    before = _stat(pid)[0]
    fd = pidfd_open(pid, 0)
    try:
        info = _snapshot(fd, pid)
        _need(info[:6] == before, f"PID changed while opening pidfd: {pid}")
        return fd, info
    except BaseException:
        os.close(fd)
        raise


def _same(fd, info):
    _need(_snapshot(fd, info.pid) == info, f"live identity changed: {info.pid}")


def _tids(pid):
    return {int(name) for name in os.listdir(PROC / str(pid) / "task")}


def _children(pid):
    result = set()
    for tid in _tids(pid):
        try:
            path = PROC / str(pid) / "task" / str(tid) / "children"
            result.update(map(int, path.read_bytes().split()))
        except FileNotFoundError:
            if tid == pid:
                raise
    return result


def _stopped(pid):
    tids = _tids(pid)
    try:
        return (pid in tids and all(_stat(tid)[1] == b"T" for tid in tids)
                and _tids(pid) == tids)
    except GONE:
        return False


def _only_child(parent, child):
    _need(child.ppid == parent.pid and _children(parent.pid) == {child.pid},
          "not the verified sole direct child")


def _drained(pfd, parent, cfd, child):
    _same(pfd, parent)
    _need(_stopped(parent.pid), "coordinator not group-stopped")
    _only_child(parent, child)
    _bound(cfd, child.pid)
    key, state, code = _stat(child.pid)
    _need(key == child[:6] and state == b"Z" and _events((cfd,), 0) == {cfd},
          "missing original unreaped trainer zombie")
    _need(os.WIFEXITED(code) and code == 0, f"trainer wait status was {code}, not 0")
    _bound(cfd, child.pid)
    _need(_stopped(parent.pid), "coordinator left its stop")


def _park(pfd, parent, cfd, child, *, check_live, emit, end, facts, guards=()):
    _need(len({parent.pid, child.pid, os.getpid()}) == 3 and min(parent.pid, child.pid) > 1,
          "invalid process pair")
    check_live()
    _same(pfd, parent)
    _only_child(parent, child)
    _same(cfd, child)
    _need(all(_stat(pid)[1] in (b"R", b"S", b"D", b"I") for pid in (parent.pid, child.pid))
          and not _events((pfd, cfd, *guards), 0), "pair is not live and running")
    _left(end)
    facts.update(parent_pid=parent.pid, parent_start=parent.start_ticks,
                 child_pid=child.pid, child_start=child.start_ticks, stop_requested=True)
    pidfd_send_signal(pfd, signal.SIGSTOP)
    stop_end = min(end, time.monotonic() + 5)
    while not _stopped(parent.pid):
        _need(not _events((pfd, cfd, *guards), min(.02, _left(stop_end))),
              "process exited during stop; refusing the race")
    facts["parked"] = True
    check_live()
    _same(pfd, parent)
    _only_child(parent, child)
    _same(cfd, child)
    _need(_stopped(parent.pid), "stop lost during confirmation")
    emit("DRAINING", **facts)
    _wait(cfd, end, (pfd, *guards))
    _drained(pfd, parent, cfd, child)


@contextmanager
def _report(emit, facts):
    try:
        yield
    except BaseException as error:
        emit("FAILED_CLOSED" if facts.get("stop_requested") else "REFUSED",
             error=f"{type(error).__name__}: {error}", **facts)
        raise


def park_child_drain(parent_fd, parent_info, child_fd, child_info, *, emit, deadline):
    """park_child_drain(parent_fd, parent_info, child_fd, child_info, *, emit, deadline).

    CPU fixture only: launch the disposable parent yourself, pin both processes
    with pin_process(), and supply their borrowed fds/infos. Returns 0 with the
    parent still stopped and the clean child still a zombie. The test owns all
    cleanup. No retirement, release override, or production PID switch.
    """
    facts = {}
    with _report(emit, facts):
        _need(parent_info.ppid == os.getpid(), "fixture parent must be our own direct child")
        _park(parent_fd, parent_info, child_fd, child_info, check_live=lambda: None,
              emit=emit, end=_end(deadline), facts=facts)
        emit("DRAINED", child_wait_status=0, **facts)
        return 0


def _flocked(pid, fd, inode):
    path = PROC / str(pid) / "fdinfo" / str(fd)
    for line in path.read_bytes().splitlines():
        words = line.split()
        if (len(words) == 9 and words[0] == b"lock:" and
                words[2:5] == [b"FLOCK", b"ADVISORY", b"WRITE"] and words[7:] == [b"0", b"EOF"]):
            major, minor, ino = words[6].split(b":")
            if (os.makedev(int(major, 16), int(minor, 16)), int(ino)) == inode:
                return True
    return False


def _holder(pid, inode):
    directory = PROC / str(pid) / "fd"
    for name in os.listdir(directory):
        try:
            if _inode((directory / name).stat()) == inode and _flocked(pid, name, inode):
                return int(name)
        except GONE:
            continue
    raise GateError(f"{pid} has no fd carrying the exclusive flock on {inode}")


def _selector():
    found = [p for p in J.iterdir() if p.name != "continuation.release"
             and (p.name == "release" or p.suffix == ".release")]
    _need(len(found) == 1, "missing or ambiguous original release selector")
    return found[0]


def _python(info):
    env = (PROC / str(info.pid) / "environ").read_bytes().split(b"\0")
    _need(info.exe_inode == _inode(os.stat(PY)) and info.cwd == str(ROOT)
          and info.cwd_inode == _inode(ROOT.stat())
          and [entry for entry in env if entry.startswith(b"PYTHONPATH=")] ==
          [b"PYTHONPATH=" + os.fsencode(ROOT)], f"wrong release/interpreter: {info.pid}")


def _standby(stack, excluded):
    try:
        pid = _number(J / "standby.pid")
    except FileNotFoundError:
        return None, None
    _need(pid > 1 and pid not in excluded, "invalid standby.pid")
    try:
        return pid, _own(stack, pidfd_open(pid, 0))
    except ProcessLookupError:
        return pid, None


class _Legacy:
    def __init__(self, pins, locks):
        for path in (B, J, RUN, SEGMENTS / "seg-000000", J / ("release-" + MANUAL), ROOT):
            _need(path.resolve(strict=True) == path and path.is_dir(), f"incorrect directory: {path}")
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
        self.directory = _own(locks, os.open(J, flags | os.O_DIRECTORY))
        self.lock = _own(locks, os.open(LOCK.name, flags | os.O_NONBLOCK, dir_fd=self.directory))
        self.di, self.li = (_inode(os.fstat(fd)) for fd in (self.directory, self.lock))
        self.paths()

        self.original = _selector()
        continuation = J / "continuation.release"
        self.watched = {p: _mark(p) for p in (self.original, continuation, J / "pid",
                                               J / "started_epoch", LAUNCH, SCRIPT)}
        _need(_text(self.original) == MANUAL and _text(continuation) == CONT and
              _number(J / "started_epoch") == 1795834740, "wrong release selectors or start")
        self.sf, self.shell = pin_process(_number(J / "pid"))
        _own(pins, self.sf)
        shell = self.shell
        _need(shell.ppid == 1 and shell.session == shell.pgrp == shell.pid and shell.tty == 0
              and shell.argv in tuple((bash, str(LAUNCH)) for bash in ("bash", "/bin/bash", "/usr/bin/bash"))
              and shell.exe_inode == _inode(os.stat("/bin/bash")), "wrong original detached bash")
        found = []
        for pid in _children(shell.pid):
            try:
                fd, info = pin_process(pid)
            except GONE:
                continue
            if info.argv == CTRL:
                found.append((_own(pins, fd), info))
            else:
                os.close(fd)
        _need(len(found) == 1, "expected one directly launched stream_bc.py")
        self.pf, self.parent = found[0]
        _need(self.parent.ppid == shell.pid and self.parent.session == shell.session
              and self.parent.tty == 0, "wrong coordinator lineage")
        self.audit()
        self.excluded = {shell.pid, self.parent.pid, os.getpid()}
        self.standby = _standby(pins, self.excluded)
        # If the recorded standby is alive it must be the original inert waiter.
        spid, sfd = self.standby
        if sfd is not None and not _events((sfd,),0):
            sb = _snapshot(sfd,spid)
            source = J/'cloud-handoff-standby-4c8fc4cfbe0e06ba49d64ddb235e5afb811164cf2842c5f3d912996b646084a8.sh'
            import hashlib
            _need(sb.argv in (('/bin/bash',str(source)),('bash',str(source))) and sb.ppid==1
                  and sb.tty==0 and sb.session==sb.pid
                  and hashlib.sha256(source.read_bytes()).hexdigest()==source.name.split('-')[-1][:-3],
                  'unexpected cloud standby')

    def paths(self):
        _need(J.resolve(strict=True) == J and _inode(J.lstat()) == self.di and
              stat.S_ISREG(os.fstat(self.lock).st_mode) and _inode(LOCK.lstat()) == self.li,
              "original directory or lock inode changed")

    def audit(self):
        self.paths()
        _need(_selector() == self.original and all(_mark(p) == mark for p, mark in self.watched.items())
              and _text(J / "status") == "BC_STREAM", "legacy launch evidence changed")
        _same(self.sf, self.shell)
        _same(self.pf, self.parent)
        _need(self.parent.pid in _children(self.shell.pid), "lost direct coordinator")
        _python(self.parent)
        _holder(self.shell.pid, self.li)
        _holder(self.parent.pid, self.di)

    def trainer(self, info):
        _need(info.ppid == self.parent.pid and info.session == self.parent.session and
              info.pgrp == self.parent.pgrp and info.tty == 0, "wrong trainer lineage")
        _python(info)
        _holder(info.pid, self.di)

    def observe(self, stack, end):
        self.audit()
        _need(_stat(self.parent.pid)[1] in (b"R", b"S", b"D", b"I"), "coordinator already stopped")
        children = _children(self.parent.pid)
        if not children:
            return None
        _need(len(children) == 1, "ambiguous coordinator children")
        pid = children.pop()
        try:
            fd, info = pin_process(pid)
            _own(stack, fd)
            if info.argv == CTRL:
                if _events((fd,), min(.1, _left(end))):
                    return None
                info = _snapshot(fd, pid)
                if info.argv == CTRL:  # between bounded Popen fork and exec
                    return None
        except GONE:
            return None
        argv = info.argv
        _need(len(argv) == len(TRAIN) + len(OPTIONS) + 2 and
              argv == TRAIN + (argv[len(TRAIN)],) + OPTIONS + (argv[-1],),
              f"unexpected direct child command: {argv!r}")
        data, steps = argv[len(TRAIN)], argv[-1]
        _need(data != FINAL_DATA, "too late: canonical trainer already dispatched")
        _need(re.fullmatch(r"[1-9][0-9]*", steps), "noncanonical --steps")
        step = int(steps)
        _need(step <= TARGET, f"too late: dispatched --steps {step}")
        segment = re.fullmatch(re.escape(str(SEGMENTS)) + r"/seg-([0-9]{6})", data)
        _need(segment and int(segment[1]) <= 23, f"unexpected prefix dataset: {data}")
        _need(step != TARGET or data == FINAL_SEG, "target on incorrect segment")
        try:
            self.trainer(info)
            _same(fd, info)
        except (GateError, *GONE):
            if not _events((fd,),0): raise
            if step == TARGET:
                raise GateError("observed final trainer but lost the live stop window")
            return None
        return fd, info, step

    def facts(self):
        return dict(boot_id=(PROC / "sys/kernel/random/boot_id").read_text().strip(),
                    launcher=self.shell._asdict(), coordinator=self.parent._asdict(),
                    original_selector=str(self.original), releases=[MANUAL, CONT],
                    lock_inode=self.li, directory_inode=self.di, standby_pid=self.standby[0])


def _take(fd, end):
    while True:
        _left(end)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError as error:
            if error.errno not in (errno.EAGAIN, errno.EWOULDBLOCK):
                raise
        time.sleep(min(.2, _left(end)))


def identify():
    """Return a JSON-serializable arm-time preflight. No signal; no fds escape."""
    end = time.monotonic() + 15
    with ExitStack() as stack:
        old = _Legacy(stack, stack)
        method = "pidfd+parked-child-/proc/stat"
        item = old.observe(stack, end)
        return dict(**old.facts(), exit_observer=method,
                    trainer=None if item is None else item[1]._asdict(),
                    dispatched_steps=None if item is None else item[2])


def wait_and_drain(*, before_retire, emit, deadline) -> tuple[int, int]:
    """Return independent, exclusively flocked (controller.lock fd, J directory fd).

    before_retire() authenticates last.pt at exactly 373626 + EOF, full data
    coverage/receipts and the original chain. The caller still checks for a
    competing GPU user before spawning. There is no retry from a parked state.
    """
    facts = {}
    with _report(emit, facts), ExitStack() as pins, ExitStack() as locks:
        end = _end(deadline)
        old = _Legacy(pins, locks)
        method = "pidfd+parked-child-/proc/stat"
        emit("ARMED", **old.facts(), exit_observer=method, target=TARGET, deadline=deadline)
        while True:
            _left(end)
            with ExitStack() as sample:
                item = old.observe(sample, end)
                if item is not None and item[2] == TARGET:
                    cfd, child, _ = item
                    pins.enter_context(sample.pop_all())
                    break
                if item is not None:
                    # A real predecessor is in flight: block on the kernel exit
                    # notification, rather than polling GPU health or training logs.
                    _wait(item[0],end,(old.pf,old.sf))
                    continue
            _need(not _events((old.sf, old.pf), min(1, _left(end))),
                  "original launcher or coordinator exited before final dispatch")

        def check_live():
            old.audit()
            old.trainer(child)

        def sealed():
            old.audit()
            _drained(old.pf, old.parent, cfd, child)

        facts.update(launcher_pid=old.shell.pid, target=TARGET, data=FINAL_SEG)
        _park(old.pf, old.parent, cfd, child, check_live=check_live, emit=emit,
              end=end, facts=facts, guards=(old.sf,))
        emit("DRAINED", child_wait_status=0, **facts)
        sealed()
        last = RUN / "last.pt"
        completed = _mark(last)
        _left(end)
        proof = before_retire()
        _need(proof is None or proof is True, "before_retire did not authenticate")
        _left(end)
        emit("RETIRING", reason="authenticated final prefix; planned retirement", **facts)
        sealed()
        _need(_mark(last) == completed, "authenticated checkpoint changed")
        _left(end)
        facts['retire_requested'] = True
        pidfd_send_signal(old.pf, signal.SIGKILL)  # verified dispatcher only, after child exit 0
        transfer_end = min(end,time.monotonic()+90)
        _wait(old.pf, transfer_end)
        _wait(old.sf, transfer_end)
        with (J/'train.log').open('rb') as log:
            pos=log.seek(0,os.SEEK_END); log.seek(max(0,pos-4096))
            tail=log.read().splitlines()
        facts.update(legacy_status=_text(J/'status'))
        _need(facts['legacy_status']=='FAILED' and b'exit=137' in tail and
              any(line.endswith(b' FAILED') for line in tail), 'missing original dispatcher exit-trap evidence')
        emit('LEGACY_EXIT',planned=True,launcher_exit_code=137,**facts)
        # The existing standby was queued FIRST and checks the same released file lock.
        # Its pinned bootstrap explicitly exits after observing historical BC_STREAM;
        # wait for the standby to finish BEFORE taking the file lock, to avoid a deadlock.
        standby_pid, standby_fd = old.standby
        if standby_fd is not None:
            _wait(standby_fd,transfer_end)
        old.paths()
        _take(old.lock,transfer_end)
        _take(old.directory,transfer_end)

        def ownership():
            old.paths()
            _need(_flocked(os.getpid(), old.lock, old.li) and
                  _flocked(os.getpid(), old.directory, old.di), "missing exclusive handoff flock")
            _need(_text(J / "status") == "FAILED" and _mark(last) == completed,
                  "legacy history or authenticated checkpoint changed during takeover")
            _left(end)

        ownership()
        emit("LOCKED", lock_inode=old.li, directory_inode=old.di,
             standby_pid=standby_pid, **facts)
        ownership()
        locks.pop_all()
        return old.lock, old.directory

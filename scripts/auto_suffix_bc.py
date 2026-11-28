"""Stage one suffix epoch after the original BC first pass.

Run from /root/autodl-tmp/chess-offline/jobs/bc-auto80-v1/code:
    python3.12 -B -m scripts.auto_suffix_bc qa
    (umask 077; setsid -f python3.12 -B -u -m scripts.auto_suffix_bc arm-run </dev/null >>../agent.log 2>&1)

An arm attempt is single-use. Its journal is never reopened for execution.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from itertools import accumulate
from pathlib import Path
from xml.etree import ElementTree

BASE = Path("/root/autodl-tmp/chess-offline")
JOB = BASE / "jobs/bc-2026-10-30m"
RUN = BASE / "runs/bc-2026-10-30m"
AGENT = BASE / "jobs/bc-auto80-v1"
CODE = AGENT / "code"
LAST = RUN / "last.pt"
SEGMENTS = BASE / "data/bc-stream-2026-10-30m"
CANONICAL = BASE / "data/rated-2026-10-30m-v1/manifest.json"
VIEW = BASE / "data/bc-suffix-2026-10-50m-fixedval-v1/manifest.json"
START = 1795834740
DEADLINE = START + 32 * 3600
BOUNDARY = 373626
OLD_SHARDS = 23398
BACKUP = re.compile(r"before-([0-9]+)-[0-9a-fA-F]{16}\.pt")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def output(*args, env=None):
    return subprocess.check_output(
        args, cwd=CODE, env=env, stdin=subprocess.DEVNULL, text=True, timeout=30
    ).strip()


def owned(path, *, directory=False):
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    require(kind(info.st_mode) and path.resolve(strict=True) == path
            and info.st_uid == os.geteuid() and not (info.st_mode & 0o022)
            and (directory or info.st_nlink == 1), f"unsafe agent path: {path}")
    return info


def revision():
    owned(AGENT, directory=True)
    owned(CODE, directory=True)
    require(Path.cwd() == CODE and Path(__file__).resolve(strict=True)
            == CODE / "scripts/auto_suffix_bc.py", "not executing in the agent checkout")
    selector = AGENT / "revision"
    owned(selector)
    raw = selector.read_bytes()
    require(re.fullmatch(rb"[0-9a-f]{40}\n?", raw), "invalid agent revision")
    expected = raw.decode("ascii").rstrip("\n")
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}

    def git(*args):
        return output("git", "--no-optional-locks", "-c", "core.fsmonitor=false", *args, env=env)

    require(git("rev-parse", "--show-toplevel") == str(CODE)
            and git("rev-parse", "--verify", "HEAD") == expected
            and not git("status", "--porcelain=v1", "--untracked-files=all",
                        "--ignore-submodules=none"), "wrong or dirty agent checkout")
    return expected


def detached():
    pid = os.getpid()
    tty_nr = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[4]
    require(os.getppid() == 1 and os.getsid(0) == os.getpgrp() == pid
            and tty_nr == "0" and not any(os.isatty(fd) for fd in (0, 1, 2)),
            "arm-run requires an orphaned setsid session without a terminal")
    require(os.path.samestat(os.fstat(0), os.stat("/dev/null")), "stdin is not /dev/null")
    log = owned(AGENT / "agent.log")
    for fd in (1, 2):
        require(os.path.samestat(os.fstat(fd), log) and fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_APPEND,
                "stdout and stderr must append to the agent's own agent.log")


def hold(fd, path):
    info = path.lstat()
    kind = stat.S_ISDIR if path == JOB else stat.S_ISREG
    require(path.resolve(strict=True) == path and kind(info.st_mode)
            and os.path.samestat(os.fstat(fd), info), f"wrong lock descriptor for {path}")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    require(os.path.samestat(path.lstat(), info), f"replaced lock: {path}")


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, default=os.fspath) + "\n"


def publish(name, text):
    fd, temporary = tempfile.mkstemp(prefix=f".{name}.", dir=AGENT)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(text.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, AGENT / name)
        directory = os.open(AGENT, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def remaining():
    now = time.time()
    require(op.decimal_file(JOB / "started_epoch") == START and now >= START,
            "original budget evidence mismatch")
    return DEADLINE - now


def manifest(path):
    identity = op.file_id(path)
    raw = path.read_bytes()
    require(op.file_id(path) == identity, f"manifest changed: {path}")
    return json.loads(raw), hashlib.sha256(raw).hexdigest(), identity


def verified_suffix(data):
    expected = op.sha256_string(data.verify())
    doc, digest, identity = manifest(VIEW)
    require(digest == expected, "verified suffix digest does not match manifest bytes")
    validation = [names for key, names in doc["splits"].items()
                  if key in ("val", "valid", "validation")]
    require(len(validation) == 1 and isinstance(validation[0], list)
            and len(validation[0]) == len(set(validation[0])) == 8, "wrong fixed validation split")
    return op.layout(VIEW, digest, doc, origin=BOUNDARY, first_epoch=0), identity


def segment_number(path):
    match = re.fullmatch(r"seg-([0-9]{6})", path.parent.name)
    if match and path.parent.parent == SEGMENTS and path.name == "manifest.json":
        return int(match[1])
    return None


def original_view(state):
    number = segment_number(state.manifest)
    require(number is not None and number < OLD_SHARDS, "checkpoint is not on an original segment")
    doc, digest, _ = manifest(CANONICAL)
    names = doc["splits"]["train"]
    canonical = op.layout(CANONICAL, digest, doc, origin=0, first_epoch=0)
    require(digest == "d335a9df324ad4bb4d3f13c04e641db5b908b6728ae3df48ea9e8003bf1c86f2" and names == [f"train-{index:06d}.npz" for index in range(OLD_SHARDS)]
            and canonical.end == BOUNDARY and sum(canonical.counts) == 95593131,
            "wrong original first-pass coverage")
    prefix = tuple(accumulate(map(op.batches, canonical.counts), initial=0))
    previous = None
    covered = 0
    for index in range(number + 1):
        path = SEGMENTS / f"seg-{index:06d}" / "manifest.json"
        segment, actual, _ = manifest(path)
        lo, hi = map(op.natural, segment["bounds"])
        require(segment["kind"] == "offchess.bc.segment.v1" and covered == lo < hi <= OLD_SHARDS
                and segment["splits"]["train"] == names[lo:hi], f"wrong segment coverage: {path}")
        current = op.layout(path, actual, segment, origin=prefix[lo], first_epoch=0)
        require(current.counts == canonical.counts[lo:hi] and current.end == prefix[hi],
                f"segment disagrees with canonical counts: {path}")
        if index < 2:
            require(actual == (op.FIRST_SHA, op.SECOND_SHA)[index], "wrong original segment pin")
        else:
            op.receipt(LAST, previous, current)
        previous, covered = current, hi
    op.verify_state(state, previous)
    return previous


def checkpoint_digest(path, state):
    require(op.file_id(path) == state.identity, f"replaced checkpoint: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    require(op.file_id(path) == state.identity, f"checkpoint changed during digest: {path}")
    return digest


def backup_proof(path, rev, suffix, state=None):
    match = BACKUP.fullmatch(path.name)
    require(path.parent == RUN and match and 0 < int(match[1]) < BOUNDARY,
            "not an eligible historical backup path")
    if state is None:
        state = op.checkpoint(path)
    old = original_view(state)
    require(state.cursor == op.END_CURSOR and int(match[1]) == state.step == old.end,
            "backup is not at its independently counted original segment end")
    return {"schema": "bc-auto80.qa.v1", "git": rev, "view": str(VIEW),
            "view_sha256": suffix.sha, "suffix_end": suffix.end, "boundary": BOUNDARY,
            "backup": str(path), "backup_sha256": checkpoint_digest(path, state),
            "old_manifest": str(old.manifest), "old_sha256": old.sha, "step": old.end}


def qa(data, rev):
    from offchess.extension_move import preflight

    data.prepare()
    suffix, identity = verified_suffix(data)
    candidates = [(int(match[1]), path) for path in RUN.glob("before-*.pt")
                  if (match := BACKUP.fullmatch(path.name)) and 0 < int(match[1]) < BOUNDARY]
    for _, path in sorted(candidates, reverse=True):
        state = op.checkpoint(path)
        if state.cursor != op.END_CURSOR or segment_number(state.manifest) is None:
            continue
        proof = backup_proof(path, rev, suffix, state)
        require(data.check_qa_chain(segment_number(state.manifest)) == state.manifest,
                'native chain QA disagrees with historical checkpoint')
        with tempfile.TemporaryDirectory(dir=AGENT, prefix=".preflight-") as scratch:
            report = preflight(Path(scratch), path, state.manifest, VIEW, boundary=state.step,
                               old_sha=state.sha, new_sha=suffix.sha)
        require(isinstance(report, dict) and report['step'] == state.step and report['adamw_slots'] > 0
                and report['first_train_rows'] == report['first_val_rows'] == 256
                and all(report[k] is True for k in ('source_unchanged','idempotent','wrong_resume_rejected','wrong_boundary_rejected'))
                and report['receipt']['preserved'] is True, 'preflight failed')
        require(op.file_id(path) == state.identity and op.file_id(VIEW) == identity
                and revision() == rev, "QA inputs changed")
        publish("qa.json", encoded({**proof, "passed": True, "preflight": report}))
        return
    raise RuntimeError("no real prior original segment-end backup available for preflight")


def verify_qa(rev, suffix):
    path = AGENT / "qa.json"
    owned(path)
    identity = op.file_id(path)
    record = json.loads(op.text(path))
    require(record.get("passed") is True and isinstance(record.get("preflight"), dict)
            and record["preflight"].get("ok", True) is True
            and record["git"] == rev and record["view_sha256"] == suffix.sha,
            "missing or stale successful QA proof")
    expected = backup_proof(op.absolute(record["backup"]), rev, suffix)
    require(all(record.get(key) == value for key, value in expected.items())
            and op.file_id(path) == identity, "QA evidence mismatch")
    return identity


def initial_checkpoint():
    for attempt in range(4):
        try:
            before = op.file_id(LAST)
            try:
                state = op.checkpoint(LAST)
            except Exception:
                if op.file_id(LAST) == before:
                    raise
            else:
                if state.identity == before == op.file_id(LAST):
                    return state
        except FileNotFoundError:
            pass
        if attempt < 3:
            time.sleep(0.15)
    raise RuntimeError("could not obtain a stable initial live checkpoint")


def trainer_args(path, target):
    return [
        "-u", "-m", "offchess.train", "bc", "--resume", "--data", str(path.parent),
        "--out", str(RUN), "--config", str(BASE / "code/configs/pro6000-100m.json"),
        "--device", "cuda:0", "--amp", "bf16", "--threads", "2", "--batch-size", "256",
        "--lr", ".0001", "--weight-decay", ".01", "--seed", "42", "--tensorboard",
        "--log-every", "25", "--eval-every", "500", "--eval-steps", "8",
        "--save-every", "500", "--steps", str(target),
    ]


def gpu_clients():
    inventory = ElementTree.fromstring(output("nvidia-smi", "-q", "-x"))
    cards = inventory.findall("gpu")
    require(cards and len(cards) == int(inventory.findtext("attached_gpus", "-1")),
            "no complete NVIDIA GPU inventory")
    clients = set()
    uuids = set()
    for card in cards:
        uuid = card.findtext("uuid", "")
        processes = card.find("processes")
        require(re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", uuid) and processes is not None
                and (processes.text or "").strip() in ("", "None"), "unknown GPU/client state")
        uuids.add(uuid)
        for process in processes:
            pid = process.findtext("pid", "")
            require(process.tag == "process_info" and re.fullmatch(r"[1-9][0-9]*", pid),
                    "unidentified GPU client")
            clients.add(int(pid))
    selected = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    require(selected in uuids or (re.fullmatch(r"[0-9]+", selected) and int(selected) < len(cards)),
            "cuda:0 is not mapped to an inventoried GPU")
    return clients


def legacy_gpu(state, old):
    clients = gpu_clients()
    require(len(clients) == 1, f"expected only the live original trainer on GPU: {clients}")
    pid, = clients
    proc = Path("/proc") / str(pid)
    argv = os.fsdecode((proc / "cmdline").read_bytes()).rstrip("\0").split("\0")
    release = op.text(JOB / "continuation.release")
    require(re.fullmatch(r"[0-9a-f]{40}", release)
            and (proc / "cwd").resolve(strict=True) == JOB / f"release-{release}"
            and re.fullmatch(r"[0-9]+", argv[-1]), "GPU client is not the legacy BC worker")
    target = int(argv[-1])
    require(argv[1:] == trainer_args(state.manifest, target) and state.step <= target <= old.end
            and any(entry.resolve() == JOB for entry in (proc / "fd").iterdir()),
            "GPU client does not match the locked original training invocation")
    return pid


def train_loop(view, saved, locks, guard, mark):
    seconds_per_step = 2.0
    while True:
        guard()
        live = op.checkpoint(LAST)
        op.verify_state(live, view)
        require(live == saved, "checkpoint changed between trainer invocations")
        if live.step == view.end:
            require(live.cursor == op.END_CURSOR, "suffix ended without EOF")
            mark("SUFFIX_COMPLETE", step=live.step)
            return
        if remaining() >= op.MIN_SECONDS:
            require(not gpu_clients(), "GPU occupied before trainer launch")
        seconds = remaining()
        count = min(op.MAX_CHUNK, view.end - live.step,
                    int((seconds - 20) / (1.3 * seconds_per_step)))
        if seconds < op.MIN_SECONDS or count <= 0:
            mark("BUDGET_STOP", step=live.step)
            return
        target = live.step + count
        mark("CHUNK_STARTING", step=live.step, target=target)
        require(op.file_id(LAST) == live.identity, "checkpoint replaced before launch")
        if remaining() < op.MIN_SECONDS:
            mark("BUDGET_STOP", step=live.step)
            return
        started = time.monotonic()
        child = subprocess.Popen([sys.executable, *trainer_args(VIEW, target)],
                                 cwd=CODE, close_fds=True, pass_fds=locks)
        result = child.wait()
        elapsed = time.monotonic() - started
        guard()
        saved = op.checkpoint(LAST)
        op.verify_state(saved, view)
        require(result == 0 and saved.step == target,
                f"trainer exit={result}, saved={saved.step}, target={target}; no retry")
        mark("CHUNK_SAVED", step=saved.step, trainer_pid=child.pid)
        seconds_per_step = max(0.05, elapsed / count, 0.75 * seconds_per_step)


def arm(data, rev, agent_fd, stack, mark):
    import torch
    from offchess import extension_gate as gate
    from offchess.extension_move import migrate

    def time_to_act():
        require(remaining() >= op.MIN_SECONDS, "original training budget is exhausted")

    time_to_act()
    require(torch.version.cuda is not None, "arm interpreter has no CUDA build of torch")
    suffix, view_id = verified_suffix(data)
    qa_id = verify_qa(rev, suffix)

    def guard():
        hold(agent_fd, AGENT / "agent.lock")
        require(revision() == rev and op.file_id(VIEW) == view_id
                and op.file_id(AGENT / "qa.json") == qa_id, "armed evidence changed")

    info = gate.identify()
    require(info, "no positive legacy identification")
    live = initial_checkpoint()
    old = original_view(live)
    require(live.step < BOUNDARY, "too late to arm at the original first-pass end")
    # The old supervisor naturally replaces its child between chunks. Re-sample a
    # bounded number of times rather than arming from mismatched PID/checkpoint generations.
    for attempt in range(12):
        try:
            live = initial_checkpoint(); old = original_view(live)
            trainer_pid = legacy_gpu(live, old); break
        except (RuntimeError, OSError):
            if attempt == 11: raise
            time.sleep(3)
    require(live.step < BOUNDARY, 'prefix boundary already passed')
    guard()
    time_to_act()
    mark("ARMED", step=live.step, old_manifest=str(old.manifest), old_sha256=old.sha,
         git=rev, view_sha256=suffix.sha, suffix_end=suffix.end, deadline=DEADLINE,
         trainer_pid=trainer_pid, identification=info)

    def boundary_snapshot():
        guard()
        tail = op.absolute(data.check_old_chain())
        require(verified_suffix(data) == (suffix, view_id), "suffix changed at boundary")
        state = op.checkpoint(LAST)
        require(state.manifest == tail and state.step == BOUNDARY and state.cursor == op.END_CURSOR
                and original_view(state).end == BOUNDARY, "not the authenticated final original EOF")
        from offchess.bc_prefix_ledger import completed_prefix
        completed_prefix(RUN/'metrics.jsonl', BOUNDARY, 95_593_131)
        digest = checkpoint_digest(LAST, state)
        require(not gpu_clients(), "GPU not drained at boundary")
        time_to_act()
        return state, digest

    authorized = None

    def before_retire(*args, **kwargs):
        nonlocal authorized
        require(authorized is None, "duplicate retirement callback")
        authorized = boundary_snapshot()
        state, digest = authorized
        mark("BOUNDARY_VERIFIED", step=state.step, old_manifest=str(state.manifest),
             old_sha256=state.sha, checkpoint_sha256=digest)
        return True

    def gate_event(*args, **fields):
        phase = args[0] if len(args)==1 and isinstance(args[0],str) else 'EVENT'
        mark('GATE_'+phase, publish_status=phase in ('DRAINING','DRAINED','RETIRING','LOCKED'), details=fields)

    controller, directory = gate.wait_and_drain(before_retire=before_retire, emit=gate_event,
                                                deadline=DEADLINE)
    locks = (agent_fd, controller, directory)
    require(all(type(fd) is int and fd > 2 for fd in locks) and len(set(locks)) == 3,
            "gate returned invalid lock descriptors")
    for fd in (controller, directory):
        stack.callback(os.close, fd)

    def locked_guard():
        hold(controller, JOB / "controller.lock")
        hold(directory, JOB)
        guard()

    locked_guard()
    require(authorized is not None and boundary_snapshot() == authorized,
            "live boundary differs from the one authorized before retirement")
    state, digest = authorized
    mark("MIGRATING", step=state.step, checkpoint_sha256=digest)
    locked_guard()
    require(op.file_id(LAST) == state.identity, "checkpoint changed immediately before migration")
    time_to_act()
    receipt = migrate(LAST, state.manifest, VIEW, boundary=BOUNDARY,
                      old_sha=state.sha, new_sha=suffix.sha)
    require(receipt is not None, "migration returned no durable receipt")
    moved = op.checkpoint(LAST)
    op.verify_state(moved, suffix)
    require(moved.step == BOUNDARY and moved.cursor == (0, 0, 0), "invalid migrated suffix start")
    mark("HANDOFF_COMMITTED", step=moved.step, old_sha256=state.sha,
         view_sha256=suffix.sha, receipt=receipt)
    train_loop(suffix, moved, locks, locked_guard, mark)


def main(argv=None):
    global op

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("qa", "arm-run"))
    mode = parser.parse_args(argv).mode
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if mode == "qa":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        detached()
    rev = revision()
    sys.path.insert(0, str(CODE))
    os.environ["PYTHONPATH"] = str(CODE)
    from scripts import stream_bc as op
    from offchess import extension_data as data

    require(Path(op.__file__).resolve(strict=True) == CODE / "scripts/stream_bc.py",
            "wrong stream_bc helper")
    with ExitStack() as stack:
        lock = AGENT / "agent.lock"
        agent_fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        stack.callback(os.close, agent_fd)
        owned(lock)
        hold(agent_fd, lock)
        require(not any(os.path.lexists(AGENT / name) for name in ("pid", "status", "events.jsonl")),
                "an arm attempt already exists; refusing to overwrite or resume it")
        if mode == "qa":
            qa(data, rev)
            return

        fd = os.open(AGENT / "events.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_EXCL,
                     0o600)
        events = stack.enter_context(os.fdopen(fd, "wb"))
        publish("pid", f"{os.getpid()}\n")

        def mark(phase, *, publish_status=True, **fields):
            events.write(encoded({"time": time.time(), "phase": phase, **fields}).encode("utf-8"))
            events.flush()
            os.fsync(events.fileno())
            if publish_status:
                publish("status", phase + "\n")

        try:
            mark("CHECKING", git=rev)
            arm(data, rev, agent_fd, stack, mark)
        except BaseException as error:
            mark("FAILED", error=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    main()

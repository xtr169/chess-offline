"""Continue the production BC run from its live checkpoint, never from its audit pin."""

import argparse
import errno
import fcntl
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


BASE = Path("/root/autodl-tmp/chess-offline")
JOB = BASE / "jobs/bc-2026-10-30m"
RUN = BASE / "runs/bc-2026-10-30m"
MANUAL = "3f52087bfb43b820937d58a1933a84350b32e8cd"
FIRST_SHA = "e399e5d816e568a15401cbc081f7b9de7532708193c9a0561cca108f7db487b6"
SECOND_SHA = "1ec4cb17d5f9356eef9655a5223ba8ce5bcd97da86130eb8ad3146985e5e208b"
PIN_SHA = "d9f98aeffb8065d7e8f49eb646c6758caaab5e29d935fd9e21bcc26321c286dc"
BATCH = 256
SEED = 42
END_CURSOR = (1, 0, 0)
MIN_SECONDS = 30
MAX_CHUNK = 4096


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def absolute(value):
    raw = os.fspath(value)
    path = Path(raw)
    require(path.anchor == "/" and str(path) == raw and ".." not in path.parts,
            f"not an exact absolute path: {raw!r}")
    return path


def file_id(path):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and path.resolve(strict=True) == path,
            f"not an exact regular file: {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def text(path):
    before = file_id(path)
    value = path.read_text(encoding="utf-8").strip()
    require(file_id(path) == before, f"changed while reading: {path}")
    return value


def decimal_file(path):
    value = text(path)
    require(re.fullmatch(r"[0-9]+", value), f"invalid integer in {path}")
    return int(value)


def natural(value):
    require(type(value) is int and value >= 0, f"invalid nonnegative integer: {value!r}")
    return value


def sha256_string(value):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value),
            "invalid SHA-256")
    return value


def cursor(value):
    require(isinstance(value, dict) and set(value) == {"epoch", "shard", "offset"},
            "invalid cursor fields")
    return tuple(natural(value[key]) for key in ("epoch", "shard", "offset"))


def supervisor(parent):
    require(parent > 1 and os.getppid() == parent, "lost launching supervisor")
    require(text(JOB / "status") == "BC_STREAM", "not in BC_STREAM")
    pids = [decimal_file(path) for path in (JOB / "pid", JOB / "standby.pid")
            if os.path.lexists(path)]
    require(parent in pids, "parent is not a recorded launcher")
    lock = JOB / "controller.lock"
    identity = file_id(lock)
    with lock.open("rb") as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno not in (errno.EAGAIN, errno.EWOULDBLOCK):
                raise
            held = os.fstat(probe.fileno())
            require((held.st_dev, held.st_ino) == identity[:2] == file_id(lock)[:2],
                    "controller lock file changed")
        else:
            fcntl.flock(probe, fcntl.LOCK_UN)
            raise RuntimeError("controller.lock was free; refusing standalone operation")


def release_evidence():
    continuation = JOB / "continuation.release"
    originals = [path for path in JOB.iterdir() if path != continuation
                 and (path.name == "release" or path.suffix == ".release")]
    require(len(originals) == 1, "missing or ambiguous original release selector")
    require(text(originals[0]) == MANUAL, "original release is not the manual BC release")
    revision = text(continuation)
    require(re.fullmatch(r"[0-9a-f]{40}", revision) and revision != MANUAL,
            "invalid continuation release")
    manual_root = JOB / ("release-" + MANUAL)
    root = JOB / ("release-" + revision)
    require(manual_root.is_dir() and manual_root.resolve(strict=True) == manual_root,
            "missing original manual checkout")
    require(Path.cwd() == root and Path(__file__).resolve(strict=True) == root / "scripts/stream_bc.py"
            and os.environ.get("PYTHONPATH") == str(root),
            "not executing in the continuation checkout verified by the manual launcher")
    return originals[0], continuation


def producer(final=None):
    # The live producer publishes this file atomically in its OWN job, not the BC job.
    state = (BASE / 'jobs/prepare-2026-10-30m/status').read_text().strip()
    require(state in ('RUNNING', 'DONE'), f'producer is not ready: {state!r}')
    if state == 'DONE':
        canonical = BASE / 'data/rated-2026-10-30m-v1/manifest.json'
        require((final is None or canonical == final) and canonical.is_file(),
                'producer reported DONE without the canonical manifest')


@dataclass(frozen=True)
class State:
    manifest: Path
    sha: str
    step: int
    cursor: tuple
    identity: tuple


def checkpoint(path):
    import torch

    before = file_id(path)
    data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    require(data["format"] == "offchess.training.v1" and data["stage"] == "bc",
            f"not a BC training checkpoint: {path}")
    settings = data["settings"]
    require(natural(settings["batch_size"]) == BATCH and natural(settings["seed"]) == SEED
            and settings["lr"] == .0001 and settings["weight_decay"] == .01,
            "unexpected training settings")
    require(data["optimizer"]["state"] and data["rng"], "incomplete optimizer or RNG state")
    dataset = data["dataset"]
    require(set(dataset) == {"manifest", "sha256"} and isinstance(dataset["manifest"], str),
            "invalid checkpoint dataset identity")
    state = State(absolute(dataset["manifest"]), sha256_string(dataset["sha256"]),
                  natural(data["step"]), cursor(data["cursor"]), before)
    require(file_id(path) == before, f"checkpoint changed while loading: {path}")
    return state


def segment_file(first, number):
    directory = first if number == 0 else first.parent / f"seg-{number:06d}"
    return directory / "manifest.json"


def manual_evidence(first, pin, started, deadline):
    second = segment_file(first, 1)
    note = json.loads(text(JOB / "manual-1.start.json"))
    require(set(note) == {"from_step", "target_step", "range", "manifest", "rollback", "started_at"},
            "unexpected manual start fields")
    require(natural(note["from_step"]) == 8175 and natural(note["target_step"]) == 24529
            and [natural(bound) for bound in note["range"]] == [512, 1536]
            and note["manifest"] == str(second) and note["rollback"] == str(pin),
            "wrong manual handoff")
    when = note["started_at"]
    require(type(when) in (float, int) and started <= when <= min(deadline, time.time()),
            "invalid manual start time")
    require(text(JOB / "manual-1.done") == "24529", "manual segment did not finish")
    before = file_id(pin)
    digest = hashlib.sha256()
    with pin.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    require(digest.hexdigest() == PIN_SHA and file_id(pin) == before, "invalid manual audit pin")
    pinned = checkpoint(pin)
    require(pinned.identity == before and pinned.manifest == segment_file(first, 0)
            and pinned.sha == FIRST_SHA and pinned.step == 8175 and pinned.cursor == END_CURSOR,
            "first path or checkpoint does not match the authenticated manual pin")


def batches(count):
    return (count + BATCH - 1) // BATCH


@dataclass(frozen=True)
class View:
    manifest: Path
    sha: str
    origin: int
    first_epoch: int
    counts: tuple
    span: int

    @property
    def end(self):
        return self.origin + self.span


def layout(path, sha, doc, origin, first_epoch):
    names = doc["splits"]["train"]
    require(isinstance(names, list) and names and len(set(names)) == len(names),
            "empty or duplicate training shards")
    counts = tuple(natural(doc["shard_counts"][name]) for name in names)
    require(min(counts) > 0, "empty training shard")
    return View(path, sha256_string(sha), origin, first_epoch, counts, sum(map(batches, counts)))


def cursor_step(view, position):
    import numpy as np

    epoch, shard, offset = position
    if view.first_epoch == 0 and epoch == 1:
        require(position == END_CURSOR, "segment continued past its single epoch")
        return view.end
    require(epoch >= 1 if view.first_epoch else epoch == 0, "invalid training epoch")
    require(0 <= shard < len(view.counts) and offset >= 0 and offset % BATCH == 0,
            "invalid shard position or batch alignment")
    step = view.origin + (epoch - view.first_epoch) * view.span
    if shard == 0 and offset == 0:
        return step
    order = np.random.default_rng([SEED, epoch, 0]).permutation(len(view.counts))
    require(offset < view.counts[int(order[shard])], "offset outside the shuffled shard")
    return step + sum(batches(view.counts[int(index)]) for index in order[:shard]) + offset // BATCH


def verify_state(state, view):
    require((state.manifest, state.sha) == (view.manifest, view.sha), "live dataset mismatch")
    require(state.step == cursor_step(view, state.cursor), "live step does not match verified cursor")


def receipt(last, old, new, *, optional=False):
    path = last.with_name(f"{last.name}.to-{new.sha}.json")
    if optional and not os.path.lexists(path):
        return
    record = json.loads(text(path))
    require(old.sha != new.sha and record["old_sha256"] == old.sha and record["new_sha256"] == new.sha
            and cursor(record["old_cursor"]) == END_CURSOR
            and cursor(record["new_cursor"]) == (new.first_epoch, 0, 0)
            and natural(record["step"]) == old.end == new.origin,
            f"invalid handoff receipt: {path}")


class Chain:
    def __init__(self, views, first):
        self.views = views
        self.first = first
        self.final = absolute(views.final)
        require(self.final.name == "manifest.json", "canonical manifest must be a file path")
        self.number = -1
        self.tail = None
        self.source = None
        self.counts = {}

    def segment(self):
        number = self.number + 1
        path = segment_file(self.first, number)
        before = file_id(path)
        lo = len(self.counts)
        doc, sha = self.views.check(path, lo)
        require(file_id(path) == before, "segment manifest changed during verification")
        origin = self.tail.end if self.tail is not None else 0
        view = layout(path, sha, doc, origin, 0)
        hi = lo + len(view.counts)
        require(doc["kind"] == "offchess.bc.segment.v1" and doc["bounds"] == [lo, hi]
                and doc["splits"]["train"] == [f"train-{index:06d}.npz" for index in range(lo, hi)],
                f"noncontiguous segment: {path}")
        if number == 0:
            self.source = doc["source"]
            require((sha, lo, hi, origin, view.end) == (FIRST_SHA, 0, 512, 0, 8175),
                    "wrong first segment")
        if number == 1:
            require((sha, lo, hi, origin, view.end) == (SECOND_SHA, 512, 1536, 8175, 24529),
                    "wrong manual second segment")
        require(doc["source"] == self.source, "segment source changed")
        return view

    def accept(self, view):
        for index, count in enumerate(view.counts, len(self.counts)):
            self.counts[f"train-{index:06d}.npz"] = count
        self.number += 1
        self.tail = view

    def disk_tail(self):
        names = sorted(path.name for path in self.first.parent.iterdir()
                       if path != self.first and re.fullmatch(r"seg-[0-9]+", path.name))
        require(names and names == [f"seg-{number:06d}" for number in range(1, len(names) + 1)],
                "missing or ambiguous segment in canonical lineage")
        return len(names)

    def canonical(self):
        require(self.disk_tail() == self.number, "canonical lineage omits published segments")
        before = file_id(self.final)
        raw = self.final.read_bytes()
        require(file_id(self.final) == before, "canonical manifest changed")
        doc = json.loads(raw)
        view = layout(self.final, hashlib.sha256(raw).hexdigest(), doc, self.tail.end, 1)
        require(dict(zip(doc["splits"]["train"], view.counts)) == self.counts
                and view.span == self.tail.end, "canonical epoch differs from verified first pass")
        return view

    def offer(self):
        result = self.views.next_after(self.tail.manifest)
        if result is None:
            return None
        require(isinstance(result, tuple) and len(result) == 2 and type(result[1]) is bool,
                "invalid snapshot offer")
        path, final = result
        expected = self.final if final else segment_file(self.first, self.number + 1)
        require(absolute(path) == expected, "unexpected successor manifest")
        return expected, final


def recover(chain, last, state):
    require(state.step >= 24529, "live checkpoint predates manual completion")
    canonical = state.manifest == chain.final
    if canonical:
        require(state.cursor[0] >= 1, "canonical checkpoint would replay the first pass")
        number = chain.disk_tail()
    else:
        match = re.fullmatch(r"seg-([0-9]{6})", state.manifest.parent.name)
        require(match is not None, "unrecognized live segment")
        number = int(match.group(1))
        require(number >= 1 and state.manifest == segment_file(chain.first, number),
                "unexpected live segment path")
    for index in range(number + 1):
        view = chain.segment()
        if index >= 2:
            receipt(last, chain.tail, view)
        chain.accept(view)
    view = chain.tail
    if canonical:
        view = chain.canonical()
        receipt(last, chain.tail, view)
    elif number == 1:
        require(state.step == 24529 and state.cursor == END_CURSOR, "incomplete manual segment")
    verify_state(state, view)
    return view


def train(view, target, deadline, lock_fd, guard):
    command = [
        sys.executable, "-u", "-m", "offchess.train", "bc", "--resume",
        "--data", str(view.manifest.parent), "--out", str(RUN),
        "--config", str(BASE / "code/configs/pro6000-100m.json"), "--device", "cuda:0",
        "--amp", "bf16", "--threads", "2", "--batch-size", "256", "--lr", ".0001",
        "--weight-decay", ".01", "--seed", "42", "--tensorboard", "--log-every", "25",
        "--eval-every", "500", "--eval-steps", "8", "--save-every", "500", "--steps", str(target),
    ]
    if deadline - time.time() < MIN_SECONDS:
        return False
    print(f"BC train manifest={view.manifest} target={target}", flush=True)
    child = subprocess.Popen(command, pass_fds=(lock_fd,))
    try:
        while True:
            # The budget is soft. Finish the already-sized chunk at a clean checkpoint;
            # an expiring wall clock is not grounds for throwing away recent updates.
            try:
                result = child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                guard()
                continue
            require(result == 0, f"BC trainer exited with status {result}")
            return True
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()  # only on integrity failure/exception, never just for reaching the time budget


def control(first, deadline, parent, lock_fd, evidence):
    from offchess.stream_move import move_checkpoint
    from offchess.stream_views import Views

    chain = Chain(Views(BASE, first), first)
    last = RUN / "last.pt"

    def guard():
        supervisor(parent)
        producer(chain.final)
        require(all(file_id(path) == identity for path, identity in evidence.items()),
                "production launch or manual audit evidence changed")

    guard()
    live = checkpoint(last)
    view = recover(chain, last, live)

    def unchanged():
        guard()
        require(file_id(last) == live.identity, "live checkpoint changed outside the controller")

    unchanged()
    if deadline - time.time() < MIN_SECONDS:
        return
    if view.first_epoch:
        require(chain.offer() == (chain.final, True), "canonical tail is not reconciled")
    print(f"BC verified step={live.step} manifest={view.manifest}", flush=True)
    seconds_per_step = 2.0
    waiting = False
    while True:
        unchanged()
        remaining = deadline - time.time()
        if remaining < MIN_SECONDS:
            return
        if not view.first_epoch and live.cursor == END_CURSOR:
            offered = chain.offer()
            if offered is None:
                guard()
                if not waiting:
                    print(f"BC waiting after step={live.step}", flush=True)
                waiting = True
                time.sleep(max(0, min(5, deadline - time.time() - MIN_SECONDS)))
                continue
            waiting = False
            _, final = offered
            new = chain.canonical() if final else chain.segment()
            require(live.step == view.end == new.origin, "inconsistent migration boundary")
            receipt(last, view, new, optional=True)
            unchanged()
            if deadline - time.time() < MIN_SECONDS:
                return
            move_checkpoint(last, view.manifest, new.manifest, final=final,
                            expected_start_step=view.origin)
            receipt(last, view, new)
            moved = checkpoint(last)
            verify_state(moved, new)
            require(moved.step == live.step and moved.cursor == (new.first_epoch, 0, 0),
                    "adapter did not preserve the boundary")
            if not final:
                chain.accept(new)
            live, view = moved, new
            print(f"BC handoff step={live.step} manifest={view.manifest}", flush=True)
            continue

        count = min(MAX_CHUNK, int((remaining - 20) / (1.3 * seconds_per_step)))
        if not view.first_epoch:
            count = min(count, view.end - live.step)
        if count <= 0:
            return
        target = live.step + count
        started = time.monotonic()
        if not train(view, target, deadline, lock_fd, guard):
            guard()
            return
        elapsed = time.monotonic() - started
        guard()
        saved = checkpoint(last)
        verify_state(saved, view)
        require(saved.step == target, "trainer did not save its exact absolute target")
        live = saved
        seconds_per_step = max(.05, elapsed / count, .75 * seconds_per_step)


def main(argv=None):
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("base", "job", "first", "run"):
        parser.add_argument("--" + name, required=True, type=absolute)
    parser.add_argument("--hours", required=True, type=int)
    args = parser.parse_args(argv)
    require((args.base, args.job, args.run, args.hours) == (BASE, JOB, RUN, 32)
            and args.first == BASE / "data/bc-stream-2026-10-30m/seg-000000", "wrong production arguments")
    for path in (BASE, JOB, RUN, args.first):
        require(path.is_dir() and path.resolve(strict=True) == path, f"incorrect directory: {path}")

    parent = os.getppid()
    supervisor(parent)
    lock_fd = os.open(JOB, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        selectors = release_evidence()
        pin = JOB / "handoff-audit/initial-bc-8175.pt"
        watched = (*selectors, JOB / "started_epoch", JOB / "manual-1.start.json",
                   JOB / "manual-1.done", pin)
        evidence = {path: file_id(path) for path in watched}
        started = decimal_file(JOB / "started_epoch")
        require(0 < started <= time.time(), "invalid job start time")
        deadline = started + args.hours * 3600
        manual_evidence(args.first, pin, started, deadline)
        supervisor(parent)
        producer()
        require(all(file_id(path) == identity for path, identity in evidence.items()),
                "audit evidence changed during entry checks")
        if deadline - time.time() >= MIN_SECONDS:
            control(args.first, deadline, parent, lock_fd, evidence)
        print("BC stopped at budget", flush=True)
    finally:
        os.close(lock_fd)


if __name__ == "__main__":
    main()

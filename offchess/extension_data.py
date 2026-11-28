"""Physical data attestations for the October 2026 BC cutover. Linux, Python 3.12."""

import ctypes
import hashlib
import json
import os
import re
import stat
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import batched, chain
from math import prod
from pathlib import Path

import numpy as np


BASE = Path("/root/autodl-tmp/chess-offline")
DATA = BASE / "data"
OLD = DATA / "rated-2026-10-30m-v1/manifest.json"
SUFFIX = DATA / "extensions/2026-10-games-30000001-80000000-v1/manifest.json"
FIRST = DATA / "bc-stream-2026-10-30m/seg-000000/manifest.json"
VIEW = DATA / "bc-suffix-2026-10-50m-fixedval-v1/manifest.json"
PREP = BASE / "jobs/prepare-2026-10-30m-to-80m"
JOB = BASE / "jobs/bc-auto80-v1"
SEAL = JOB / "view-seal.json"

_OLD_PREP = BASE / "jobs/prepare-2026-10-30m"
_OLD_JOB = BASE / "jobs/bc-2026-10-30m"
_RANGE = PREP / "range/range-boundary.json"
_SOURCE_CHECK = PREP / "source-check.json"

_OLD_SHA = "d335a9df324ad4bb4d3f13c04e641db5b908b6728ae3df48ea9e8003bf1c86f2"
_SUFFIX_SHA = "e85488054b21626afee312970b8ffe9be8e391c7fc63b8eddedb079e3b39baf2"
_FIRST_SHA = "e399e5d816e568a15401cbc081f7b9de7532708193c9a0561cca108f7db487b6"
_ARCHIVE_SHA = "043906ebfade1bfeb7c00087590fac505370936c028525e4722e2dbd4986ae86"
_ARCHIVE_SIZE = 30_982_323_881
_SECOND_SHA = "1ec4cb17d5f9356eef9655a5223ba8ce5bcd97da86130eb8ad3146985e5e208b"

_OLD_GAMES, _ADD_GAMES, _END_GAMES = 30_000_000, 50_000_000, 80_000_000
_OLD_SHARDS, _OLD_ROWS = 23_398, 95_593_131
_ADD_SHARDS, _ADD_ROWS = 38_995, 159_263_331
_BATCH, _END_STEP = 256, 373_626
_SPLITS = ("train", "val", "test")
_VAL = [f"val-{index:06d}.npz" for index in range(8)]
_SAMPLER = dict(per_game=4, seed=42, shard_size=4096, assume_rated=True)
_MEMBERS = {field + ".npy" for field in
            "s sn m mn a legal z end remaining reply material root prefix game_hash".split()}
_HEX = re.compile(r"[0-9a-f]{64}")


def _invalid(where):
    raise ValueError(f"BC cutover attestation failed: {where}")


def _need(condition, where):
    if not condition:
        _invalid(where)


def _hex(value):
    return isinstance(value, str) and _HEX.fullmatch(value) is not None


def _object(pairs):
    result = {}
    for key, value in pairs:
        _need(key not in result, f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _equal(left, right):
    return _encode(left) == _encode(right)


def _directory(path):
    _need(path == path.resolve(strict=True), path)
    info = path.lstat()
    _need(stat.S_ISDIR(info.st_mode), path)
    return info.st_dev, info.st_ino, info.st_mtime_ns


def _regular(info, path):
    _need(stat.S_ISREG(info.st_mode), path)
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _stamp(path):
    return _regular(path.lstat(), path)


@contextmanager
def _opened(path, expected=None):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags), "rb") as stream:
        token = _regular(os.fstat(stream.fileno()), path)
        _need(expected is None or token == expected, path)
        yield stream, token
        _need(token == _regular(os.fstat(stream.fileno()), path) == _stamp(path), path)


class _Watch:
    """Check pathname identity across an operation, not just across individual reads."""

    def __init__(self):
        self.files = {}
        self.directories = {}
        self.inventories = {}

    def directory(self, path, inventory=False):
        token = _directory(path)
        _need(self.directories.setdefault(path, token[:2]) == token[:2], path)
        if inventory:
            _need(self.inventories.setdefault(path, token) == token, path)

    def read(self, path):
        self.directory(path.parent)
        with _opened(path, self.files.get(path)) as (stream, token):
            data = stream.read()
        self.files[path] = token
        return data

    def document(self, path, pin=None):
        data = self.read(path)
        digest = hashlib.sha256(data).hexdigest()
        _need(pin is None or digest == pin, f"{path}: SHA-256")
        doc = json.loads(data, object_pairs_hook=_object, parse_constant=_invalid)
        _need(type(doc) is dict, path)
        return doc, digest

    def inventory(self, directory, names, *, release=False):
        self.directory(directory, inventory=True)
        expected = set(names)
        found = {}
        manifest_seen = False
        with os.scandir(directory) as entries:
            for entry in entries:
                name = entry.name
                if name == "manifest.json":
                    _regular(entry.stat(follow_symlinks=False), entry.path)
                    manifest_seen = True
                elif name in expected:
                    token = _regular(entry.stat(follow_symlinks=False), entry.path)
                    _need(token[2] > 0, entry.path)
                    found[name] = token
                else:
                    _need(release and not entry.is_symlink() and not name.endswith(".npz")
                          and not name.startswith(("train-", "val-", "test-")), entry.path)
        _need(manifest_seen and found.keys() == expected, f"{directory}: inventory")
        _need(len({token[:2] for token in found.values()}) == len(found),
              f"{directory}: aliased shards")
        return found

    def finish(self):
        for path, identity in self.directories.items():
            token = _directory(path)
            _need(token[:2] == identity and self.inventories.get(path, token) == token, path)
        for path, token in self.files.items():
            _need(_stamp(path) == token, path)


def _parallel(function, items):
    with ThreadPoolExecutor(max_workers=4) as pool:
        for group in batched(items, 32):
            yield from pool.map(function, group)


def _inspect(path, token, rows, *, full):
    """Hash precisely the opened inode; never materialize position arrays."""
    with _opened(path, token) as (stream, _):
        with zipfile.ZipFile(stream) as archive:
            members = archive.namelist()
            _need(len(members) == len(_MEMBERS) and set(members) == _MEMBERS, path)
            for member in members if full else ("a.npy",):
                with archive.open(member) as array:
                    fmt = np.lib.format
                    version = fmt.read_magic(array)
                    readers = {(1, 0): fmt.read_array_header_1_0, (2, 0): fmt.read_array_header_2_0}
                    _need(version in readers, f"{path}:{member}")
                    shape, _, dtype = readers[version](array)
                    _need(shape and shape[0] == rows and all(dim >= 0 for dim in shape)
                          and not dtype.hasobject and archive.getinfo(member).file_size
                          == array.tell() + prod(shape) * dtype.itemsize, f"{path}:{member}")
                    if member == "a.npy":
                        _need(shape == (rows,) and dtype.kind in "iu", f"{path}:{member}")
            if full:
                bad = archive.testzip()
                _need(bad is None, f"{path}: CRC {bad}")
        stream.seek(0)
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _counts(splits, rows):
    return {split: sum(rows[name] for name in names) for split, names in splits.items()}


def _release(watch, path, pin, games, train_shards, train_rows):
    doc, _ = watch.document(path, pin)
    _need(_equal(doc["games_seen"], games) and
          _equal({key: doc[key] for key in _SAMPLER}, _SAMPLER) and
          _equal(doc.get("split_seed", doc["seed"]), 42), path)
    splits, rows = doc["splits"], doc["shard_counts"]
    _need(type(splits) is dict and set(splits) == set(_SPLITS) and type(rows) is dict, path)
    for split, names in splits.items():
        _need(type(names) is list and names and
              all(name == f"{split}-{index:06d}.npz" for index, name in enumerate(names)), path)
    _need(rows.keys() == set(chain.from_iterable(splits.values())) and
          all(type(count) is int and 0 < count <= _SAMPLER["shard_size"] for count in rows.values()),
          f"{path}: shard_counts")
    counts = _counts(splits, rows)
    _need(len(splits["train"]) == train_shards and counts["train"] == train_rows and
          _equal(counts, doc["counts"]) and _equal(sum(counts.values()), doc["positions"]) and
          doc["positions"] <= games * doc["per_game"], f"{path}: totals")
    g = doc["games_per_split"]
    _need(set(g) == set(_SPLITS) and sum(g.values()) == doc["games_kept"] and
          doc["games_kept"] + doc["games_skipped"] == games and
          all(type(g[k]) is int and 0 < counts[k] <= g[k]*doc["per_game"] for k in g),
          f"{path}: split game totals")
    if "shard_sha256" in doc:
        hashes = doc["shard_sha256"]
        _need(hashes.keys() == rows.keys() and all(map(_hex, hashes.values())), path)
    return doc, watch.inventory(path.parent, rows, release=True)


class _Run(_Watch):
    def __init__(self):
        super().__init__()
        _need(self.read(_OLD_PREP / "status").strip() == b"DONE", _OLD_PREP)
        self.old, self.old_files = _release(self, OLD, _OLD_SHA, _OLD_GAMES, _OLD_SHARDS, _OLD_ROWS)
        self.first, _ = self.document(FIRST, _FIRST_SHA)
        source = self.first["source"]
        _need(_equal(self.old["max_games"], _OLD_GAMES) and self.old["splits"]["val"][:8] == _VAL
              and source["archive_sha256"] == _ARCHIVE_SHA and source["final"] == str(OLD.parent)
              and _equal([source["max_games"], source["per_game"], source["split_seed"]],
                         [_OLD_GAMES, 4, 42]), FIRST)
        self.first_files = self.segment(FIRST, self.first, 0, 512)

    def segment(self, path, doc, lo, hi):
        splits = dict(train=self.old["splits"]["train"][lo:hi], val=_VAL, test=[])
        rows = {name: self.old["shard_counts"][name] for name in chain(splits["train"], _VAL)}
        hashes = doc["shard_sha256"]
        _need(doc["kind"] == "offchess.bc.segment.v1" and _equal(doc["version"], 1)
              and _equal(doc["bounds"], [lo, hi]) and _equal(doc["source"], self.first["source"])
              and doc["splits"] == splits and _equal(doc["shard_counts"], rows)
              and _equal(doc["counts"], _counts(splits, rows)) and hashes.keys() == rows.keys()
              and all(map(_hex, hashes.values())), path)
        _need(all(hashes[name] == self.first["shard_sha256"][name] for name in _VAL), path)
        files = self.inventory(path.parent, rows)
        canonical_hashes = self.old.get("shard_sha256")
        for name, token in files.items():
            _need(token == self.old_files[name] and
                  (canonical_hashes is None or hashes[name] == canonical_hashes[name]), path.parent / name)
        return files

    def extension(self):
        _need(self.read(PREP / "status").strip() == b"DONE", PREP)
        self.suffix, self.suffix_files = _release(
            self, SUFFIX, _SUFFIX_SHA, _ADD_GAMES, _ADD_SHARDS, _ADD_ROWS)
        old_ids = {token[:2] for token in self.old_files.values()}
        _need(not any(token[:2] in old_ids for token in self.suffix_files.values()),
              "suffix aliases the original release")
        for key in ("sampling", "sampling_config", "split_config", "split_method", "split_policy"):
            if key in self.old or key in self.suffix:
                _need(_equal(self.old[key], self.suffix[key]), key)

        check, check_sha = self.document(_SOURCE_CHECK)
        boundary, range_sha = self.document(_RANGE)
        original = self.old["sources"][0]
        _need(check["sha256"] == _ARCHIVE_SHA and
              _equal(check["size_bytes"], _ARCHIVE_SIZE) and
              _equal(original["size_bytes"], _ARCHIVE_SIZE) and
              _equal(original["games_seen"], _OLD_GAMES), _SOURCE_CHECK)
        extent = self.suffix["input_range"]
        _need(all(k in extent and _equal(v, extent[k]) for k, v in boundary.items())
              and boundary["previous_manifest_sha256"] == _OLD_SHA
              and extent["prefix_skipped"] == boundary["start"] == _OLD_GAMES
              and boundary["end_exclusive"] == _END_GAMES and boundary["count"] == _ADD_GAMES
              and boundary["last_skipped"]["record_number"] == _OLD_GAMES
              and boundary["first_new"]["record_number"] == _OLD_GAMES + 1
              and extent["last_new"]["record_number"] == _END_GAMES
              and extent["suffix_decoded"] == _ADD_GAMES and extent["positions"] == self.suffix["positions"], _RANGE)
        prefix = boundary["verified_prefix"]
        used = original["bytes_read"]
        _need(type(used) is int and 0 < used <= _ARCHIVE_SIZE and _hex(original["prefix_sha256"]),
              f"{OLD}: compressed prefix")
        lengths = [prefix[key] for key in ("bytes_read", "prefix_bytes", "bytes", "compressed_bytes")
                   if key in prefix]
        if not lengths:
            lengths = [prefix["size_bytes"]]
        _need(all(_equal(length, used) for length in lengths) and
              prefix.get("prefix_sha256", prefix.get("sha256")) == original["prefix_sha256"],
              f"{_RANGE}: verified_prefix")
        _need(self.old["games_seen"] + self.suffix["games_seen"] == _END_GAMES, _RANGE)
        splits = dict(train=self.suffix["splits"]["train"], val=_VAL, test=[])
        rows = {name: self.suffix["shard_counts"][name] for name in splits["train"]}
        rows.update({name: self.first["shard_counts"][name] for name in _VAL})
        provenance = dict(old_manifest=str(OLD), old_sha256=_OLD_SHA,
                          suffix_manifest=str(SUFFIX), suffix_sha256=_SUFFIX_SHA,
                          fixed_val_manifest=str(FIRST), fixed_val_sha256=_FIRST_SHA,
                          range_file=str(_RANGE), range_sha256=range_sha, input_range=extent,
                          source_check=str(_SOURCE_CHECK), source_check_sha256=check_sha,
                          archive_sha256=_ARCHIVE_SHA, archive_size_bytes=_ARCHIVE_SIZE,
                          games_before=_OLD_GAMES, games_added=_ADD_GAMES, games_after=_END_GAMES,
                          sampler=_SAMPLER, split_seed=42)
        self.header = dict(version=1, kind="offchess.bc.suffix-fixedval.v1", source=provenance,
                           splits=splits, shard_counts=rows, counts=_counts(splits, rows),
                           positions=sum(rows.values()))

    def origin(self, name):
        if name.startswith("train-"):
            hashes = self.suffix.get("shard_sha256")
            return SUFFIX.parent / name, self.suffix_files[name], hashes and hashes[name]
        _need(name in _VAL, name)
        return FIRST.parent / name, self.first_files[name], self.first["shard_sha256"][name]

    def check_view(self, digest):
        doc, _ = self.document(VIEW, digest)
        _need(doc.keys() == self.header.keys() | {"shard_sha256", "shard_stamps"} and
              all(_equal(doc[key], value) for key, value in self.header.items()), VIEW)
        rows, hashes, stamps = doc["shard_counts"], doc["shard_sha256"], doc["shard_stamps"]
        _need(rows.keys() == hashes.keys() == stamps.keys(), VIEW)
        files = self.inventory(VIEW.parent, rows)
        for name, token in files.items():
            source, initial, pin = self.origin(name)
            saved = stamps[name]
            target = VIEW.parent / name
            _need(type(saved) is list and len(saved) == 4 and all(type(part) is int for part in saved)
                  and tuple(saved) == token == initial == _stamp(source) and _hex(hashes[name])
                  and (pin is None or hashes[name] == pin), target)
            if name in _VAL:
                _need(_stamp(OLD.parent / name) == token, source)
                with _opened(target, token) as (stream, _):
                    _need(hashlib.file_digest(stream, "sha256").hexdigest() == pin, target)
        self.finish()


def _syncdir(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_private(path, doc):
    data = _encode(doc)
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fchmod(stream.fileno(), 0o444)
        os.fsync(stream.fileno())
    return hashlib.sha256(data).hexdigest()


def _publish(source, target):
    """Linux RENAME_NOREPLACE; never fall back to a check followed by rename."""
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(target), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(target))
    _syncdir(target.parent)
    _syncdir(source.parent)


def _seal(digest):
    return dict(kind="offchess.bc.auto80.view-seal.v1", manifest=str(VIEW), view_sha256=digest,
                old_sha256=_OLD_SHA, suffix_sha256=_SUFFIX_SHA, first_sha256=_FIRST_SHA)


def prepare() -> str:
    """Publish once. A crash between publication and sealing leaves an unusable view."""
    run = _Run()
    run.extension()
    _directory(DATA)
    _directory(JOB.parent)
    JOB.mkdir(mode=0o700, exist_ok=True)
    _syncdir(JOB.parent)
    run.directory(JOB)
    _need(not JOB.samefile(PREP) and not JOB.samefile(_OLD_JOB) if _OLD_JOB.exists()
          else not JOB.samefile(PREP), JOB)
    if os.path.lexists(VIEW.parent) or os.path.lexists(SEAL):
        raise FileExistsError("refusing to replace an existing BC view or seal")

    with (tempfile.TemporaryDirectory(dir=DATA, prefix=".auto80-view-") as stage_temp,
          tempfile.TemporaryDirectory(dir=JOB, prefix=".auto80-seal-") as seal_temp):
        stage = Path(stage_temp) / "view"
        stage.mkdir(mode=0o700)
        rows = run.header["shard_counts"]

        def attest(name):
            source, token, pin = run.origin(name)
            target = stage / name
            _need(_stamp(source) == token, source)
            os.link(source, target, follow_symlinks=False)
            _need(_stamp(target) == token, target)
            digest = _inspect(target, token, rows[name], full=True)
            _need(_stamp(source) == token and (pin is None or digest == pin), source)
            return name, digest, token

        hashes, stamps = {}, {}
        for name, digest, token in _parallel(attest, rows):
            hashes[name], stamps[name] = digest, token
        digest = _write_private(stage / "manifest.json",
                                dict(run.header, shard_sha256=hashes, shard_stamps=stamps))
        pending = Path(seal_temp) / SEAL.name
        _write_private(pending, _seal(digest))
        run.finish()
        os.chmod(stage, 0o555)
        try:
            _syncdir(stage)
            _publish(stage, VIEW.parent)
        finally:
            if stage.exists():
                os.chmod(stage, 0o700)
        run.check_view(digest)
        _publish(pending, SEAL)
    return digest


def verify() -> str:
    """Read-only boundary check. Only the eight validation payloads are rehashed."""
    run = _Run()
    seal, _ = run.document(SEAL)
    digest = seal["view_sha256"]
    _need(_hex(digest) and _equal(seal, _seal(digest)), SEAL)
    run.extension()
    run.check_view(digest)
    return digest


def _old_chain(*, partial_last=None) -> Path:
    """Attest the completed old segment chain without opening a live checkpoint."""
    run = _Run()
    root = FIRST.parent.parent
    run.directory(root, inventory=partial_last is None)
    bounds = [(0, 512)] + [(lo, min(lo + 1024, _OLD_SHARDS)) for lo in range(512, _OLD_SHARDS, 1024)]
    directories = [root / f"seg-{index:06d}" for index in range(len(bounds))]
    seen = {entry.name for entry in root.iterdir() if entry.name.startswith("seg-")}
    if partial_last is None:
        _need(seen == {p.name for p in directories}, root)
    else:
        _need(type(partial_last) is int and 2 <= partial_last < len(directories), "invalid QA slice")
        directories, bounds = directories[:partial_last+1], bounds[:partial_last+1]
        _need({p.name for p in directories}.issubset(seen), root)

    segments = []
    total_rows = step = 0
    for directory, (lo, hi) in zip(directories, bounds, strict=True):
        path = directory / "manifest.json"
        if lo == 0:
            doc, digest, files = run.first, _FIRST_SHA, run.first_files
        else:
            doc, digest = run.document(path)
            files = run.segment(path, doc, lo, hi)
        segments.append((path, digest, step))
        train = doc["splits"]["train"]
        counts = doc["shard_counts"]

        def audit(name):
            target = directory / name
            actual = _inspect(target, files[name], counts[name], full=False)
            _need(actual == doc["shard_sha256"][name], target)

        for _ in _parallel(audit, chain(train, _VAL if lo == 0 else ())):
            pass
        total_rows += sum(counts[name] for name in train)
        step += sum((counts[name] + _BATCH - 1) // _BATCH for name in train)
    if partial_last is None:
        _need(total_rows == _OLD_ROWS and step == _END_STEP, "old terminal row/step totals")
    start = _OLD_JOB / "manual-1.start.json"
    manual, _ = run.document(start)
    pin = _OLD_JOB / "handoff-audit/initial-bc-8175.pt"
    first_receipt, _ = run.document(pin.parent / 'receipt.json')
    _need(manual['from_step'] == segments[1][2] == 8175 and manual['target_step'] == segments[2][2] == 24529
          and manual['range'] == [512,1536] and manual['manifest'] == str(segments[1][0])
          and segments[1][1] == _SECOND_SHA and manual['rollback'] == str(pin)
          and first_receipt['manifest_sha256'] == _FIRST_SHA and first_receipt['step'] == 8175
          and first_receipt['cursor'] == dict(epoch=1,shard=0,offset=0)
          and run.read(_OLD_JOB / 'manual-1.done').strip() == b'24529', start)
    receipts = BASE / 'runs' / _OLD_JOB.name
    previous = _SECOND_SHA
    for _, digest, start_step in segments[2:]:
        receipt = receipts / f'last.pt.to-{digest}.json'
        record, _ = run.document(receipt)
        expected = dict(old_sha256=previous, new_sha256=digest, step=start_step,
                        old_cursor=dict(epoch=1,shard=0,offset=0), new_cursor=dict(epoch=0,shard=0,offset=0))
        _need(_equal(record,expected),receipt)
        previous = digest
    if partial_last is None:
        _need(not os.path.lexists(receipts / f'last.pt.to-{_OLD_SHA}.json'), 'already migrated to prefix epoch 2')
    for name in chain(run.old['splits']['train'][:bounds[-1][1]], _VAL):
        _need(_stamp(OLD.parent / name) == run.old_files[name], OLD.parent / name)
    run.finish()
    return segments[-1][0]


def check_old_chain() -> Path:
    return _old_chain()  # no partial coverage permitted in the live handoff


def check_qa_chain(last_segment: int) -> Path:
    return _old_chain(partial_last=last_segment)  # read-only before the actual boundary

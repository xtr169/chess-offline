"""Verified, immutable views of the October 2026 preparation run."""

import errno
import hashlib
import json
import os
import re
import stat
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from math import prod
from pathlib import Path

import numpy as np

from offchess.stream_move import _manifest, _segment


_ARCHIVE = "043906ebfade1bfeb7c00087590fac505370936c028525e4722e2dbd4986ae86"
_REVISION = "6bb1fb0dbd99fde7e836434f115e5ad864779247"
_GAMES, _SIZE = 30_000_000, 30_982_323_881
_PARAMS = dict(version=1, games_seen=_GAMES, max_games=_GAMES, per_game=4,
               seed=42, shard_size=4096, assume_rated=True)
_RAW = dict(name="lichess_db_standard_rated_2026-10.pgn.zst", size_bytes=_SIZE, games_seen=_GAMES)
_MEMBERS = {name + ".npy" for name in
            "s sn m mn a z end remaining reply material root prefix game_hash legal".split()}


class _NotReady(BlockingIOError):
    pass


def _require(condition, where):
    if not condition:
        raise ValueError(f"invalid streaming dataset: {where}")


def _stamp(path):
    info = path.lstat()
    _require(stat.S_ISREG(info.st_mode), path)
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _read(path, reader=Path.read_text):
    _require(path.resolve() == path, path)
    before = _stamp(path)
    result = reader(path)
    _require(_stamp(path) == before, path)
    return result


def _exact(left, right):
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _validation(doc):
    return _segment(doc)


def _names(split, lo, hi):
    return [f"{split}-{index:06d}.npz" for index in range(lo, hi)]


_VAL = _names("val", 0, 8)


def _inventory(directory, splits):
    _require({entry.name for entry in directory.iterdir()} ==
             {"manifest.json"}.union(*splits.values()), directory)


def _parallel(function, names):
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(function, names))


class Views:
    def __init__(self, base: Path, first: Path):
        base, first = Path(base).resolve(strict=True), Path(first).absolute()
        data, self._root = base / "data", first.parent
        self.final = data / "rated-2026-10-30m-v1" / "manifest.json"
        self._raw = data / "raw" / ".fetch-2026-10"
        self._status = base / "jobs" / "prepare-2026-10-30m" / "status"
        _require(first == self._path(0).parent, first)
        _, doc, self._first_sha = _read(self._path(0), _manifest)
        self._stage = stage = Path(doc["source"]["stage"])
        _require(stage == stage.resolve() and stage.name == "dataset" and stage.parent.parent == data
                 and re.fullmatch(r"\.offchess-prepare-.+", stage.parent.name), stage)
        _require(not any(self._root.is_relative_to(directory) for directory in
                         (stage.parent, self.final.parent, self._raw, self._status.parent)), first)
        self._source = dict(stage=str(stage), final=str(self.final.parent), archive_sha256=_ARCHIVE,
                            prepare_git=_REVISION, max_games=_GAMES, per_game=4, split_seed=42)
        _require(_exact(doc["source"], self._source) and _exact(doc["bounds"], [0, 512])
                 and doc["splits"]["val"] == _VAL and doc["splits"]["test"] == [], first)
        self._fixed, self._cache = _validation(doc), {}
        self._active()

    def _path(self, index):
        return self._root / f"seg-{index:06d}" / "manifest.json"

    def _paths(self):
        found = {entry.name for entry in self._root.iterdir() if entry.name.startswith("seg-")}
        paths = [self._path(index) for index in range(len(found))]
        _require(paths and found == {path.parent.name for path in paths}, self._root)
        return paths

    def _active(self):
        _require(_read(self._raw / "status").strip() == "VERIFIED" and
                 _read(self._raw / "verified.sha256").split()[:1] == [_ARCHIVE], self._raw)
        status = self._status.read_text().strip()  # producer publishes a fresh file by rename
        if status == "FAILED":
            raise RuntimeError("dataset producer FAILED")
        _require(status in ("RUNNING", "DONE"), self._status)
        directory = self._stage if status == "RUNNING" else self.final.parent
        _require(directory.resolve() == directory, directory)
        if not directory.exists():
            return None
        _require(directory.is_dir(), directory)
        return directory

    def _run(self, operation):
        source = self._active()
        for _ in range(2):
            if source is None:
                raise _NotReady("producer publication in transition")
            try:
                token = _stamp(self.final) if source == self.final.parent else None
                result = operation(source, self._canonical() if token is not None else None)
                latest = self._active()
                if latest == source:
                    _require(token is None or token == _stamp(self.final), self.final)
                    return result
            except (FileNotFoundError, _NotReady):
                latest = self._active()
                if latest == source:
                    raise
            source = latest
        raise _NotReady("producer publication changed")

    def _probe(self, path, full):
        before = _stamp(path)
        cached = self._cache.get(before)
        if cached is not None and (not full or cached[1] is not None):
            return cached
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            _require(names.count("a.npy") == 1, path)
            if full:
                _require(len(names) == len(_MEMBERS) and set(names) == _MEMBERS
                         and archive.testzip() is None, path)
            with archive.open("a.npy") as header:
                fmt = np.lib.format
                reader = {(1, 0): fmt.read_array_header_1_0, (2, 0): fmt.read_array_header_2_0}
                shape, _, dtype = reader[fmt.read_magic(header)](header)
                _require(len(shape) == 1 and 0 < shape[0] <= 4096
                         and not dtype.hasobject and archive.getinfo("a.npy").file_size ==
                         header.tell() + prod(shape) * dtype.itemsize, path)
        digest = None
        if full:
            with np.load(path, allow_pickle=False) as arrays:
                _require(len(arrays["a"]) == shape[0], path)
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        _require(_stamp(path) == before, path)
        self._cache[before] = shape[0], digest
        return self._cache[before]

    def _canonical(self):
        _, doc, _ = _read(self.final, _manifest)
        source, = doc["sources"]
        for record, expected in ((doc, _PARAMS), (source, _RAW)):
            _require(_exact({key: record[key] for key in expected}, expected), self.final)
        used, prefix = source["bytes_read"], source["prefix_sha256"]
        _require(type(used) is int and 0 < used <= _SIZE and re.fullmatch("[0-9a-fA-F]{64}", prefix)
                 and source["sha256"] == (_ARCHIVE if used == _SIZE else None)
                 and (used < _SIZE or prefix.lower() == _ARCHIVE), self.final)
        splits = doc["splits"]
        _require(set(splits) == {"train", "val", "test"} and splits["val"][:8] == _VAL
                 and len(splits["train"]) >= 512, self.final)
        for split, names in splits.items():
            _require(names == _names(split, 0, len(names)), self.final)
        _inventory(self.final.parent, splits)
        names = [n for group in splits.values() for n in group]
        actual = dict(zip(names, _parallel(lambda n: self._probe(self.final.parent / n, False)[0], names)))
        counts = {split: sum(actual[n] for n in group) for split, group in splits.items()}
        _require(_exact(doc["shard_counts"], actual) and _exact(doc["counts"], counts)
                 and _exact(doc["positions"], sum(counts.values())), self.final)
        return len(splits["train"])

    def _view(self, directory, source, lo, hi, link=False):
        splits = dict(train=_names("train", lo, hi), val=_VAL, test=[])
        if not link:
            _inventory(directory, splits)

        def verify(name):
            original, target = source / name, directory / name
            before = _stamp(original)
            if link:
                os.link(original, target, follow_symlinks=False)
            _require(_stamp(target) == before and target.samefile(original), target)
            result = self._probe(target, True)
            _require(_stamp(original) == before == _stamp(target), target)
            return result

        names = splits["train"] + _VAL
        records = dict(zip(names, _parallel(verify, names)))
        rows = {name: record[0] for name, record in records.items()}
        return dict(version=1, kind="offchess.bc.segment.v1", source=self._source, bounds=[lo, hi],
                    splits=splits, shard_counts=rows, shard_sha256={name: rec[1] for name, rec in records.items()},
                    counts={split: sum(rows[name] for name in group) for split, group in splits.items()})

    def _one(self, index, lo, source, limit, create=False):
        path, hi = self._path(index), 512 + 1024 * index
        if limit is not None:
            hi = min(hi, limit)
        _require(type(lo) is int and lo == (0 if index == 0 else 512 + 1024 * (index - 1)) and lo < hi, path)
        if source == self._stage:
            try:
                _stamp(source / f"train-{hi:06d}.npz")
                _stamp(source / "val-000008.npz")
            except FileNotFoundError as exc:
                raise _NotReady("waiting for same-split successor") from exc
        if create and not os.path.lexists(path.parent):
            with tempfile.TemporaryDirectory(dir=self._root, prefix=".snapshot-") as temp:
                directory = Path(temp) / "verified"
                directory.mkdir()
                doc = self._view(directory, source, lo, hi, link=True)
                _require(_validation(doc) == self._fixed, directory)
                with (directory / "manifest.json").open("xb") as stream:
                    stream.write((json.dumps(doc, sort_keys=True, indent=2) + "\n").encode())
                    stream.flush()
                    os.fsync(stream.fileno())
                if self._active() != source:
                    raise _NotReady("producer changed during snapshot")
                try:
                    directory.rename(path.parent)
                except OSError as exc:
                    if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                        raise
        before = _stamp(path)
        _, doc, digest = _read(path, _manifest)
        _require(doc["bounds"] == [lo, hi] and _validation(doc) == self._fixed
                 and (index != 0 or digest == self._first_sha), path)
        _require(_exact(doc, self._view(path.parent, source, lo, hi)) and _stamp(path) == before, path)
        return doc, digest

    def check(self, manifest_path: Path, expected_lo: int) -> tuple[dict, str]:
        index = self._paths().index(Path(manifest_path).absolute())
        for attempt in range(20):
            try:
                return self._run(lambda source, limit: self._one(index, expected_lo, source, limit))
            except _NotReady:
                if attempt == 19:
                    raise
                time.sleep(.25)  # allow the producer to mark DONE just after its directory rename

    def next_after(self, current_manifest_path: Path) -> tuple[Path, bool] | None:
        current = Path(current_manifest_path).absolute()

        def advance(source, limit):
            paths = self._paths()
            consumed = len(paths) if current == self.final else paths.index(current) + 1
            lo = 0
            for index in range(consumed):
                doc, _ = self._one(index, lo, source, limit)
                lo = doc["bounds"][1]
            if lo == limit:
                _require(len(self._paths()) == consumed, current)
                return None if current == self.final else (self.final, True)
            _require(current != self.final, current)
            self._one(consumed, lo, source, limit, create=True)
            return self._path(consumed), False

        try:
            return self._run(advance)
        except _NotReady:
            return None

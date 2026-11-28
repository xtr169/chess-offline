"""Prepare an exact suffix following a verified initial PGN prefix."""

import argparse
import hashlib
import json
import os
import re
import shutil
import time
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path


def _stamp(path):
    stat = path.stat()
    return dict(path=str(path.absolute()), size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                ctime_ns=stat.st_ctime_ns, dev=stat.st_dev, ino=stat.st_ino)


def _record(index, raw):
    return dict(index=index, record_number=index + 1, sha256=hashlib.sha256(raw).hexdigest())


class RangeReader:
    """Single-use hook. Indices are zero-based; absolute record numbers are one-based."""

    def __init__(self, input_path, previous, count, job_dir, out_parent, min_free_gib=28):
        if type(count) is not int or count < 1 or type(min_free_gib) is not int or min_free_gib < 0:
            raise ValueError('expected positive count and nonnegative integer min_free_gib')
        self.source, self.previous = Path(input_path), Path(previous)
        source_stamp, previous_stamp = _stamp(self.source), _stamp(self.previous)
        payload = self.previous.read_bytes()
        old = json.loads(payload)
        sources = old['sources']
        if 'input_range' in old or not isinstance(sources, list) or len(sources) != 1:
            raise ValueError('previous manifest must describe an initial single-source prefix')
        source = sources[0]
        limits = (old['max_games'], old['games_seen'], source['games_seen'])
        if any(type(value) is not int or value < 1 for value in limits) or len(set(limits)) != 1:
            raise ValueError('previous prefix counts disagree or are not positive integers')
        if (source['name'] != self.source.name or type(source['size_bytes']) is not int
                or source['size_bytes'] != source_stamp['size_bytes']):
            raise ValueError('source name or size differs from previous manifest')
        self.expected = {key: source[key] for key in ('games_seen', 'bytes_read', 'prefix_sha256')}
        if type(source['bytes_read']) is not int or not 0 < source['bytes_read'] <= source['size_bytes']:
            raise ValueError('invalid previous byte count')
        digest = source['prefix_sha256']
        if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
            raise ValueError('invalid previous prefix_sha256')
        keys = ('seed', 'per_game', 'shard_size', 'val_fraction', 'test_fraction', 'assume_rated')
        self.settings = {key: old[key] for key in keys}
        if type(self.settings['assume_rated']) is not bool:
            raise ValueError('assume_rated must be a manifest boolean')
        self.start, self.count = old['games_seen'], count
        self.boundary = dict(start=self.start, count=count, end_exclusive=self.start + count, index_base=0,
                             source_file=source_stamp, previous_manifest_file=previous_stamp,
                             previous_manifest_sha256=hashlib.sha256(payload).hexdigest(), min_free_gib=min_free_gib)
        self.job, self.root, self.reserve = Path(job_dir), Path(out_parent), min_free_gib << 30
        self.started, self.phase = False, 'SKIP_PREFIX'
        self.phase_started = time.monotonic()
        self.skipped = self.taken = self.decoded = self.kept = self.positions = 0
        self.job.mkdir(parents=True, exist_ok=True)
        self._unchanged()
        self._space()
        if any(os.path.lexists(self.job / name) for name in ('progress.json', 'range-boundary.json')):
            raise FileExistsError(f'job already contains range evidence: {self.job}')
        self.token = self.job / '.offchess-range'
        self.token.mkdir(mode=0o700, exist_ok=False)
        self.progress()

    def _unchanged(self):
        if (_stamp(self.source) != self.boundary['source_file']
                or _stamp(self.previous) != self.boundary['previous_manifest_file']):
            raise ValueError('source or previous manifest changed')

    def _space(self):
        for path in (self.root, self.job):
            if self.reserve and shutil.disk_usage(path).free < self.reserve:
                raise OSError(f'free space below {self.reserve >> 30} GiB on {path}')

    def _write(self, name, data):
        staged = self.token / name
        staged.write_text(json.dumps(data, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
        staged.replace(self.job / name)
        self._space()

    def _counts(self):
        return dict(prefix_skipped=self.skipped, suffix_decoded=self.decoded, games_kept=self.kept,
                    games_skipped=self.decoded - self.kept, positions=self.positions)

    def progress(self, **extra):
        last = self.skipped + self.taken or None
        elapsed = time.monotonic() - self.phase_started
        phase_count = self.skipped if self.phase == 'SKIP_PREFIX' else self.decoded
        self._write('progress.json', dict(phase=self.phase, start=self.start, target=self.count,
                                         target_last_record=self.start + self.count, last_framed_record=last,
                                         absolute_last_record=last if self.taken == self.decoded else None,
                                         last_suffix_record_decoded=(self.start + self.decoded if self.decoded else None),
                                         phase_elapsed_s=round(elapsed, 2), phase_mean_gps=round(phase_count / max(elapsed, 1e-6), 1),
                                         updated_utc=datetime.now(timezone.utc).isoformat(), **self._counts(), **extra))

    def records(self, records, meter):
        if self.started:
            raise RuntimeError('range reader is single-use')
        self.started = True
        records = iter(records)
        while self.skipped < self.start:
            raw = next(records, None)
            if raw is None:
                self.progress()
                raise ValueError(f'EOF after {self.skipped} of {self.start} prefix records')
            self.skipped += 1
            if self.skipped in (1, 1_000) or self.skipped % 50_000 == 0:
                self.progress()
        actual = dict(games_seen=self.skipped, bytes_read=meter.count, prefix_sha256=meter.digest.hexdigest())
        if actual != self.expected:
            self.progress()
            raise ValueError('prefix byte count or digest differs at the logical record boundary')
        self.boundary.update(verified_prefix=actual, last_skipped=_record(self.start - 1, raw))
        self.phase = 'DECODE_SUFFIX'
        self.phase_started = time.monotonic()
        self.progress()
        for offset in range(self.count):
            raw = next(records, None)
            if raw is None:
                self.progress()
                raise ValueError(f'EOF after {self.taken} of {self.count} suffix records')
            self.taken += 1
            if offset == 0:
                self._unchanged()
                self.boundary['first_new'] = _record(self.start, raw)
                self._write('range-boundary.json', self.boundary)
            if offset + 1 == self.count:
                self.last_new = _record(self.start + offset, raw)
            yield raw

    def on_decoded(self, kept: bool, rows: int):
        if self.decoded >= self.taken:
            raise RuntimeError('decoder callback without a corresponding suffix record')
        self.decoded += 1
        self.kept += int(kept)
        self.positions += rows
        if self.decoded in (1, 1_000) or self.decoded % 50_000 == 0 or self.decoded == self.count:
            self.progress()
        elif self.decoded % 4096 == 0:
            self._space()  # small guard interval, not two statvfs syscalls for every game

    def manifest(self):
        if not (self.skipped == self.start and self.decoded == self.taken == self.count):
            raise ValueError('refusing to publish an incomplete range')
        self._unchanged()
        self.progress()
        return dict(**self.boundary, last_new=self.last_new, **self._counts())


def prepare_range(input_path, out, *, previous, count, job_dir, workers=1, min_free_gib=28):
    from .prepare import prepare

    out, job = Path(out), Path(job_dir)
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be a positive integer')
    if job.resolve().is_relative_to(out.resolve()):
        raise ValueError('job directory may not be inside the dataset output')
    out.mkdir(parents=True, exist_ok=False)
    reservation = out.lstat()
    reader = None
    try:
        reader = RangeReader(input_path, previous, count, job, out.parent, min_free_gib)
        return prepare(reader.source, out, workers=workers, max_games=count, _range=reader, **reader.settings)
    except BaseException as error:
        if reader is not None:
            with suppress(OSError):
                reader.progress(error=type(error).__name__)
        with suppress(OSError):
            if os.path.samestat(reservation, out.lstat()):
                out.rmdir()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', dest='input_path', type=Path, required=True)
    for name in ('out', 'previous', 'job-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--min-free-gib', type=int, default=28)
    return prepare_range(**vars(parser.parse_args(argv)))


if __name__ == '__main__':
    main()

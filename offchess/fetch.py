'''Fetch a bounded prefix of an official monthly archive, not the entire download.

An output ending in .zst is recompressed; other outputs are plain UTF-8 PGN.
The sidecar is <out>.provenance.json. Neither file is overwritten. The sample
is published last, so a visible sample already has its provenance.
'''

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
from http.client import HTTPException
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
from urllib.request import HTTPRedirectHandler, Request, build_opener

import chess.pgn
import zstandard as zstd


_STANDARD = 'https://database.lichess.org/standard/'
LIST_URL = _STANDARD + 'list.txt'
_MONTH = r'[1-9][0-9]{3}-(?:0[1-9]|1[0-2])'
_ARCHIVE = re.compile(re.escape(_STANDARD + 'lichess_db_standard_rated_') + '(' + _MONTH + r')\.pgn\.zst')
_LIST_LIMIT = 1 << 20
_BUFFER = 32 << 10
DEFAULT_MAX_BYTES = 256 << 20
MAX_RECORD_BYTES = 8 << 20
MAX_PLIES = 2048


def archive_url(month):
    if not isinstance(month, str) or re.fullmatch(_MONTH, month) is None:
        raise ValueError('month must be YYYY-MM with a valid month number')
    return f'{_STANDARD}lichess_db_standard_rated_{month}.pgn.zst'


def latest_month(listing):
    '''Select by month, not by listing order. Never use listing text as a request URL.'''
    months = (match.group(1) for line in listing.splitlines()
              if (match := _ARCHIVE.fullmatch(line.strip())) is not None)
    month = max(months, default=None)
    if month is None:
        raise ValueError('standard/list.txt contains no official monthly rated standard PGN URL')
    return month


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open_url(url, timeout):
    if url != LIST_URL and _ARCHIVE.fullmatch(url) is None:
        raise ValueError('not an official HTTPS standard archive URL')
    request = Request(url, headers={'User-Agent': 'offchess-fetch/1', 'Accept-Encoding': 'identity'})
    response = build_opener(_NoRedirect()).open(request, timeout=timeout)
    if response.geturl() != url or response.status != 200:
        response.close()
        raise ValueError('unexpected HTTP response to archive request')
    return response


class DigestReader(io.RawIOBase):
    '''Meter exactly the source bytes read, including any bounded lookahead.'''

    def __init__(self, source, limit=None):
        super().__init__()
        self.source = source
        self.limit = limit
        self.count = 0
        self.digest = hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, buffer):
        wanted = min(len(buffer), _BUFFER)
        if not wanted:
            return 0
        if self.limit is not None:
            wanted = min(wanted, self.limit - self.count)
            if wanted <= 0:
                raise ValueError('archive byte limit reached before obtaining the requested sample')
        chunk = self.source.read(wanted)
        if len(chunk) > wanted:
            raise OSError('source exceeded requested read size')
        buffer[:len(chunk)] = chunk
        self.count += len(chunk)
        self.digest.update(chunk)
        return len(chunk)


class _FrameReader(io.RawIOBase):
    '''Incremental concatenated-frame reader. Natural EOF must be a frame boundary.

    Small compressed steps bound decompressor output even for runs of RLE blocks;
    the underlying compressed stream is buffered independently of the step size.
    Closing early for a sample does not require reading the rest of its frame.
    '''

    def __init__(self, source):
        super().__init__()
        self.source = source
        self.context = zstd.ZstdDecompressor()
        self.frame = None
        self.compressed = b''
        self.ready = memoryview(b'')

    def readable(self):
        return True

    def readinto(self, buffer):
        if not len(buffer):
            return 0
        while not self.ready:
            if not self.compressed:
                self.compressed = self.source.read(512)
                if not self.compressed:
                    if self.frame is not None:
                        raise ValueError('truncated zstd frame')
                    return 0
            if self.frame is None:
                self.frame = self.context.decompressobj()
            self.ready = memoryview(self.frame.decompress(self.compressed))
            if self.frame.eof:
                self.compressed = self.frame.unused_data
                self.frame = None
            else:
                self.compressed = b''
        count = min(len(buffer), len(self.ready))
        buffer[:count] = self.ready[:count]
        self.ready = self.ready[count:]
        return count


@contextmanager
def pgn_stream(meter, compressed):
    with io.BufferedReader(meter, buffer_size=_BUFFER) as raw:
        if compressed:
            with io.BufferedReader(_FrameReader(raw), buffer_size=_BUFFER) as decoded:
                yield decoded
        else:
            yield raw


class RecordReader:
    '''Text readline interface for python-chess, retaining just the current raw PGN.'''

    def __init__(self, stream):
        self.stream = stream
        self.data = bytearray()

    def readline(self):
        left = MAX_RECORD_BYTES - len(self.data)
        line = self.stream.readline(left + 1)
        if len(line) > left:
            raise ValueError(f'PGN record exceeds {MAX_RECORD_BYTES} bytes')
        self.data.extend(line)
        return line.decode('utf-8')


def raw_games(stream):
    '''Frame records with python-chess, including multiline brace comments.'''
    reader = RecordReader(stream)
    while True:
        reader.data.clear()
        if not chess.pgn.skip_game(reader):
            return
        yield bytes(reader.data)


class GameTooLong(ValueError):
    pass


class MainlineVisitor(chess.pgn.BaseVisitor):
    '''Validate mainline SAN and require an actual movetext terminator, not just a header.'''

    def __init__(self):
        self.headers = {}
        self.marker = None
        self.issue = None
        self.plies = 0

    def visit_header(self, tagname, tagvalue):
        self.headers[tagname] = tagvalue

    def begin_variation(self):
        return chess.pgn.SKIP

    def visit_move(self, board, move):
        self.plies += 1
        if self.plies > MAX_PLIES:
            raise GameTooLong(f'game exceeds {MAX_PLIES} plies')
        if not move or self.marker is not None:
            self.issue = 'pgn_error'

    def visit_result(self, result):
        if self.marker is not None:
            self.issue = 'pgn_error'
        self.marker = result

    def handle_error(self, error):
        self.issue = 'pgn_error'

    def result(self):
        if not self.issue and (self.marker is None or self.headers.get('Result', self.marker) != self.marker):
            self.issue = 'missing_or_conflicting_result'
        return self


def provenance_path(path):
    path = Path(path)
    return path.with_name(path.name + '.provenance.json')


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(month, games, out, *, max_bytes=DEFAULT_MAX_BYTES, timeout=30.0):
    '''Write exactly the first games records or raise without publishing a partial sample.'''
    if games < 1 or max_bytes < 1 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('games, max_bytes and timeout must be positive')
    out = Path(out)
    sidecar = provenance_path(out)
    if os.path.lexists(out) or os.path.lexists(sidecar):
        raise FileExistsError(f'refusing to replace {out} or its provenance')
    requested_month = month
    if month == 'latest':
        with _open_url(LIST_URL, timeout) as response:
            listing = response.read(_LIST_LIMIT + 1)
        if len(listing) > _LIST_LIMIT:
            raise ValueError('oversized standard/list.txt')
        month = latest_month(listing.decode('ascii'))
    url = archive_url(month)
    out.parent.mkdir(parents=True, exist_ok=True)
    compressed = out.suffix.lower() == '.zst'
    with tempfile.TemporaryDirectory(prefix='.offchess-fetch-', dir=out.parent) as temporary:
        sample = Path(temporary) / 'sample'
        metadata = Path(temporary) / 'provenance.json'
        pgn_digest = hashlib.sha256()
        with _open_url(url, timeout) as response, sample.open('wb') as output:
            etag = response.headers.get('ETag')
            modified = response.headers.get('Last-Modified')
            content_length = response.headers.get('Content-Length')
            meter = DigestReader(response, max_bytes)
            writer = zstd.ZstdCompressor(level=3).stream_writer(output, closefd=False) if compressed else nullcontext(output)
            with pgn_stream(meter, True) as decoded, writer as destination:
                reader = RecordReader(decoded)
                for index in range(games):
                    reader.data.clear()
                    record = chess.pgn.read_game(reader, Visitor=MainlineVisitor)
                    if record is None:
                        raise ValueError(f'archive ended after {index} of {games} requested games')
                    if record.issue:
                        raise ValueError(f'cannot fetch whole game {index + 1}: {record.issue}')
                    payload = reader.data.rstrip(b'\r\n') + b'\n\n'
                    destination.write(payload)
                    pgn_digest.update(payload)
        info = {
            'kind': 'offchess.fetch', 'version': 1, 'requested_month': requested_month,
            'month': month, 'url': url, 'index_url': LIST_URL if requested_month == 'latest' else None,
            'requested_games': games, 'games': games, 'fetched_utc': datetime.now(timezone.utc).isoformat(),
            'archive_bytes_read': meter.count, 'archive_prefix_sha256': meter.digest.hexdigest(),
            'archive_content_length': content_length, 'etag': etag, 'last_modified': modified,
            'max_download_bytes': max_bytes, 'pgn_sha256': pgn_digest.hexdigest(),
            'compression': 'zstd' if compressed else 'none', 'size_bytes': sample.stat().st_size,
            'sha256': _file_digest(sample) if compressed else pgn_digest.hexdigest(),
        }
        metadata.write_text(json.dumps(info, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        # Serialize publication across fetches, without relying on hard links
        # (unavailable or emulated on some workspace and network filesystems).
        lock = out.with_name('.' + out.name + '.publish-lock')
        lock.mkdir()
        try:
            if os.path.lexists(out) or os.path.lexists(sidecar):
                raise FileExistsError(f'refusing to replace {out} or its provenance')
            os.rename(metadata, sidecar)
            try:
                os.rename(sample, out)
            except BaseException:
                sidecar.unlink()
                raise
        finally:
            lock.rmdir()
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--month', default='latest', help='latest from standard/list.txt, or YYYY-MM')
    parser.add_argument('--games', type=int, default=1000, help='number of whole PGNs required (default: 1000)')
    parser.add_argument('--out', type=Path, required=True, help='new PGN or .pgn.zst file')
    parser.add_argument('--max-download-bytes', '--max-bytes', dest='max_bytes', type=int,
                        default=DEFAULT_MAX_BYTES, help='hard compressed archive read limit (default: 256 MiB)')
    parser.add_argument('--timeout', type=float, default=30.0, help='socket timeout in seconds')
    args = parser.parse_args(argv)
    try:
        info = fetch(**vars(args))
    except (OSError, ValueError, HTTPException, zstd.ZstdError) as error:
        parser.exit(1, f'fetch: {error}\n')
    print(json.dumps(info, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

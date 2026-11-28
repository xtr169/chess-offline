'''Prepare v1 adjacent, side-to-move transitions from UTF-8 PGN or concatenated .zst frames.

The input order determines shard order, not the game split or sampled plies. All
three split lists are retained, including empty ones for very small samples.
The output directory must be new or empty and is published in a single rename.
'''

from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, replace
import hashlib
import io
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
import warnings

import chess
import chess.pgn
import numpy as np
import zstandard as zstd

from .encoding import META_DIM, N_ACTIONS, action_id, encode
from .fetch import (MAX_PLIES, MAX_RECORD_BYTES, DigestReader, GameTooLong, MainlineVisitor,
                    archive_url, pgn_stream, provenance_path, raw_games)


_SPLITS = ('train', 'val', 'test')
_HORIZONS = (4, 8, 16)
_LEGAL_WIDTH = 256
_SHARD_BYTES = 32 << 20
_CLOCK = re.compile(r'\[%clk\s+([0-9]{1,6}):([0-5][0-9]):([0-5][0-9](?:\.[0-9]+)?)\s*\]', re.I | re.ASCII)
_SITE = re.compile(r'(?:https?://(?:www\.)?lichess\.org/(?:embed/)?)?([a-z0-9]{8})(?:[a-z0-9]{4})?(?:/(?:white|black))?', re.I | re.ASCII)
_OTHER_EVENT = re.compile(r'\b(?:chess[ -]?960|fischer[ -]?random|crazyhouse|bughouse|atomic|horde|antichess|giveaway|suicide|(?:three|3)[ -]?check|racing[ -]?kings|king[ -]?of[ -]?the[ -]?hill)\b')
_WHITE_RESULT = {'1-0': 2, '1/2-1/2': 1, '0-1': 0}
_DTYPES = {
    's': np.uint8, 'sn': np.uint8, 'm': np.float32, 'mn': np.float32,
    'a': np.int16, 'z': np.int8, 'end': np.bool_, 'remaining': np.int32,
    'reply': np.int16, 'material': np.float32, 'root': np.str_, 'prefix': np.str_,
    'game_hash': np.int64,
}


@dataclass(frozen=True)
class _Settings:
    per_game: int
    seed: int
    val_fraction: float
    test_fraction: float
    assume_rated: bool = False


def _header_issue(headers, assume_rated=False):
    event = headers.get('Event', '').strip().casefold()
    variant = headers.get('Variant', 'standard').strip().casefold()
    if variant not in {'standard', 'chess', 'classical', 'normal', 'from position'} or _OTHER_EVENT.search(event):
        return 'nonstandard'
    rated = headers.get('Rated', '').strip().casefold()
    if (rated in {'false', 'no', '0'} or re.search(r'\b(?:casual|unrated)\b', event)
            or (not assume_rated and not re.match(r'^rated\b', event) and rated not in {'true', 'yes', '1'})):
        return 'not_rated'
    termination = headers.get('Termination', '').casefold()
    if any(word in termination for word in ('abandon', 'abort', 'unterminated', 'unplayed', 'cancelled', 'canceled')):
        return 'abandoned'
    if headers.get('SetUp') == '1' and not headers.get('FEN'):
        return 'invalid_root'
    return None


class _Moves(MainlineVisitor):
    def __init__(self, assume_rated=False):
        super().__init__()
        self.assume_rated = assume_rated
        self.root = None
        self.moves = []
        self.clocks = []

    def end_headers(self):
        self.issue = _header_issue(self.headers, self.assume_rated)
        return chess.pgn.SKIP if self.issue else None

    def visit_board(self, board):
        if self.root is None:
            self.root = board.fen(en_passant='fen')
            if type(board) is not chess.Board or board.chess960:
                self.issue = 'nonstandard'
            elif not board.is_valid():
                self.issue = 'invalid_root'

    def visit_move(self, board, move):
        super().visit_move(board, move)
        self.moves.append(move)
        self.clocks.append(None)

    def visit_comment(self, comment):
        if self.moves and self.marker is None:
            text = comment if isinstance(comment, str) else ' '.join(comment)
            match = _CLOCK.search(text)
            if match:
                hours, minutes, seconds = match.groups()
                self.clocks[-1] = int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _identity(site, root, ucis):
    site = (site or '').strip()
    if site not in {'', '?', '*', '-'}:
        clean = site.partition('#')[0].partition('?')[0].rstrip('/')
        match = _SITE.fullmatch(clean)
        if match:
            return 'lichess:' + match.group(1)
        if clean:
            return 'site:' + clean
    return 'moves:' + root + '\0' + ' '.join(ucis)


def _hash(domain, seed, identity):
    key = f'{domain}\0{seed}\0{identity}'.encode('utf-8')
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), 'big')


def _split(game_hash, settings):
    if game_hash < int(settings.test_fraction * (1 << 63)):
        return 'test'
    if game_hash < int((settings.test_fraction + settings.val_fraction) * (1 << 63)):
        return 'val'
    return 'train'


def _sample(total, settings, identity):
    count = settings.per_game
    if not count or count >= total:
        return range(total)
    rng = random.Random(_hash('sample', settings.seed, identity))
    return [rng.randrange(index * total // count, (index + 1) * total // count) for index in range(count)]


def _time_control(text):
    match = re.fullmatch(r'([0-9]{1,9})(?:\+([0-9]{1,9}))?', text.strip())
    return (int(match.group(1)), int(match.group(2) or 0)) if match else (None, None)


def _white_material(board):
    values = ((chess.PAWN, 1), (chess.KNIGHT, 3), (chess.BISHOP, 3), (chess.ROOK, 5), (chess.QUEEN, 9))
    return sum(value * (chess.popcount(board.pieces_mask(piece, chess.WHITE))
                        - chess.popcount(board.pieces_mask(piece, chess.BLACK))) for piece, value in values)


def _decode(raw, settings):
    try:
        game = chess.pgn.read_game(io.StringIO(raw.decode('utf-8-sig')), Visitor=lambda: _Moves(settings.assume_rated))
    except GameTooLong:
        return None, 'too_many_plies', []
    if game is None or game.issue:
        return None, game.issue if game is not None else 'pgn_error', []
    if game.marker not in _WHITE_RESULT:
        return None, 'unfinished', []
    if not game.moves:
        return None, 'no_moves', []

    headers = game.headers
    ucis = [move.uci() for move in game.moves]
    identity = _identity(headers.get('Site'), game.root, ucis)
    game_hash = _hash('split', settings.seed, identity) >> 1
    split = _split(game_hash, settings)
    total = len(ucis)
    sampled = _sample(total, settings, identity)
    selected = set(sampled)
    needed = {ply + distance for ply in sampled for distance in _HORIZONS if ply + distance <= total}
    future = {}
    termination = headers.get('Termination', '').strip().casefold()
    label = 'normal' if termination == 'normal' else 'timeout' if re.search(r'time|flag', termination) else 'other_untrusted'
    white_result = _WHITE_RESULT[game.marker]
    base, inc = _time_control(headers.get('TimeControl', ''))
    white_elo, black_elo = headers.get('WhiteElo'), headers.get('BlackElo')
    board = chess.Board(game.root)
    initial_turn = board.turn
    clocks = {chess.WHITE: None, chess.BLACK: None}

    def features():
        return encode(board, white_elo, black_elo, base, inc, clocks[chess.WHITE], clocks[chess.BLACK])

    rows = []
    cached = None
    for ply, move in enumerate(game.moves):
        # SAN can be legal after an automatic draw. Do not train a played
        # action there, nor let later top-k reanalysis abort on such records.
        # A fifth identical position needs >=16 reversible plies (no nulls).
        if (board.is_insufficient_material() or board.halfmove_clock >= 150 or
                (board.halfmove_clock >= 16 and board.is_fivefold_repetition())):
            return None, 'moves_after_automatic_draw', []
        mover = board.turn
        take = ply in selected
        if take:
            squares, meta = cached if cached is not None else features()
            legal = np.fromiter((action_id(board, candidate) for candidate in board.legal_moves), dtype=np.int16)
            played = action_id(board, move)
            if played not in legal:
                return None, 'pgn_error', []
            if len(legal) > _LEGAL_WIDTH:
                raise ValueError('legal list exceeds v1 shard width; no action was truncated')
            legal.sort()
            row = {
                's': squares, 'm': meta, 'legal': legal, 'a': played, 'root': game.root,
                'prefix': ' '.join(ucis[:ply]), 'game_hash': game_hash, 'end': ply + 1 == total,
                'remaining': total - ply, 'z': (white_result if mover else 2 - white_result) if label == 'normal' else -1,
            }
        board.push(move)
        clocks[mover] = game.clocks[ply]
        if ply + 1 in needed:
            future[ply + 1] = _white_material(board)
        if take:
            cached = features()
            row['sn'], row['mn'] = cached
            row['reply'] = action_id(board, game.moves[ply + 1]) if ply + 1 < total else -1
            rows.append(row)
        else:
            cached = None

    for ply, row in zip(sampled, rows):
        white_to_move = initial_turn if ply % 2 == 0 else not initial_turn
        sign = 1 if white_to_move else -1
        row['material'] = tuple(sign * future.get(ply + distance, math.nan) for distance in _HORIZONS)
    return split, label, rows


def _decode_batch(batch, settings):
    return [_decode(raw, settings) for raw in batch]


def _batches(records, size):
    batch = []
    nbytes = 0
    for record in records:
        if batch and (len(batch) >= size or nbytes + len(record) > 1 << 20):
            yield batch
            batch = []
            nbytes = 0
        batch.append(record)
        nbytes += len(record)
    if batch:
        yield batch


def _decoded(records, settings, pool, workers):
    if pool is None:
        for record in records:
            yield _decode(record, settings)
        return
    batch_size = max(1, min(16, 128 // (settings.per_game or MAX_PLIES)))
    pending = deque()
    for batch in _batches(records, batch_size):
        pending.append(pool.submit(_decode_batch, batch, settings))
        if len(pending) >= 2 * workers:
            yield from pending.popleft().result()
    while pending:
        yield from pending.popleft().result()


class _Shards:
    '''Bound both row count and padded Unicode widths before creating contiguous arrays.'''

    def __init__(self, directory, split, size):
        self.directory = directory
        self.split = split
        self.size = size
        self.rows = []
        self.max_prefix = self.max_root = 0
        self.counts = {}

    def add(self, row):
        prefix_len, root_len = len(row['prefix']), len(row['root'])
        width = max(prefix_len, self.max_prefix) + max(root_len, self.max_root)
        if self.rows and (len(self.rows) + 1) * (1024 + 4 * width) > _SHARD_BYTES:
            self.flush()
        self.max_prefix = max(self.max_prefix, prefix_len)
        self.max_root = max(self.max_root, root_len)
        self.rows.append(row)
        if len(self.rows) >= self.size:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        name = f'{self.split}-{len(self.counts):06d}.npz'
        arrays = {key: np.asarray([row[key] for row in self.rows], dtype=dtype) for key, dtype in _DTYPES.items()}
        legal = np.full((len(self.rows), _LEGAL_WIDTH), -1, dtype=np.int16)
        for index, row in enumerate(self.rows):
            legal[index, :len(row['legal'])] = row['legal']
        np.savez_compressed(self.directory / name, legal=legal, **arrays)
        self.counts[name] = len(self.rows)
        self.rows.clear()
        self.max_prefix = self.max_root = 0


def _source_info(path, size, meter, seen):
    digest = meter.digest.hexdigest()
    full = meter.count == size
    info = {'name': path.name, 'size_bytes': size, 'bytes_read': meter.count, 'games_seen': seen,
            'prefix_sha256': digest, 'sha256': digest if full else None}
    sidecar = provenance_path(path)
    if sidecar.exists():
        with sidecar.open('rb') as source:
            payload = source.read((1 << 20) + 1)
        if len(payload) > 1 << 20:
            raise ValueError('oversized fetch provenance')
        meta = json.loads(payload)
        if not isinstance(meta, dict) or meta.get('kind') != 'offchess.fetch' or meta.get('version') != 1:
            raise ValueError(f'invalid fetch provenance for {path.name}')
        claimed = meta.get('sha256')
        if (not isinstance(claimed, str) or not re.fullmatch('[0-9a-f]{64}', claimed)
                or meta.get('url') != archive_url(meta.get('month')) or meta.get('size_bytes') != size
                or (full and digest != claimed)):
            raise ValueError(f'fetch provenance does not match {path.name}')
        info['fetch'] = {key: meta.get(key) for key in ('month', 'url', 'games', 'sha256', 'archive_prefix_sha256', 'archive_bytes_read')}
        info['fetch_sha256_verified'] = full
    return info


def prepare(input_path, out, *, per_game=4, seed=42, shard_size=4096, val_fraction=0.1,
            test_fraction=0.1, workers=1, max_games=None, assume_rated=False, _range=None):
    '''Return the published manifest. Counts are rows per split; game counts are PGN records.'''
    paths = [Path(input_path)] if isinstance(input_path, (str, os.PathLike)) else [Path(path) for path in input_path]
    if not paths or any(not path.is_file() for path in paths):
        raise ValueError('every input must be an existing PGN or .zst file')
    if _range is not None and (len(paths) != 1 or max_games is None):
        raise ValueError('an audited input range requires a single source and an exact count')
    if per_game < 0 or shard_size < 1 or workers < 1 or (max_games is not None and max_games < 1):
        raise ValueError('invalid sample, shard, worker, or game limit')
    if not (0 <= val_fraction < 1 and 0 <= test_fraction < 1 and val_fraction + test_fraction < 1):
        raise ValueError('held-out fractions must be nonnegative and sum to less than one')
    settings = _Settings(per_game, seed, val_fraction, test_fraction)
    out = Path(out)
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise FileExistsError(f'output must be a new or empty directory: {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.offchess-prepare-', dir=out.parent) as temporary, ExitStack() as stack:
        stage = Path(temporary) / 'dataset'
        stage.mkdir()
        writers = {split: _Shards(stage, split, shard_size) for split in _SPLITS}
        counts = dict.fromkeys(_SPLITS, 0)
        games_per_split = dict.fromkeys(_SPLITS, 0)
        labels = {label: {'games': 0, 'positions': 0} for label in ('normal', 'timeout', 'other_untrusted')}
        skipped = Counter()
        seen = 0
        sources = []
        pool, worker_backend = None, 'serial'
        if workers > 1:
            try:
                pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers))
                worker_backend = 'process'
            except (FileNotFoundError, PermissionError) as error:
                # Android/proot can have no POSIX semaphores. Stay correct and
                # make the slower fallback visible rather than claiming speedup.
                warnings.warn(f'Process pool unavailable ({error}); using threads, not CPU processes.', RuntimeWarning)
                pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
                worker_backend = 'thread-fallback'
        for path in paths:
            if max_games is not None and seen >= max_games:
                break
            start = seen
            # The source sidecar is checked before this dataset can be published.
            local_settings = replace(settings, assume_rated=assume_rated or provenance_path(path).is_file())
            with path.open('rb') as source:
                size = os.fstat(source.fileno()).st_size
                meter = DigestReader(source)
                with pgn_stream(meter, path.suffix.lower() == '.zst') as stream:
                    records = raw_games(stream)
                    if _range is not None:
                        records = _range.records(records, meter)
                    elif max_games is not None:
                        records = islice(records, max_games - seen)
                    for split, status, rows in _decoded(records, local_settings, pool, workers):
                        seen += 1
                        if split is None:
                            skipped[status] += 1
                            if _range is not None:
                                _range.on_decoded(False, 0)
                            continue
                        games_per_split[split] += 1
                        counts[split] += len(rows)
                        labels[status]['games'] += 1
                        labels[status]['positions'] += len(rows)
                        for row in rows:
                            writers[split].add(row)
                        if _range is not None:
                            _range.on_decoded(True, len(rows))
                sources.append(_source_info(path, size, meter, seen - start))
        if not sum(counts.values()):
            raise ValueError(f'no usable positions: {seen} games read; skipped {dict(skipped)}')
        for writer in writers.values():
            writer.flush()
        manifest = {
            'version': 1, 'splits': {split: list(writer.counts) for split, writer in writers.items()},
            'counts': counts, 'shard_counts': {name: count for writer in writers.values() for name, count in writer.counts.items()},
            'positions': sum(counts.values()), 'games_seen': seen, 'games_kept': sum(games_per_split.values()),
            'games_skipped': sum(skipped.values()), 'games_per_split': games_per_split, 'skipped': dict(skipped),
            'labels': labels, 'sources': sources, 'seed': seed, 'per_game': per_game, 'workers': workers,
            'shard_size': shard_size, 'max_games': max_games, 'worker_backend': worker_backend, 'assume_rated': assume_rated, 'val_fraction': val_fraction, 'test_fraction': test_fraction,
            'n_actions': N_ACTIONS, 'meta_dim': META_DIM, 'legal_width': _LEGAL_WIDTH, 'material_horizons': list(_HORIZONS),
            'max_record_bytes': MAX_RECORD_BYTES, 'max_plies': MAX_PLIES,
            'split_method': 'Seeded BLAKE2b, top 63 bits, test then val then train. Group by canonical public site id, other Site, or root FEN plus full UCI for missing Site. Repeated records are not deduplicated.',
            'sampling': 'One random ply per equal-length stratum, independently seeded by game identity. Zero per_game means all plies.',
            'filters': 'Require rated Event/flag unless source is a verified rated fetch or --assume-rated. Always reject explicit casual/unrated. Require standard chess, valid root and parsed mainline, nonempty moves, matching finished result. Exclude aborted/abandoned games; ignore variations.',
            'outcomes': 'Only Normal termination supplies WDL. Keep timeout and other untrusted transitions with z=-1 throughout.',
            'clocks': 'Only post-move mainline %clk updates the mover for the subsequent board. Initially unknown; missing update clears that clock.',
            'history': 'root is the starting FEN; prefix contains all preceding mainline UCI moves, not just sampled moves.',
            'material': 'Future net material for the current player, P/N/B/R/Q = 1/3/3/5/9, NaN beyond the record.',
        }
        if _range is not None:
            if seen != max_games:
                raise ValueError('incomplete input range; refusing to publish')
            proof = _range.manifest()
            if (proof['positions'], proof['games_kept']) != (manifest['positions'], manifest['games_kept']):
                raise ValueError('range counters differ from shard manifest')
            manifest['input_range'] = proof
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
        os.replace(stage, out)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', dest='input_path', nargs='+', action='extend', type=Path, required=True, help='one or more PGN or .zst files')
    parser.add_argument('--out', required=True, type=Path, help='new or empty dataset directory')
    parser.add_argument('--per-game', type=int, default=4, help='stratified plies per game; 0 keeps all (default: 4)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--shard-size', '--shard-rows', type=int, default=4096, help='maximum rows per shard')
    parser.add_argument('--assume-rated', action='store_true', help='known rated archive; accept ambiguous tournament Event names, never explicit casual/unrated')
    parser.add_argument('--workers', type=int, default=1, help='independent ordered PGN decoding workers')
    parser.add_argument('--val-fraction', '--val-frac', type=float, default=0.1)
    parser.add_argument('--test-fraction', '--test-frac', type=float, default=0.1)
    parser.add_argument('--max-games', type=int, help='stop after this many input records, including skips')
    args = parser.parse_args(argv)
    try:
        manifest = prepare(**vars(args))
    except (OSError, ValueError, zstd.ZstdError) as error:
        parser.exit(1, f'prepare: {error}\n')
    print(json.dumps({key: manifest[key] for key in ('games_seen', 'games_kept', 'skipped', 'positions', 'counts')}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

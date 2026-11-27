'''Offline data contract tests; the archive endpoint is always replaced with an in-memory stream.'''

from __future__ import annotations

from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chess
import numpy as np
import zstandard as zstd

from offchess import fetch
from offchess.encoding import META_DIM, N_ACTIONS, action_id, encode
from offchess.prepare import prepare


_LONG = '1. e4 d5 2. exd5 Nf6 3. Nf3 Ng8 4. Ng1 Nf6 5. Nf3 Ng8 6. Ng1 Nf6 7. Nf3 Ng8 8. Ng1 Nf6'


def pgn(site='https://lichess.org/AbCd1234', moves=_LONG, result='1-0', termination='Normal', event='Rated Blitz game', extra=None):
    headers = {'Event': event, 'Site': site, 'Result': result, 'Termination': termination,
               'WhiteElo': '1500', 'BlackElo': '2100', 'TimeControl': '180+2'}
    headers.update(extra or {})
    return ''.join(f'[{key} "{value}"]\n' for key, value in headers.items()) + '\n' + moves + ' ' + result + '\n\n'


def read_rows(directory, manifest):
    for split, names in manifest['splits'].items():
        for name in names:
            with np.load(directory / name, allow_pickle=False) as archive:
                fields = {key: archive[key] for key in archive.files}
            for index in range(len(fields['a'])):
                yield split, {key: array[index] for key, array in fields.items()}


class EncodingTests(unittest.TestCase):
    def test_promotion_space_and_rank_only_flip(self):
        self.assertEqual((N_ACTIONS, META_DIM), (4352, 15))
        white = chess.Board('1r5k/P7/8/8/8/8/8/K7 w - - 0 1')
        black = white.mirror()
        for index, suffix in enumerate('nbrq'):
            for target, file_index in (('a', 0), ('b', 1)):
                white_move = white.parse_uci('a7' + target + '8' + suffix)
                black_move = black.parse_uci('a2' + target + '1' + suffix)
                expected = 4096 + file_index * 4 + index
                self.assertEqual(action_id(white, white_move), expected)
                self.assertEqual(action_id(black, black_move), expected)
        edge = chess.Board('k7/7P/8/8/8/8/8/K7 w - - 0 1')
        self.assertEqual(action_id(edge, edge.parse_uci('h7h8q')), N_ACTIONS - 1)
        np.testing.assert_array_equal(encode(white)[0], encode(black)[0])

    def test_black_ep_last_move_castling_and_condition_order(self):
        board = chess.Board()
        board.push_uci('e2e4')
        squares, meta = encode(board, 1500, 2100, 180, 2, 179, 177)
        self.assertEqual(squares.dtype, np.uint8)
        self.assertEqual(meta.dtype, np.float32)
        self.assertEqual((squares.shape, meta.shape), ((64,), (15,)))
        self.assertEqual(squares[chess.E2], chess.PAWN)
        self.assertEqual(squares[chess.E5], chess.PAWN + 6)
        np.testing.assert_allclose(meta[[4, 7, 8]], np.array([chess.E6, chess.E7, chess.E5]) / 63)
        np.testing.assert_allclose(meta[9:11], [0.7, 0.5])
        self.assertLess(meta[13], meta[14])
        self.assertEqual(action_id(board, board.parse_uci('e7e5')), chess.E2 * 64 + chess.E4)
        asymmetric = chess.Board('r3k2r/8/8/8/8/8/8/R3K2R b Kq - 0 1')
        np.testing.assert_array_equal(encode(asymmetric)[1][:4], [0, 1, 1, 0])
        np.testing.assert_array_equal(encode(chess.Board())[1][7:], [-1] * 8)


class PrepareTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.source = self.base / 'input.pgn'
        self.out = self.base / 'dataset'

    def test_rated_archive_swiss_events_and_explicit_casual(self):
        swiss = 'Rapid swiss https://lichess.org/swiss/demo1234'
        raw = pgn(event=swiss) + pgn(event=swiss, extra={'Rated': 'false'}) + pgn(event='Casual Blitz game')
        self.source.write_text(raw)
        with self.assertRaisesRegex(ValueError, 'no usable positions'):
            prepare(self.source, self.out)
        first = prepare(self.source, self.out, assume_rated=True)
        self.assertEqual((first['games_kept'], first['skipped']), (1, {'not_rated': 2}))
        archive = _Response(zstd.ZstdCompressor().compress(raw.encode()))
        with patch.object(fetch, '_open_url', return_value=archive):
            fetched = self.base / 'official-sample.pgn.zst'
            fetch.fetch('2026-10', 3, fetched)
        second = prepare(fetched, self.base / 'verified-source')
        self.assertEqual((second['games_kept'], second['skipped']), (1, {'not_rated': 2}))
        self.assertTrue(second['sources'][0]['fetch_sha256_verified'])

    def test_timeout_postmove_clocks_and_variations(self):
        moves = '1. e4 { [%clk 0:02:59.5] } (1. d4 { [%clk 9:00:00] } d5) e5 { [%clk 0:02:58] } 2. Nf3 Nc6'
        self.source.write_text(pgn(moves=moves, result='1/2-1/2', termination='Time forfeit'), encoding='utf-8')
        manifest = prepare(self.source, self.out, per_game=0, shard_size=2)
        rows = [row for _, row in read_rows(self.out, manifest)]
        self.assertEqual([int(row['z']) for row in rows], [-1] * 4)
        self.assertEqual(manifest['labels']['timeout'], {'games': 1, 'positions': 4})
        self.assertEqual([int(row['remaining']) for row in rows], [4, 3, 2, 1])
        self.assertEqual([bool(row['end']) for row in rows], [False, False, False, True])
        self.assertEqual([str(row['prefix']) for row in rows], ['', 'e2e4', 'e2e4 e7e5', 'e2e4 e7e5 g1f3'])
        board = chess.Board()
        clocks = {chess.WHITE: None, chess.BLACK: None}
        moves = ['e2e4', 'e7e5', 'g1f3', 'b8c6']
        for ply, (row, uci, post_clock) in enumerate(zip(rows, moves, [179.5, 178, None, None])):
            for name, target in zip(('s', 'm'), encode(board, 1500, 2100, 180, 2, clocks[True], clocks[False])):
                np.testing.assert_array_equal(row[name], target)
            move = board.parse_uci(uci)
            self.assertEqual(row['a'], action_id(board, move))
            clocks[board.turn] = post_clock
            board.push(move)
            for name, target in zip(('sn', 'mn'), encode(board, 1500, 2100, 180, 2, clocks[True], clocks[False])):
                np.testing.assert_array_equal(row[name], target)
            self.assertEqual(row['reply'], action_id(board, board.parse_uci(moves[ply + 1])) if ply < 3 else -1)
        self.assertEqual(rows[0]['material'][0], 0)
        self.assertTrue(np.isnan(rows[-1]['material']).all())

    def test_material_repetition_prefix_and_shard_schema(self):
        data = pgn().encode()
        middle = len(data) // 2
        compressor = zstd.ZstdCompressor(write_checksum=True)
        source = self.base / 'input.pgn.zst'
        source.write_bytes(compressor.compress(data[:middle]) + compressor.compress(data[middle:]))
        manifest = prepare(source, self.out, per_game=0, shard_size=3)
        self.assertEqual(json.loads((self.out / 'manifest.json').read_text()), manifest)
        self.assertEqual(manifest['sources'][0]['sha256'], hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertEqual(sum(manifest['shard_counts'].values()), 16)
        self.assertLessEqual(max(manifest['shard_counts'].values()), 3)
        rows = [row for _, row in read_rows(self.out, manifest)]
        np.testing.assert_array_equal(rows[0]['material'], [1, 1, 1])
        np.testing.assert_allclose(rows[1]['material'], [-1, -1, np.nan], equal_nan=True)
        self.assertEqual(rows[8]['m'][6], 1)
        for ply, row in enumerate(rows):
            board = chess.Board(str(row['root']))
            for uci in str(row['prefix']).split():
                board.push_uci(uci)
            self.assertEqual(len(board.move_stack), ply)
            self.assertEqual(row['z'], 2 if board.turn else 0)
            np.testing.assert_array_equal(encode(board)[1][:9], row['m'][:9])
            legal = row['legal']
            self.assertTrue(np.issubdtype(legal.dtype, np.signedinteger))
            expected = sorted(action_id(board, move) for move in board.legal_moves)
            np.testing.assert_array_equal(legal[:len(expected)], expected)
            self.assertTrue((legal[len(expected):] == -1).all())
            self.assertIn(row['a'], expected)
            if ply < 15:
                np.testing.assert_array_equal(row['sn'], rows[ply + 1]['s'])
                np.testing.assert_array_equal(row['mn'], rows[ply + 1]['m'])

    def test_black_setup_root_and_untrusted_missing_termination(self):
        root = '7k/8/8/4p3/8/8/8/K7 b - - 7 27'
        self.source.write_text(pgn(moves='27... e4 28. Kb2', termination='', extra={'SetUp': '1', 'FEN': root}), encoding='utf-8')
        manifest = prepare(self.source, self.out, per_game=0)
        rows = [row for _, row in read_rows(self.out, manifest)]
        self.assertEqual(str(rows[0]['root']), root)
        self.assertEqual(str(rows[1]['prefix']), 'e5e4')
        self.assertEqual(rows[0]['a'], action_id(chess.Board(root), chess.Move.from_uci('e5e4')))
        np.testing.assert_allclose(rows[0]['m'][9:11], [0.7, 0.5])
        self.assertTrue(all(row['z'] == -1 for row in rows))

    def test_filters_and_no_empty_publish(self):
        bad = (pgn(moves='1. e5') + pgn(termination='Abandoned') + pgn(event='Casual Blitz game')
               + pgn(extra={'Variant': 'Atomic'}) + pgn().replace('Ng1 Nf6 1-0', 'Ng1 Nf6')
               + pgn(result='*'))
        self.source.write_text(bad, encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'no usable positions'):
            prepare(self.source, self.out)
        self.assertFalse(self.out.exists())
        self.source.write_text(bad + pgn(), encoding='utf-8')
        manifest = prepare(self.source, self.out, per_game=2)
        self.assertEqual(manifest['games_seen'], 7)
        self.assertEqual(manifest['games_kept'], 1)
        self.assertEqual(manifest['positions'], 2)
        self.assertEqual(manifest['skipped'], dict.fromkeys(('pgn_error', 'abandoned', 'not_rated', 'nonstandard', 'missing_or_conflicting_result', 'unfinished'), 1))
        with self.assertRaises(FileExistsError):
            prepare(self.source, self.out)

    def test_moves_after_automatic_draw_are_not_training_actions(self):
        dead = pgn(moves='1. Kb2 Kg7', extra={'SetUp': '1', 'FEN': '7k/8/8/8/8/8/8/K7 w - - 0 1'})
        cycles = ' '.join(f'{2*i+1}. Nf3 Nf6 {2*i+2}. Ng1 Ng8' for i in range(4))
        repeated = pgn(moves=cycles + ' 9. e4')
        self.source.write_text(pgn() + dead + repeated)
        manifest = prepare(self.source, self.out, per_game=1)
        self.assertEqual(manifest['games_kept'], 1)
        self.assertEqual(manifest['skipped'], {'moves_after_automatic_draw': 2})

    def test_truncated_frame_does_not_publish_good_prefix(self):
        source = self.base / 'truncated.zst'
        source.write_bytes(zstd.ZstdCompressor(write_checksum=True).compress(pgn().encode())[:-1])
        with self.assertRaises((ValueError, zstd.ZstdError)):
            prepare(source, self.out)
        self.assertFalse(self.out.exists())

    def test_split_and_sampling_independent_of_order_workers_and_shards(self):
        games = [pgn(site=f'https://lichess.org/{number:08d}') for number in range(48)]
        games.append(pgn(site='https://lichess.org/00000000AbCd/black#15'))
        summaries = []
        for run, ordered in enumerate((games, reversed(games))):
            self.source.write_text(''.join(ordered), encoding='utf-8')
            destination = self.base / f'run-{run}'
            manifest = prepare(self.source, destination, workers=run + 1, per_game=3, seed=491,
                               val_fraction=0.25, test_fraction=0.25, shard_size=11 + run)
            self.assertEqual(set(manifest['splits']), {'train', 'val', 'test'})
            self.assertTrue(all(manifest['counts'].values()))
            membership = {}
            by_game = defaultdict(list)
            for split, row in read_rows(destination, manifest):
                key = int(row['game_hash'])
                self.assertEqual(membership.setdefault(key, split), split)
                ply = len(str(row['prefix']).split())
                by_game[key].append(ply)
                board = chess.Board(str(row['root']))
                for uci in str(row['prefix']).split():
                    board.push_uci(uci)
                move = next(candidate for candidate in board.legal_moves if action_id(board, candidate) == row['a'])
                board.push(move)
                np.testing.assert_array_equal(row['sn'], encode(board)[0])
                np.testing.assert_array_equal(row['mn'][:9], encode(board)[1][:9])
                self.assertEqual(row['end'], ply == 15)
            self.assertEqual(len(by_game), 48)
            self.assertEqual(sorted(map(len, by_game.values())), [3] * 47 + [6])
            for plies in by_game.values():
                unique = sorted(set(plies))
                self.assertEqual(len(unique), 3)
                self.assertTrue(unique[0] < 5 <= unique[1] < 10 <= unique[2])
            summaries.append((membership, {key: sorted(plies) for key, plies in by_game.items()}))
        self.assertEqual(summaries[0], summaries[1])


class _Response(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.headers = {'Content-Length': str(len(data))}
        self.consumed = 0

    def read(self, size=-1):
        if size < 0:
            raise AssertionError('unbounded network read')
        chunk = super().read(size)
        self.consumed += len(chunk)
        return chunk


class FetchTests(unittest.TestCase):
    def test_latest_strict_and_bounded_with_verified_provenance(self):
        wanted = fetch.archive_url('2025-02')
        evil = fetch.archive_url('2099-12')
        rejected = [evil.replace('https:', 'http:'), evil.replace('.org/', '.org.example/'), evil + '?x',
                    evil.replace('/standard/', '/standard/../standard/'), evil.replace('2099-12', '2099-13'),
                    evil.replace('standard_rated', 'standard_casual')]
        listing = '\n'.join([wanted, *rejected, fetch.archive_url('2024-12')]).encode()
        with self.assertRaises(ValueError):
            fetch.latest_month('\n'.join(rejected))
        frame = zstd.ZstdCompressor().compress((pgn() * 3).encode())
        archive = frame * 2000
        response = _Response(archive)
        with tempfile.TemporaryDirectory() as temporary, patch.object(fetch, '_open_url', side_effect=[_Response(listing), response]) as opened:
            out = Path(temporary) / 'sample.pgn.zst'
            info = fetch.fetch('latest', 2, out, max_bytes=64 << 10)
            self.assertEqual([call.args[0] for call in opened.call_args_list], [fetch.LIST_URL, wanted])
            self.assertLess(response.consumed, len(archive))
            self.assertEqual(info['archive_bytes_read'], response.consumed)
            self.assertEqual(info['archive_prefix_sha256'], hashlib.sha256(archive[:response.consumed]).hexdigest())
            self.assertEqual(info['sha256'], hashlib.sha256(out.read_bytes()).hexdigest())
            self.assertEqual(info, json.loads(fetch.provenance_path(out).read_text()))
            manifest = prepare(out, Path(temporary) / 'dataset')
            self.assertEqual(manifest['games_seen'], 2)
            self.assertEqual(manifest['sources'][0]['fetch']['url'], wanted)
            self.assertTrue(manifest['sources'][0]['fetch_sha256_verified'])

    def test_pinned_short_invalid_or_capped_archive_is_atomic(self):
        whole = pgn().encode()
        incomplete = pgn(moves='1. e4 e5').rsplit(' 1-0', 1)[0].encode()
        for data, limit in ((whole, 1 << 20), (whole + incomplete, 1 << 20), (whole * 3, 8)):
            with self.subTest(limit=limit, size=len(data)), tempfile.TemporaryDirectory() as temporary:
                out = Path(temporary) / 'plain.pgn'
                with patch.object(fetch, '_open_url', return_value=_Response(zstd.ZstdCompressor().compress(data))) as opened:
                    with self.assertRaises((ValueError, zstd.ZstdError)):
                        fetch.fetch('2020-03', 2, out, max_bytes=limit)
                self.assertEqual(opened.call_args.args[0], fetch.archive_url('2020-03'))
                self.assertFalse(out.exists())
                self.assertFalse(fetch.provenance_path(out).exists())
        with patch.object(fetch, '_open_url') as opened, tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                fetch.fetch('2020-03/other', 1, Path(temporary) / 'bad.pgn')
            opened.assert_not_called()


if __name__ == '__main__':
    unittest.main()

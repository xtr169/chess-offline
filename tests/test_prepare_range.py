import json
import re
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import zstandard as zstd
from offchess.prepare import prepare


def pgn(index):
    result = '*' if index == 3 else '1-0'
    last = ('a3', 'a4', 'c4', 'd5', 'Bc2', 'Bg5')[index]
    moves = '' if index == 3 else (
        '1. e4 {opening note\n[Event "decoy"]\nstill a comment} e5 2. Nf3 Nc6 3. Bb5 a6 '
        '4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6 8. c3 O-O 9. h3 Nb8 '
        f'10. d4 Nbd7 11. {last} ')
    return (f'[Event "Rated Blitz game"]\n[Site "https://lichess.org/{index:08d}"]\n'
            '[Date "2024.01.01"]\n[Round "1"]\n[White "White"]\n[Black "Black"]\n'
            '[WhiteElo "2100"]\n[BlackElo "2100"]\n[TimeControl "300+0"]\n'
            f'[Result "{result}"]\n[Termination "Normal"]\n\n{moves}{result}\n\n').encode()


def fixture(root, label, indices, count):
    source, dest = root / f'{label}.pgn.zst', root / label
    raw = b''.join(pgn(index) for index in indices)
    compress = zstd.ZstdCompressor(level=1).compress
    source.write_bytes(b''.join(compress(raw[start:start + 113]) for start in range(0, len(raw), 113)))
    prepare(source, dest, per_game=4, seed=42, max_games=count)
    return source, dest / 'manifest.json'


def columns(root, names):
    for name in names:
        with np.load(root / name, allow_pickle=False) as shard:
            yield shard['game_hash'], shard['a']


def rows(path):
    splits = json.loads(path.read_bytes())['splits']
    return Counter((game_hash.tobytes(), action.tobytes(), split)
                   for split, entry in splits.items() for hashes, actions in columns(path.parent, entry)
                   for game_hash, action in zip(hashes, actions, strict=True))


class TestPrepareRange(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source, self.previous = fixture(self.root, 'full', range(6), 2)
        self.out = self.root / 'out'

    def published(self):
        return {path: path.read_bytes() for path in (self.out, *self.out.rglob('*')) if path.is_file()}

    def invoke(self, count, job='job', ok=True):
        directory = self.root / job
        directory.mkdir()
        before = self.published()
        proc = subprocess.run([sys.executable, '-m', 'offchess.prepare_range', '--input', self.source,
                               '--previous', self.previous, '--out', self.out, '--count', str(count),
                               '--job-dir', directory, '--workers', '1', '--min-free-gib', '0'],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode == 0, ok, proc.stdout + proc.stderr)
        if not ok:
            self.assertEqual(self.published(), before)

    def test_selected_suffix_and_no_clobber(self):
        original = self.previous.read_bytes()
        _, reference = fixture(self.root, 'reference', range(2, 5), 3)
        self.invoke(3)
        self.assertEqual(self.previous.read_bytes(), original)
        self.assertTrue((self.root / 'job' / 'range-boundary.json').is_file())
        path = self.out / 'manifest.json'
        actual, expected = json.loads(path.read_bytes()), json.loads(reference.read_bytes())
        self.assertTrue(actual['input_range'])
        self.assertEqual(actual['games_seen'], 3)
        for key in {'counts'} | (expected.keys() & {'version', 'format', 'schema_version', 'format_version'}):
            self.assertEqual(actual[key], expected[key])
        selected, prefix = rows(path), rows(self.previous)
        self.assertEqual(selected, rows(reference))
        hashes = {row[0] for row in selected}
        self.assertEqual((len(hashes), sum(selected.values()), sum(prefix.values())), (2, 8, 8))
        self.assertTrue(hashes.isdisjoint(row[0] for row in prefix))
        self.invoke(3, 'fresh-job', ok=False)

    def test_wrong_digest_has_no_boundary(self):
        bad, edits = re.subn(rb'("prefix_sha256"\s*:\s*")([0-9a-fA-F])',
                             lambda hit: hit[1] + (b'1' if hit[2] == b'0' else b'0'), self.previous.read_bytes())
        self.assertEqual(edits, 1)
        self.previous.write_bytes(bad)
        self.invoke(3, ok=False)
        self.assertFalse((self.root / 'job' / 'range-boundary.json').exists())

    def test_short_suffix_publishes_nothing(self):
        self.invoke(5, ok=False)

"""Exercise a true *partial compressed* prefix, rather than only tiny fixtures that fit in lookahead."""
import base64
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import zstandard

from offchess.prepare import prepare


class BufferedPrefix(unittest.TestCase):
    def test_real_buffered_prefix_and_wrong_byte_count(self):
        with tempfile.TemporaryDirectory() as td:
            b = Path(td)
            rng = random.Random(180)
            def game(i):
                msg = base64.b64encode(rng.randbytes(60_000))
                return (f'[Event "Rated Classical game"]\n[Site "https://lichess.org/T{i:07d}"]\n'
                        '[Result "1-0"]\n[Termination "Normal"]\n\n1. e4 {').encode() + msg + b'} e5 1-0\n\n'
            parts = [game(i) for i in range(6)]
            src = b / 'input.pgn.zst'
            compressor = zstandard.ZstdCompressor()
            src.write_bytes(b''.join(compressor.compress(p) for p in parts))
            old = prepare(src, b / 'old', max_games=2, assume_rated=True, seed=42)
            om = b / 'old/manifest.json'; digest = hashlib.sha256(om.read_bytes()).digest()
            expected = old['sources'][0]
            self.assertGreater(expected['bytes_read'], 0)
            self.assertLess(expected['bytes_read'], src.stat().st_size)
            def run(previous, name):
                job = b / ('job-' + name); job.mkdir()
                return subprocess.run([sys.executable, '-m', 'offchess.prepare_range', '--input', str(src),
                                       '--out', str(b/name), '--previous', str(previous), '--count', '3',
                                       '--workers', '1', '--min-free-gib', '0', '--job-dir', str(job)],
                                      text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            ok = run(om, 'new')
            self.assertEqual(ok.returncode, 0, ok.stdout)
            result = json.loads((b/'new/manifest.json').read_text())
            self.assertEqual(result['games_seen'], 3)
            proof = result['input_range']
            self.assertEqual((proof['last_skipped']['record_number'], proof['first_new']['record_number'], proof['last_new']['record_number']), (2, 3, 5))
            self.assertEqual(proof['first_new']['sha256'], hashlib.sha256(parts[2]).hexdigest())
            self.assertEqual(proof['last_new']['sha256'], hashlib.sha256(parts[4]).hexdigest())
            self.assertEqual(json.loads((b/'job-new/range-boundary.json').read_text())['verified_prefix']['prefix_sha256'], expected['prefix_sha256'])
            self.assertEqual(hashlib.sha256(om.read_bytes()).digest(), digest)
            expected['bytes_read'] -= 1
            fake = b/'wrong.json'; fake.write_text(json.dumps(old))
            bad = run(fake, 'unpublished')
            self.assertNotEqual(bad.returncode, 0)
            self.assertFalse((b/'unpublished/manifest.json').exists())

    def test_short_suffix_refused_even_with_valid_rows(self):
        from offchess.prepare_range import prepare_range
        with tempfile.TemporaryDirectory() as td:
            b=Path(td);src=b/'records.pgn'
            src.write_text(''.join(f'[Event "Rated Blitz game"]\n[Site "X{i}"]\n[Result "1-0"]\n\n1. e4 e5 1-0\n\n' for i in range(5)))
            prepare(src, b/'old', max_games=2, assume_rated=True)
            with self.assertRaisesRegex(ValueError, 'EOF'):
                prepare_range(src,b/'short',previous=b/'old/manifest.json',count=4,job_dir=b/'j',workers=1,min_free_gib=0)
            self.assertFalse((b/'short/manifest.json').exists())
            self.assertTrue((b/'old/manifest.json').exists())

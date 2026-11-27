import tempfile
import unittest
from pathlib import Path

import chess

from offchess.puzzles import evaluate, read_rows


_LINE = "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6"


def _row(moves=_LINE, fen=chess.STARTING_FEN):
    return {"FEN": fen, "Moves": moves}


class PuzzleTests(unittest.TestCase):
    def test_solver_sees_only_history_after_opponent_moves(self):
        observed = []
        answers = iter(("e7e5", "b8c6", "a7a6"))

        def predict(board):
            self.assertEqual(board.turn, chess.BLACK)
            observed.append([move.uci() for move in board.move_stack])
            return board.parse_uci(next(answers))

        result = evaluate(predict, [_row()], 1)
        self.assertEqual(observed, [
            ["e2e4"],
            ["e2e4", "e7e5", "g1f3"],
            ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"],
        ])
        self.assertEqual(result["first_move_correct"], 1)
        self.assertEqual(result["full_line_correct"], 1)

    def test_later_miss_preserves_first_move_credit_only(self):
        answers = iter(("e7e5", "g8f6", "e7e5", "b8c6", "a7a6"))
        result = evaluate(lambda board: board.parse_uci(next(answers)), [_row(), _row()], 2)
        self.assertEqual(result["first_move_accuracy"], 1.0)
        self.assertEqual(result["full_line_accuracy"], 0.5)

    def test_an_alternative_mate_is_still_wrong(self):
        row = _row("g8h8 a1a8", fen="6k1/6pp/8/8/8/8/1R6/R3K3 b - - 0 1")

        def predict(board):
            self.assertEqual(board.turn, chess.WHITE)
            for notation in ("a1a8", "b2b8"):
                variation = board.copy()
                variation.push_uci(notation)
                self.assertTrue(variation.is_checkmate())
            return board.parse_uci("b2b8")

        result = evaluate(predict, [row], 1)
        self.assertEqual(result["first_move_correct"], 0)
        self.assertEqual(result["full_line_correct"], 0)

    def test_validate_entire_line_before_inference_and_never_overread(self):
        def rows():
            yield {}
            yield _row(fen="8/8/8/8/8/8/8/8 w - - 0 1")
            yield _row("e2e4")
            yield _row("e2e4 0000")
            yield _row("e2e4 e7e5 g1g8")
            yield _row("e2e4 e7e5")
            self.fail("requested a row past the limit")

        calls = []

        def predict(board):
            calls.append(board.peek().uci())
            return board.parse_uci("e7e5")

        result = evaluate(predict, rows(), 6)
        self.assertEqual(calls, ["e2e4"])
        self.assertEqual((result["rows_read"], result["skipped_invalid"], result["evaluated"]), (6, 5, 1))
        self.assertEqual(result["full_line_accuracy"], 1.0)

    def test_empty_invalid_and_predictor_errors_are_not_successes(self):
        for rows in ([], [_row("e2e4")]):
            count = len(rows)
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, f"rows_read={count}, skipped_invalid={count}"):
                evaluate(lambda board: self.fail("unexpected inference"), rows, 10)
        with self.assertRaisesRegex(ValueError, "positive"):
            evaluate(lambda board: chess.Move.null(), [], 0)
        with self.assertRaisesRegex(ValueError, "predictor must return a legal"):
            evaluate(lambda board: chess.Move.null(), [_row()], 1)

    def _check_reader(self, suffix, compress):
        data = ("PuzzleId,FEN,Moves,Themes\r\n"
                f'local,{chess.STARTING_FEN},e2e4 e7e5,"one,two"\r\n').encode("utf-8-sig")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ("puzzles" + suffix)
            path.write_bytes(compress(data))
            self.assertEqual(list(read_rows(path)), [{"PuzzleId": "local", **_row("e2e4 e7e5"), "Themes": "one,two"}])

    def test_plain_csv(self):
        self._check_reader(".csv", lambda data: data)

    def test_zstd_csv(self):
        try:
            import zstandard
        except ImportError:
            self.skipTest("optional zstandard package is not installed")
        self._check_reader(".csv.zst", zstandard.ZstdCompressor().compress)

    def test_bad_header(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "puzzles.csv"
            path.write_text("position,solution\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "FEN and Moves"):
                list(read_rows(path))


if __name__ == "__main__":
    unittest.main()

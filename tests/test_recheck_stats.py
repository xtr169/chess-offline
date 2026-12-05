import hashlib
import unittest

import numpy as np

from offchess.recheck_stats import summarize


OPPONENT = "bc"
OPENINGS = (
    ("A00", "Polish", "b2b4 d7d5 c1b2 g8f6 e2e3 e7e6 g1f3 f8e7",
     ("1-0", "W"), ("0-1", "W")),
    ("B01", "Scandinavian", "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5 d2d4 g8f6",
     ("0-1", "L"), ("1-0", "L")),
    ("A00", "Grob", "g2g4 d7d5 f1g2 c7c6 d2d3 e7e5 g1f3 f8d6",
     ("1/2-1/2", "D"), ("1/2-1/2", "D")),
    ("E30", "Nimzo-Indian", "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 c1g5 h7h6",
     ("*", "U"), ("0-1", "W")),
)


def draw_indices(seed, count):
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.choice(count, size=(20_000, count), replace=True)


class TestRecheckStats(unittest.TestCase):
    def setUp(self):
        self.book, self.games = [], []
        sides = (("student", OPPONENT, "a2a3 a7a6"),
                 (OPPONENT, "student", "h2h3 b7b6"))
        for eco, name, line, *outcomes in OPENINGS:
            self.book.append(dict(id=name, eco=eco, name=name, uci=line))
            for (white, black, tail), (result, wdlu) in zip(sides, outcomes):
                self.games.append(dict(
                    opening_id=name, white=white, black=black,
                    white_role=white, black_role=black, result=result, wdlu=wdlu,
                    extra_plies=512 if wdlu=="U" else 2, decisions={white: 256 if wdlu=="U" else 1, black: 256 if wdlu=="U" else 1},
                    mainline_sha256=hashlib.sha256(f"{line} {tail}".encode()).hexdigest(),
                ))

    def test_scores_and_intervals(self):
        stats = summarize(self.book, self.games, OPPONENT, formal=False)
        self.assertEqual(stats["n_games"], 8)
        self.assertEqual(stats["n_pairs"], 4)
        self.assertEqual(stats["complete_pairs"], 3)
        self.assertEqual(stats["unpaired_wdlu"], {"W": 3, "D": 2, "L": 2, "U": 1})
        self.assertEqual(stats["complete_pair_score"], 0.5)
        np.testing.assert_array_equal(stats["all_game_score_interval"], [0.5, 0.625])
        self.assertGreater(len(stats["by_family"]), 0)
        self.assertGreater(len(stats["pair_points_bins"]), 0)

        pair_scores = np.array([1.0, 0.0, 0.5])
        pair_means = pair_scores[draw_indices(42, len(pair_scores))].mean(axis=1)

        scores_by_eco = {"B01": (0.0,), "E30": (), "A00": (1.0, 0.5)}
        codes = sorted(code for code, scores in scores_by_eco.items() if scores)
        totals = np.array([sum(scores_by_eco[code]) for code in codes])
        counts = np.array([len(scores_by_eco[code]) for code in codes])
        picks = draw_indices(43, len(codes))
        eco_means = totals[picks].sum(axis=1) / counts[picks].sum(axis=1)

        for key, means in (("complete_pair_ci95", pair_means), ("eco_ci95", eco_means)):
            with self.subTest(key=key):
                np.testing.assert_allclose(stats[key], np.quantile(means, [0.025, 0.975]))

    def test_invalid_games_fail_closed(self):
        first, second, *rest = self.games
        reversed_roles = [
            dict(game, white_role=game["black_role"], black_role=game["white_role"])
            for game in (first, second)
        ]
        for case, games in (
            ("duplicate", [*self.games, first.copy()]),
            ("duplicate side", [first, first.copy(), *rest]),
            ("wrong roles", [*reversed_roles, *rest]),
            ("result contradicts black student's win", [first, dict(second, result="1-0"), *rest]),
            ("missing side", [first, *rest]),
        ):
            with self.subTest(case=case), self.assertRaises((ValueError, AssertionError)):
                summarize(self.book, games, OPPONENT, formal=False)

    def test_no_complete_pairs(self):
        stats = summarize(self.book[-1:], self.games[-2:], OPPONENT, formal=False)
        self.assertEqual(stats["complete_pairs"], 0)
        self.assertIsNone(stats["complete_pair_ci95"])
        self.assertIsNone(stats["eco_ci95"])


if __name__ == "__main__":
    unittest.main()

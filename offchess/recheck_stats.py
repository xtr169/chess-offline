"""Opening-paired statistics for one replay-audited opponent."""

import re
from collections.abc import Mapping
from numbers import Integral

import numpy as np


_BOOK_FIELDS = {"id", "eco", "name", "uci"}
_GAME_FIELDS = {
    "opening_id", "white", "black", "white_role", "black_role",
    "result", "wdlu", "extra_plies", "decisions", "mainline_sha256",
}
_COLORS = ("white", "black")
_ROLES = ("student", "bc", "control")
_FAMILIES = "ABCDE"
_ECO_PREFIX = re.compile(r"[A-E][0-9]{2}")
_RESULT_BY_STUDENT_SEAT = {
    "1-0": ("W", "L"),
    "0-1": ("L", "W"),
    "1/2-1/2": ("D", "D"),
    "*": ("U", "U"),
}
_HALF_POINTS = {"W": 2, "D": 1, "L": 0}
_BIN_LABELS = ("0", "0.5", "1", "1.5", "2")


def _require_fields(record, fields, where):
    if not isinstance(record, Mapping):
        raise ValueError(f"{where}: expected a record")
    missing = fields.difference(record)
    if missing:
        raise ValueError(f"{where}: missing {', '.join(sorted(missing))}")


def _opening_id(value, where):
    if isinstance(value, str) and value.strip():
        return value
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    raise ValueError(f"{where}: invalid opening ID {value!r}")


def _read_outcome(game, opponent, role_names, where):
    roles = (game["white_role"], game["black_role"])
    if roles not in (("student", opponent), (opponent, "student")):
        raise ValueError(f"{where}: invalid roles {roles!r} for opponent {opponent!r}")

    for color, role in zip(_COLORS, roles):
        name = game[color]
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{where}: missing {color} player name")
        label = name.strip().casefold()
        if label in _ROLES and label != role:
            raise ValueError(f"{where}: {color} name {name!r} contradicts role {role!r}")
        if role_names.setdefault(role, name) != name:
            raise ValueError(f"{where}: player name changed for role {role!r}")
    if game["white"].strip().casefold() == game["black"].strip().casefold():
        raise ValueError(f"{where}: both roles have the same player name")

    seat = roles.index("student")
    result = game["result"]
    if not isinstance(result, str) or result not in _RESULT_BY_STUDENT_SEAT:
        raise ValueError(f"{where}: invalid result {result!r}")
    outcome = _RESULT_BY_STUDENT_SEAT[result][seat]
    if game["wdlu"] != outcome:
        raise ValueError(
            f"{where}: result {result!r} with student as {_COLORS[seat]} "
            f"requires {outcome!r}, got {game['wdlu']!r}"
        )

    decisions = game["decisions"]
    if not isinstance(decisions, Mapping) or set(decisions) != {"student", opponent}:
        raise ValueError(f"{where}: invalid decision counters for {opponent!r}")
    for count in (game["extra_plies"], *decisions.values()):
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
            raise ValueError(f"{where}: ply and decision counts must be nonnegative integers")
    if tuple(game[c] for c in _COLORS) != roles or sum(decisions.values()) != game['extra_plies']:
        raise ValueError(f"{where}: role tags or ledger ply count disagree")
    if game['extra_plies'] > 512 or (outcome == 'U' and game['extra_plies'] != 512):
        raise ValueError(f"{where}: invalid capped game")
    if not isinstance(game["mainline_sha256"], str) or not game["mainline_sha256"]:
        raise ValueError(f"{where}: missing mainline digest")
    return seat, outcome


def _wdlu():
    return dict.fromkeys("WDLU", 0)


def _pair_score(half_points, pair_count):
    return half_points / (4 * pair_count) if pair_count else None


def _bootstrap_ci95(unit_half_points, *, seed, unit_pair_counts=None):
    """Sample whole units; each contributes its half-points and its pair count."""
    unit_count = len(unit_half_points)
    if not unit_count:
        return None

    points = np.asarray(unit_half_points, dtype=np.int64)
    sizes = None if unit_pair_counts is None else np.asarray(unit_pair_counts, dtype=np.int64)
    rng = np.random.Generator(np.random.PCG64(seed))
    estimates = np.empty(20_000, dtype=np.float64)

    for start in range(0, estimates.size, 256):
        batch = estimates[start:start + 256]
        indices = rng.integers(0, unit_count, size=(batch.size, unit_count))
        pairs = unit_count if sizes is None else sizes[indices].sum(axis=1)
        batch[:] = points[indices].sum(axis=1) / (4 * pairs)
    return np.quantile(estimates, (0.025, 0.975)).tolist()


def summarize(book, games, opponent, *, formal=True) -> dict:
    """Count every game by student POV, but score pairs only when both games finished."""
    if opponent not in ("bc", "control"):
        raise ValueError("opponent must be 'bc' or 'control'")

    openings = {}
    for index, entry in enumerate(book):
        where = f"book[{index}]"
        _require_fields(entry, _BOOK_FIELDS, where)
        opening_id = _opening_id(entry["id"], where)
        if opening_id in openings:
            raise ValueError(f"{where}: duplicate opening ID {opening_id!r}")
        eco = entry["eco"]
        if not isinstance(eco, str) or not _ECO_PREFIX.fullmatch(eco):
            raise ValueError(f"{where}: invalid ECO {eco!r}")
        openings[opening_id] = (eco[:3], [None, None])

    n_pairs = len(openings)
    if formal and n_pairs != 1024:
        raise ValueError(f"formal analysis requires 1024 opening pairs, got {n_pairs}")

    role_names = {}
    n_games = 0
    for index, game in enumerate(games):
        where = f"games[{index}]"
        _require_fields(game, _GAME_FIELDS, where)
        opening_id = _opening_id(game["opening_id"], where)
        if opening_id not in openings:
            raise ValueError(f"{where}: unknown opening ID {opening_id!r}")
        seat, outcome = _read_outcome(game, opponent, role_names, where)
        seats = openings[opening_id][1]
        if seats[seat] is not None:
            raise ValueError(f"{where}: duplicate student {_COLORS[seat]} for {opening_id!r}")
        seats[seat] = outcome
        n_games += 1

    if formal and n_games != 2048:
        raise ValueError(f"formal analysis requires 2048 games, got {n_games}")

    totals = _wdlu()
    by_color = {color: _wdlu() for color in _COLORS}
    family_wdlu = {family: _wdlu() for family in _FAMILIES}
    family_points = {family: [] for family in _FAMILIES}
    eco_points = {}
    complete_points = []
    bins = [0] * len(_BIN_LABELS)

    for opening_id, (code, seats) in openings.items():
        if None in seats:
            missing = ", ".join(color for color, outcome in zip(_COLORS, seats) if outcome is None)
            raise ValueError(f"opening {opening_id!r}: missing student color(s): {missing}")

        family = code[0]
        cluster = eco_points.setdefault(code, [])
        for color, outcome in zip(_COLORS, seats):
            totals[outcome] += 1
            by_color[color][outcome] += 1
            family_wdlu[family][outcome] += 1

        if "U" not in seats:
            half_points = _HALF_POINTS[seats[0]] + _HALF_POINTS[seats[1]]
            complete_points.append(half_points)
            family_points[family].append(half_points)
            cluster.append(half_points)
            bins[half_points] += 1

    complete_pairs = len(complete_points)
    total_half_points = sum(complete_points)
    by_family = {}
    leave_one_out = {}
    for family in _FAMILIES:
        counts = family_wdlu[family]
        family_pairs = sum(counts.values()) // 2
        finished = len(family_points[family])
        points = sum(family_points[family])
        by_family[family] = {
            "wdlu": counts,
            "n_pairs": family_pairs,
            "complete_pairs": finished,
            "incomplete_pairs": family_pairs - finished,
            "complete_pair_score": _pair_score(points, finished),
        }
        leave_one_out[family] = _pair_score(total_half_points - points, complete_pairs - finished)

    all_game_interval = None
    if n_games:
        known_half_points = 2 * totals["W"] + totals["D"]
        all_game_interval = [
            known_half_points / (2 * n_games),
            (known_half_points + 2 * totals["U"]) / (2 * n_games),
        ]

    clusters = [eco_points[code] for code in sorted(eco_points) if eco_points[code]]
    return {
        "opponent": opponent,
        "n_games": n_games,
        "n_pairs": n_pairs,
        "complete_pairs": complete_pairs,
        "incomplete_pairs": n_pairs - complete_pairs,
        "unpaired_wdlu": totals,
        "by_color": by_color,
        "pair_points_bins": dict(zip(_BIN_LABELS, bins)),
        "pair_outcomes": {
            "ahead": bins[3] + bins[4],
            "tied": bins[2],
            "behind": bins[0] + bins[1],
        },
        "complete_pair_score": _pair_score(total_half_points, complete_pairs),
        "complete_pair_ci95": _bootstrap_ci95(complete_points, seed=42),
        "all_game_score_interval": all_game_interval,
        "by_family": by_family,
        "n_unique_eco": len(eco_points),
        "n_complete_eco": len(clusters),
        "eco_ci95": _bootstrap_ci95(
            [sum(cluster) for cluster in clusters],
            seed=43,
            unit_pair_counts=[len(cluster) for cluster in clusters],
        ),
        "leave_one_family_out_score": leave_one_out,
    }

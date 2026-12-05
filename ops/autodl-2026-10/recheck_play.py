"""Run the locked, play-only paired recheck without aggregating scores."""

import hashlib
import json
import os
import sys
from collections.abc import Mapping
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import chess
import chess.pgn
import torch

if __package__:
    from .eval_kd4 import _Dispatcher, _audit, _openings, _players, _sha
else:
    from eval_kd4 import _Dispatcher, _audit, _openings, _players, _sha

from offchess.paired_arena import run_arena


_LOCKED = {
    "bc": "6daecd148cc3a9ac06f68e70f8d4c1dfec36beedb219c2ee47fafaa471812ab2",
    "student": "d31fe6fc0176f6481d50590025ce96bd00b90a5e8a9c97037db2ddf3bde8c5a8",
    "control": "bc93b934f1394f821af045781582081d2083c2a49c88c87ce0cb37472f49290d",
    "cache": "ba24f02ab9a405f86b4186a35f5c8ec048e47ac47f382df7e79b6589ad7f7930",
}
_ROLES = ("student", "bc", "control")
_COUNTERS = ("returned", "decisions", "extra_nodes")
_MODES = (("kd-student-bc", "bc"), ("kd-student-control", "control"))
_COLORS = ("white", "black")
_PUZZLES = Path(__file__).resolve().parents[1] / "benchmarks/rankprobe-v1/puzzles.json"


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _write_new(path, value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")


def _digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _verified_hashes(paths, expected):
    actual = {name: _sha(path) for name, path in paths.items()}
    mismatches = [name for name in _LOCKED if actual[name] != expected[name]]
    _check(not mismatches, f"source SHA-256 mismatch: {', '.join(mismatches)}")
    return actual


def _preflight(players, old_predictions):
    pilot = old_predictions if isinstance(old_predictions, Mapping) else _read_json(old_predictions)
    _check(isinstance(pilot["rows"], list), "historical predictions must contain a row list")
    rows = pilot["rows"][:32]
    ids = [row["id"] for row in rows]
    wanted = set(ids)
    _check(len(rows) == len(wanted) == 32, "need 32 distinct IDs in the historical prefix")

    corpus = _read_json(_PUZZLES)
    if isinstance(corpus, Mapping):
        tables = [
            value for value in corpus.values()
            if isinstance(value, list) and value and isinstance(value[0], Mapping)
            and {"id", "fen"} <= value[0].keys()
        ]
        _check(len(tables) == 1, "cannot identify a unique committed puzzle table")
        corpus = tables[0]

    positions = {}
    for puzzle in corpus:
        puzzle_id = puzzle["id"]
        if puzzle_id in wanted:
            _check(puzzle_id not in positions, f"duplicate committed puzzle: {puzzle_id}")
            positions[puzzle_id] = puzzle
    _check(positions.keys() == wanted, "historical prefix has IDs missing from the committed corpus")

    boards = []
    for puzzle_id in ids:
        puzzle = positions[puzzle_id]
        board = chess.Board(puzzle["fen"])
        setup = puzzle.get("setup") or []
        for move in setup.split() if isinstance(setup, str) else setup:
            board.push_uci(move)
        boards.append(board)

    checks = {}
    for role in _ROLES:
        expected = [row["moves"][role] for row in rows]
        actual = list(players[role].pick([board.copy() for board in boards]))
        checks[role] = {
            "expected": expected,
            "actual": actual,
            "matches": sum(left == right for left, right in zip(expected, actual)),
            "passed": actual == expected,
        }
    return {
        "passed": all(check["passed"] for check in checks.values()),
        "n_positions": len(rows),
        "probes": [{"id": row["id"], "kind": row["kind"]} for row in rows],
        "roles": checks,
    }


def _expected_keys(openings):
    return {(str(row["id"]), color) for row in openings for color in _COLORS}


def _saved_game_roles(folder, block):
    """Read identities from the audited artifacts, never from game order or filenames."""
    records = _read_json(folder / "arena.json").get("games")
    if isinstance(records, list):
        for white_field, black_field in (("white", "black"), ("white_role", "black_role")):
            fields = {"opening_id", white_field, black_field}
            if all(isinstance(row, Mapping) and fields <= row.keys() for row in records):
                for row in records:
                    yield str(row["opening_id"]), row[white_field], row[black_field]
                return

    by_id = {str(row["id"]): row for row in block}
    for path in folder.rglob("*.pgn"):
        with path.open(encoding="utf-8-sig") as stream:
            headers = chess.pgn.read_headers(stream)
            _check(headers is not None and chess.pgn.read_headers(stream) is None,
                   f"expected one game in {path}")
        ids = {
            value for tag, value in headers.items()
            if tag.replace("_", "").replace("-", "").casefold().endswith("openingid")
        }
        if not ids:
            title = headers.get("Opening")
            if title in by_id:
                ids = {title}
            else:
                ids = {
                    opening_id for opening_id, row in by_id.items()
                    if row["name"] == title and row["eco"] == headers.get("ECO")
                }
        _check(len(ids) == 1 and ids <= by_id.keys(), f"unresolved opening identity in {path}")
        yield ids.pop(), headers["White"], headers["Black"]


def _snapshot(players):
    return {role: players[role].snapshot() for role in _ROLES}


def _play_block(players, hashes, mode, opponent, block, folder, reference_hash):
    if os.path.lexists(folder):
        raise FileExistsError(folder)
    expected = _expected_keys(block)
    sealed, bookhash = _openings(block)
    _check(reference_hash is None or bookhash == reference_hash, "opponents' block digests differ")

    dispatch = _Dispatcher(players, opponent)
    before = _snapshot(players)
    run_arena(dispatch, block, folder, cap=512, group_size=16, formal=True, mode=mode)
    after = _snapshot(players)
    delta = {
        role: {counter: after[role][counter] - before[role][counter] for counter in _COUNTERS}
        for role in _ROLES
    }
    report = _audit(folder, sealed, dispatch, delta, hashes)
    _check(report["n_games"] == 128, f"{folder}: expected 128 audited games")
    _check(report["extra_nodes"] == 0, f"{folder}: extra nodes reported")
    idle = "control" if opponent == "bc" else "bc"
    _check(all(count == 0 for count in delta[idle].values()), f"{folder}: inactive {idle} used")
    _check(all(count >= 0 for usage in delta.values() for count in usage.values()),
           f"{folder}: a usage counter decreased")

    observed = set()
    for opening_id, white, black in _saved_game_roles(folder, block):
        roles = (dispatch.mapping[white], dispatch.mapping[black])
        _check(roles in (dispatch.roles, dispatch.roles[::-1]), f"{folder}: wrong saved players")
        key = (opening_id, "white" if roles[0] == "student" else "black")
        _check(key in expected and key not in observed, f"{folder}: unexpected or repeated {key}")
        observed.add(key)
    _check(observed == expected, f"{folder}: incomplete saved opening/color coverage")
    _write_new(folder / "audit.json", report)
    return bookhash, observed


def run_recheck(bc_path, run_dir, cache_dir, book, old_predictions, out):
    _check(isinstance(book, list) and len(book) == 1024, "book must be a list of 1024 openings")
    _check(all(isinstance(row, Mapping) and set(row) == {"id", "eco", "name", "uci"}
               for row in book), "unexpected sealed opening fields")
    expected = _expected_keys(book)
    _check(len(expected) == 2048, "book opening IDs must be unique")
    book_digest = _digest(book)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    paths = {
        "bc": Path(bc_path),
        "student": Path(run_dir) / "student" / "last.pt",
        "control": Path(run_dir) / "control" / "last.pt",
        "cache": Path(cache_dir) / "cache.json",
    }
    hashes = _verified_hashes(paths, _LOCKED)
    modes = {}
    reference_hashes = None
    progress = sys.stdout
    try:
        with open(os.devnull, "w") as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
            players, _changes = _players(paths, hashes, torch.device("cuda:0"), True, True)
            _check(set(players) == set(_ROLES), "unexpected formal player set")
            try:
                preflight = _preflight(players, old_predictions)
            except Exception as error:
                _write_new(out / "preflight.json", {
                    "passed": False, "source_hashes": hashes, "error": str(error),
                })
                raise
            preflight["source_hashes"] = hashes
            _write_new(out / "preflight.json", preflight)
            _check(preflight["passed"], "historical root picks differ; no arena games started")

            for mode, opponent in _MODES:
                mode_dir = out / mode
                mode_dir.mkdir()
                verified = set()
                block_hashes = []
                for index in range(16):
                    start = index * 64
                    bookhash, keys = _play_block(
                        players, hashes, mode, opponent, book[start:start + 64],
                        mode_dir / f"block-{index:02d}",
                        None if reference_hashes is None else reference_hashes[index],
                    )
                    _check(verified.isdisjoint(keys), f"{mode}: repeated game key across blocks")
                    verified.update(keys)
                    block_hashes.append(bookhash)
                    print(f"{mode}: {index + 1}/16 blocks, {len(verified)}/2048 verified games",
                          file=progress, flush=True)
                _check(verified == expected, f"{mode}: incomplete full-book coverage")
                modes[mode] = {
                    "blocks": len(block_hashes),
                    "verified_games": len(verified),
                    "game_keys_sha256": _digest(sorted(verified)),
                }
                if reference_hashes is None:
                    reference_hashes = block_hashes
    finally:
        final_hashes = _verified_hashes(paths, _LOCKED)
        _check(final_hashes == hashes, "source hashes changed during recheck")

    _check(_digest(book) == book_digest, "book changed during recheck")
    receipt = {
        "formal": True,
        "cap": 512,
        "group_size": 16,
        "openings": len(book),
        "book_sha256": book_digest,
        "block_book_sha256": reference_hashes,
        "source_hashes": hashes,
        "source_hashes_after": final_hashes,
        "modes": modes,
        "blocks": sum(entry["blocks"] for entry in modes.values()),
        "verified_games": sum(entry["verified_games"] for entry in modes.values()),
    }
    _write_new(out / "play-receipt.json", receipt)
    return receipt

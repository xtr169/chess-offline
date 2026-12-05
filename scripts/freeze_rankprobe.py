"""Freeze rank-probe cohorts without an engine or model.

The caller supplies dated, pre-training CC0 inputs and pins library versions.
In puzzles.json, fen is the source FEN, line is the full source UCI list,
setup is line[0], and ref is line[1]. Color is the solver's color after setup.
For "other", ref is the only scoring reference; line is retained for audit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import chess
import chess.pgn


SEED = "offchess-rank-v1"
COLORS = ("white", "black")
PER_COLOR = {"mate1": 128, "mate2": 128, "other": 256}
PUZZLE_QUOTAS = {
    (kind, color): count
    for kind, count in PER_COLOR.items()
    for color in COLORS
}
OPENING_QUOTAS = {"A": 13, "B": 13, "C": 13, "D": 13, "E": 12}
MATERIAL = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}
GAME_TOKEN = r"([A-Za-z0-9]{8})(?:[A-Za-z0-9]{4})?"
GAME_URL = re.compile(
    r"(?i:(?:https?://)?(?:www\.)?lichess\.org)/(?:game/)?"
    + GAME_TOKEN
    + r"(?:/(?:white|black))?/?(?:[?#][^\s]*)?"
)


class Puzzle(NamedTuple):
    id: str
    game: str
    fen: str
    line: tuple[str, ...]
    kind: str
    rating: int
    color: str


def rank(identity: str) -> bytes:
    return hashlib.sha256((SEED + identity).encode("utf-8")).digest()


def input_lines(path, role, inputs):
    """Hash the exact input bytes, including any BOM and line endings."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for number, raw in enumerate(stream):
            digest.update(raw)
            yield raw.decode("utf-8" if number else "utf-8-sig")
    inputs.append({"role": role, "file": path.name, "sha256": digest.hexdigest()})


def table_rows(path, role, inputs, delimiter, required):
    reader = csv.DictReader(
        input_lines(path, role, inputs), delimiter=delimiter, strict=True
    )
    header = reader.fieldnames or []
    missing = required.difference(header)
    if missing:
        raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
    if len(set(header)) != len(header):
        raise ValueError(f"{path}: duplicate column names")
    for row in reader:
        if None in row:
            raise ValueError(f"{path}:{reader.line_num}: too many columns")
        yield reader.line_num, row


def text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def words(value) -> tuple[str, ...]:
    if isinstance(value, list) and all(
        isinstance(item, str) and item.strip() for item in value
    ):
        value = " ".join(value)
    if not isinstance(value, str):
        raise ValueError("expected a string or a list of nonempty strings")
    return tuple(value.split())


def game_ids(row) -> set[str]:
    result = set()
    direct = re.fullmatch(GAME_TOKEN + r"(?:/(?:white|black))?/?(?:[?#][^\s]*)?", text(row.get("GameId")))
    link = GAME_URL.fullmatch(text(row.get("GameUrl")))
    for match in (direct, link):
        if match:
            result.add(match.group(1))
    return result


def fen4(board: chess.Board) -> str:
    return board.fen(en_passant="legal").rsplit(" ", 2)[0]


def push_legal(board: chess.Board, uci: str) -> None:
    if board.is_game_over():
        raise ValueError("move after a terminal position")
    move = board.parse_uci(uci)
    if not move:
        raise ValueError("null move")
    board.push(move)


def solver_board(fen: str, setup: str) -> chess.Board:
    board = chess.Board(fen)
    if not board.is_valid():
        raise ValueError("invalid source position")
    push_legal(board, setup)
    return board


def read_exclusions(paths, inputs):
    ids, games, positions = set(), set(), set()
    for path in paths:
        rows = table_rows(path, "exclude_csv", inputs, ",", {"PuzzleId", "FEN", "Moves"})
        for number, row in rows:
            puzzle_id = text(row["PuzzleId"])
            if not puzzle_id:
                raise ValueError(f"{path}:{number}: missing PuzzleId")
            try:
                moves = words(row["Moves"])
                if not moves:
                    raise ValueError("missing setup move")
                position = fen4(solver_board(text(row["FEN"]), moves[0]))
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: invalid exclusion: {exc}") from exc
            ids.add(puzzle_id)
            games.update(game_ids(row))
            positions.add(position)
    return ids, games, positions


def puzzle_kind(themes, plies):
    distances = {tag for tag in themes if tag.startswith("matein")}
    if distances == {"matein1"} and plies == 2:
        return "mate1"
    if distances == {"matein2"} and plies == 4:
        return "mate2"
    if not distances and "mate" not in themes and plies >= 2:
        return "other"
    return None


def puzzle_candidates(path, inputs):
    for number, raw in enumerate(input_lines(path, "puzzles_jsonl", inputs), 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: {exc.msg}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{number}: expected a JSON object")

        try:
            raw_rating = row.get("Rating")
            rating = int(raw_rating)
            if isinstance(raw_rating, float) and raw_rating != rating:
                continue
            if not 1000 <= rating <= 2400:
                continue
            line = words(row.get("Moves"))
            themes = {tag.casefold() for tag in words(row.get("Themes"))}
        except (TypeError, ValueError, OverflowError):
            continue

        kind = puzzle_kind(themes, len(line))
        puzzle_id = text(row.get("PuzzleId"))
        games = game_ids(row)
        fen = text(row.get("FEN"))
        fields = fen.split()
        if not kind or not puzzle_id or len(games) != 1:
            continue
        if len(fields) != 6 or fields[1] not in {"w", "b"}:
            continue
        color = "black" if fields[1] == "w" else "white"
        yield Puzzle(puzzle_id, games.pop(), fen, line, kind, rating, color)


def has_immediate_mate(board: chess.Board) -> bool:
    for move in board.legal_moves:
        board.push(move)
        try:
            if board.is_checkmate():
                return True
        finally:
            board.pop()
    return False


def proven_reference(board: chess.Board, kind: str, ref: str) -> bool:
    from offchess.tactic_probe import acceptable

    try:
        allowed = acceptable(board, kind, ref)
        if isinstance(allowed, bool):
            return allowed
        if isinstance(allowed, (str, chess.Move)):
            return str(allowed) == ref
        return allowed is not None and any(str(move) == ref for move in allowed)
    except (ValueError, AssertionError):
        return False


def validated_position(puzzle, used_positions):
    try:
        board = solver_board(puzzle.fen, puzzle.line[0])
        position = fen4(board)
        if position in used_positions:
            return None
        end = board.copy()
        for uci in puzzle.line[1:]:
            push_legal(end, uci)
    except ValueError:
        return None

    if puzzle.kind == "other":
        return None if has_immediate_mate(board) else position
    if not end.is_checkmate():
        return None
    if puzzle.kind == "mate2" and not proven_reference(board, puzzle.kind, puzzle.line[1]):
        return None
    return position


def require_quotas(label, counts, quotas):
    shortages = []
    for key, target in quotas.items():
        if counts[key] != target:
            name = "/".join(key) if isinstance(key, tuple) else key
            shortages.append(f"{name}: {counts[key]}/{target}")
    if shortages:
        raise ValueError(f"short {label} cohort: {', '.join(shortages)}")


def select_puzzles(path, exclusions, inputs):
    used_ids, used_games, used_positions = exclusions
    candidates = sorted(puzzle_candidates(path, inputs), key=lambda item: (rank(item.id), item))
    selected = []
    counts = Counter()
    target = sum(PUZZLE_QUOTAS.values())

    for puzzle in candidates:
        group = (puzzle.kind, puzzle.color)
        if counts[group] >= PUZZLE_QUOTAS[group]:
            continue
        if puzzle.id in used_ids or puzzle.game in used_games:
            continue
        position = validated_position(puzzle, used_positions)
        if position is None:
            continue

        used_ids.add(puzzle.id)
        used_games.add(puzzle.game)
        used_positions.add(position)
        counts[group] += 1
        selected.append({
            "id": puzzle.id,
            "game": puzzle.game,
            "fen": puzzle.fen,
            "setup": puzzle.line[0],
            "ref": puzzle.line[1],
            "kind": puzzle.kind,
            "rating": puzzle.rating,
            "line": list(puzzle.line),
            "color": puzzle.color,
        })
        if len(selected) == target:
            break

    require_quotas("puzzle", counts, PUZZLE_QUOTAS)
    return selected, counts


def opening_line(pgn):
    stream = io.StringIO(pgn)
    try:
        game = chess.pgn.read_game(stream)
        if game is None or game.errors or stream.read().strip():
            return None
        board = game.board()
    except ValueError:
        return None
    if type(board) is not chess.Board or board.chess960 or board.fen() != chess.STARTING_FEN:
        return None

    position = fen4(board)
    visited = {position}
    moves = []
    for move in game.mainline_moves():
        if len(moves) >= 14 or not move or not board.is_legal(move):
            return None
        moves.append(board.uci(move))
        board.push(move)
        position = fen4(board)
        if position in visited or board.is_game_over():
            return None
        visited.add(position)

    if len(moves) < 8 or board.is_check():
        return None
    material_difference = sum(
        value * (len(board.pieces(piece, chess.WHITE)) - len(board.pieces(piece, chess.BLACK)))
        for piece, value in MATERIAL.items()
    )
    if abs(material_difference) > 1:
        return None
    return " ".join(moves), position


def select_openings(directory, inputs):
    candidates = []
    for family in OPENING_QUOTAS:
        path = directory / f"{family.lower()}.tsv"
        rows = table_rows(path, "openings_tsv", inputs, "\t", {"eco", "name", "pgn"})
        for _, row in rows:
            eco, name, pgn = (text(row[key]) for key in ("eco", "name", "pgn"))
            if not re.fullmatch(f"{family}[0-9]{{2}}", eco) or not name or not pgn:
                continue
            identity = "\0".join(("opening", eco, name, pgn))
            candidates.append((rank(identity), eco, name, pgn))

    used_codes, used_positions = set(), set()
    selected = []
    counts = Counter()
    target = sum(OPENING_QUOTAS.values())
    for digest, eco, name, pgn in sorted(candidates):
        family = eco[0]
        if counts[family] >= OPENING_QUOTAS[family] or eco in used_codes:
            continue
        line = opening_line(pgn)
        if line is None:
            continue
        uci, position = line
        if position in used_positions:
            continue

        used_codes.add(eco)
        used_positions.add(position)
        counts[family] += 1
        selected.append({
            "id": f"{eco}-{digest.hex()[:16]}",
            "uci": uci,
            "eco": eco,
            "name": name,
        })
        if len(selected) == target:
            break

    require_quotas("opening", counts, OPENING_QUOTAS)
    return selected, counts


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def freeze(args):
    if args.out_dir.exists() or args.out_dir.is_symlink():
        raise FileExistsError(f"refusing existing output path: {args.out_dir}")

    inputs = []
    openings, opening_counts = select_openings(args.openings_dir, inputs)
    exclusions = read_exclusions(args.exclude_csv, inputs)
    puzzles, puzzle_counts = select_puzzles(args.puzzles, exclusions, inputs)

    files = {"puzzles.json": json_bytes(puzzles), "openings.json": json_bytes(openings)}
    seal = {
        "seed": SEED,
        "hash_algorithm": "sha256",
        "inputs": sorted(inputs, key=lambda item: (item["role"], item["file"], item["sha256"])),
        "outputs": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
        "counts": {
            "puzzles": len(puzzles),
            "puzzles_by_kind_color": {
                kind: {color: puzzle_counts[kind, color] for color in COLORS}
                for kind in PER_COLOR
            },
            "openings": len(openings),
            "openings_by_eco_family": dict(opening_counts),
        },
    }
    files["seal.json"] = json_bytes(seal)

    args.out_dir.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        with (args.out_dir / name).open("xb") as stream:
            stream.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--puzzles", required=True, type=Path, help="Pinned Lichess JSONL")
    parser.add_argument("--openings-dir", required=True, type=Path, help="Directory with a.tsv..e.tsv")
    parser.add_argument("--out-dir", required=True, type=Path, help="New directory; must not exist")
    parser.add_argument("--exclude-csv", action="append", default=[], type=Path, help="Repeatable historic CSV")
    args = parser.parse_args()
    try:
        freeze(args)
    except (OSError, ValueError, csv.Error, ImportError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()

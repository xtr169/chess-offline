"""Fixed-endpoint, color-swapped arena for the heads and BC value roles."""

import json
import os
import tempfile
from pathlib import Path
from typing import NamedTuple, Union

import chess
import chess.pgn
import numpy as np

from .ranksearch import choose


_TOP_K, _SEED, _RESAMPLES = 8, 42, 20_000
_PLAYERS = {"white": ("heads", "bc"), "black": ("bc", "heads")}
_GRADES = {
    "1-0": ("W", "L"), "0-1": ("L", "W"),
    "1/2-1/2": ("D", "D"), "*": ("U", "U"),
}
_POINTS = {"W": 1.0, "D": 0.5, "L": 0.0}


class _Opening(NamedTuple):
    number: int
    pair_id: Union[str, int]
    eco: str
    name: str
    board: chess.Board


class _Game(NamedTuple):
    opening: _Opening
    heads_color: str
    board: chess.Board


def _fen4(board):
    return " ".join(board.fen().split()[:4])


def _push(board, uci):
    if not isinstance(uci, str):
        raise ValueError(f"expected a UCI string, got {uci!r}")
    move = board.parse_uci(uci)
    if not move or move.uci() != uci:
        raise ValueError(f"not a standard legal UCI move: {uci!r}")
    board.push(move)


def _prepare(openings, formal):
    openings = list(openings)
    if not openings or (formal and len(openings) != 64):
        raise ValueError("need at least one opening, and exactly 64 in formal mode")

    lines, ids, endings = [], set(), set()
    for number, spec in enumerate(openings, 1):
        pid, eco, name, text = (spec[key] for key in ("id", "eco", "name", "uci"))
        if type(pid) not in (str, int) or not str(pid).strip() or str(pid) in ids:
            raise ValueError(f"invalid or duplicate opening ID: {pid!r}")
        if not all(isinstance(tag, str) and tag.isprintable() for tag in (str(pid), eco, name)):
            raise ValueError(f"invalid opening metadata for {pid!r}")
        if not isinstance(text, str) or not 8 <= len(moves := text.split()) <= 14:
            raise ValueError(f"opening {pid!r} must contain 8..14 UCI plies")

        board = chess.Board()
        position = _fen4(board)
        seen = {position}
        for ply, uci in enumerate(moves, 1):
            try:
                _push(board, uci)
            except ValueError as exc:
                raise ValueError(f"opening {pid!r}, ply {ply}: {exc}") from exc
            position = _fen4(board)
            if position in seen or board.outcome(claim_draw=False) is not None:
                raise ValueError(f"repeated or terminal position in opening {pid!r}, ply {ply}")
            seen.add(position)
        if position in endings:
            raise ValueError(f"duplicate opening endpoint for {pid!r}: {position}")
        endings.add(position)
        ids.add(str(pid))
        lines.append(_Opening(number, pid, eco, name, board))
    return lines


def _publish(path, text):
    """Atomically publish a finished file without replacing an existing one."""
    descriptor, temp = tempfile.mkstemp(dir=path.parent, prefix=".paired-")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        with path.open('xb'):
            pass
        try:
            os.replace(temp, path)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    finally:
        Path(temp).unlink(missing_ok=True)


def _escape_tag(value):
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _matchup(mode):
    if mode == "heads8":
        return _PLAYERS, "heads_color"
    if mode == "bc4-policy":
        roles = ("lookahead4", "policy")
        return {"white": roles, "black": roles[::-1]}, "lookahead4_color"
    if mode in ("kd-student-bc", "kd-student-control"):
        roles = ("student", "bc" if mode == "kd-student-bc" else "control")
        return {"white": roles, "black": roles[::-1]}, "student_color"
    raise ValueError(
        f"mode must be 'heads8', 'bc4-policy', 'kd-student-bc' or 'kd-student-control', got {mode!r}"
    )


def _finish(game, cap, root, ledger, mode="heads8"):
    players, color_key = _matchup(mode)
    opening, color, board = game
    extra = board.ply() - opening.board.ply()
    outcome = board.outcome(claim_draw=False)
    if outcome is None and extra < cap:
        return False
    result, cause = ("*", "ply_cap") if outcome is None else (
        outcome.result(), outcome.termination.name.lower()
    )

    white, black = players[color]
    game_id = f"{opening.number:03d}-{color}"
    relative = f"games/{game_id}.pgn"
    pgn = chess.pgn.Game.from_board(board)
    if mode == "heads8":
        budget_tags = {"TopK": str(_TOP_K)}
    elif mode == "bc4-policy":
        budget_tags = {"LookaheadK": "4", "PolicyK": "1"}
    else:
        budget_tags = {"PolicyK": "1", "ChildNodes": "0"}
    pgn.headers.update(
        Event="Offchess paired arena", Round=f"{opening.number}.{1 if color == 'white' else 2}",
        White=white, Black=black, Result=result, OpeningID=str(opening.pair_id),
        ECO=opening.eco or "?", Opening=opening.name or "?",
        **budget_tags,
        OpeningPlies=str(opening.board.ply()), ExtraPlies=str(extra), PlyCap=str(cap),
        Termination="unterminated" if outcome is None else "normal", TerminationCause=cause,
    )
    tags = "\n".join(f'[{key} "{_escape_tag(value)}"]' for key, value in pgn.headers.items())
    moves = pgn.accept(chess.pgn.StringExporter(headers=False, variations=False, comments=False))
    _publish(root / relative, f"{tags}\n\n{moves}\n\n")

    record = {
        "game_id": game_id, "pair_id": opening.pair_id, "opening_id": opening.pair_id,
        color_key: color, "white_role": white, "black_role": black,
        "result": result, "termination": cause, "extra_plies": extra, "cap": cap,
        "opening_plies": opening.board.ply(), "opening_fen": opening.board.fen(),
        "final_fen": board.fen(), "pgn": relative,
    }
    ledger.write(json.dumps(record, allow_nan=False) + "\n")
    ledger.flush()
    os.fsync(ledger.fileno())
    return True


def _play_group(ranker, games, cap, root, ledger, mode="heads8"):
    players, _ = _matchup(mode)
    live = [game for game in games if not _finish(game, cap, root, ledger, mode=mode)]
    while live:
        batches = {role: [] for role in players["black"]}
        for game in live:
            white, black = players[game.heads_color]
            batches[white if game.board.turn == chess.WHITE else black].append(game)
        live = []
        for role, batch in batches.items():
            if not batch:
                continue
            boards = [game.board.copy(stack=True) for game in batch]
            if mode == "heads8":
                rows = ranker.analyse(boards, k=_TOP_K, roles=(role,))
            else:
                rows = ranker.pick(boards, role)
                if mode != "bc4-policy":
                    rows = tuple(rows)
            if len(rows) != len(batch):
                raise ValueError(f"{role}: expected {len(batch)} rows, got {len(rows)}")
            for game, row in zip(batch, rows):
                _push(game.board, choose(row, role, _TOP_K) if mode == "heads8" else row)
                if not _finish(game, cap, root, ledger, mode=mode):
                    live.append(game)


def _report(lines, records, cap, group_size, formal, mode="heads8"):
    players, color_key = _matchup(mode)
    starts = {line.pair_id: line.board.fen() for line in lines}
    pairs = {pid: {} for pid in starts}
    for row in records:
        pid, color, result = (row.get(key) for key in ("pair_id", color_key, "result"))
        if pid not in pairs or color not in players or color in pairs[pid] or result not in _GRADES:
            raise ValueError(f"unexpected, incomplete, or duplicate game: {(pid, color, result)!r}")
        if (row["opening_id"] != pid or row["opening_fen"] != starts[pid]
                or (row["white_role"], row["black_role"]) != players[color]):
            raise ValueError(f"inconsistent opening or players: {(pid, color)!r}")
        extra, cause = row["extra_plies"], row["termination"]
        if (not cause or row["cap"] != cap or not 0 <= extra <= cap
                or (result == "*") != (cause == "ply_cap") or (result == "*" and extra != cap)):
            raise ValueError(f"inconsistent termination: {(pid, color)!r}")
        pairs[pid][color] = _GRADES[result][0 if color == "white" else 1]

    by_color = {color: dict.fromkeys("WDLU", 0) for color in players}
    complete_color = {color: dict.fromkeys("WDL", 0) for color in players}
    bins = dict.fromkeys(("0", "0.5", "1", "1.5", "2"), 0)
    scores = []
    for pid, sides in pairs.items():
        if sides.keys() != players.keys():
            raise ValueError(f"missing side for pair {pid!r}")
        for color, grade in sides.items():
            by_color[color][grade] += 1
        if "U" in sides.values():
            continue
        for color, grade in sides.items():
            complete_color[color][grade] += 1
        points = sum(_POINTS[grade] for grade in sides.values())
        bins[f"{points:g}"] += 1
        scores.append(points / 2)

    wdlu = {grade: sum(counts[grade] for counts in by_color.values()) for grade in "WDLU"}
    count = sum(wdlu.values())
    if count != 2 * len(lines) or (formal and (len(pairs), count) != (64, 128)):
        raise ValueError("arena count mismatch")
    known_points = wdlu["W"] + 0.5 * wdlu["D"]
    mean = ci = None
    if scores:
        mean = float(np.mean(scores))
        rng = np.random.Generator(np.random.PCG64(_SEED))
        samples = rng.choice(scores, size=(_RESAMPLES, len(scores)), replace=True)
        ci = np.percentile(samples.mean(axis=1), [2.5, 97.5]).tolist()

    report = {
        "formal": formal, "n_pairs": len(pairs), "n_games": count,
        "complete_pairs": len(scores), "incomplete_pairs": len(pairs) - len(scores),
        "unpaired_wdlu": wdlu, f"wdlu_by_{color_key}": by_color,
        f"complete_pair_wdl_by_{color_key}": complete_color, "pair_points_bins": bins,
        "complete_pair_score": mean, "complete_pair_ci95": ci,
        "all_game_score_interval": [known_points / count, (known_points + wdlu["U"]) / count],
        "methods": {
            "design": "Both colors per opening in input order; one analysis after all games.",
            "openings": "Standard start, 8..14 ongoing plies; repetition and endpoint keys are the first four Board.fen() fields.",
            "search": "Shared BC root top-k policy; ranksearch.choose uses one-ply child values of the mover's fixed role.",
            "k": _TOP_K, "group_size_games": group_size, "additional_ply_cap": cap,
            "stop": "Board.outcome(claim_draw=False) takes precedence over cap. No adjudication.",
            "score": "Heads W/D/L = 1/0.5/0. Complete-pair score is mean pair points divided by two.",
            "all_game_interval": "Sharp bounds over all games, assigning every unresolved game 0 or 1 respectively.",
            "bootstrap": {
                "unit": "complete two-game pair", "rng": "NumPy PCG64", "seed": _SEED,
                "resamples": _RESAMPLES, "sampling": "same number of pairs, uniformly with replacement",
                "ci": "95% percentile interval (linear 2.5 and 97.5 percentiles)",
            },
        },
    }
    if mode == "bc4-policy":
        methods = report["methods"]
        methods.update(
            k={"lookahead4": 4, "policy": 1},
            search=("Asymmetric budget: policy takes the top legal move from one BC root evaluation; "
                    "lookahead4 uses one BC root plus up to four extra candidate child evaluations "
                    "to rerank the top policy moves from the mover's perspective."),
            score="lookahead4 W/D/L = 1/0.5/0. Complete-pair score is mean pair points divided by two.",
        )
        methods["bootstrap"]["ci"] += " for the mean lookahead4 score over complete pairs"
    elif color_key == "student_color":
        challenger, reference = players["white"]
        methods = report["methods"]
        methods.update(
            k=1,
            search=(f"{challenger} vs {reference}: both use raw root-only policy. "
                    "Each plays its own top legal move from one root evaluation per move; "
                    "no child nodes are evaluated."),
            score=(f"{challenger} W/D/L = 1/0.5/0. "
                   "Complete-pair score is mean pair points divided by two."),
        )
        methods["bootstrap"]["ci"] += f" for the mean {challenger} score over complete pairs"
    return report


def run_arena(ranker, openings, out_dir, *, cap=512, group_size=16, formal=True, mode="heads8"):
    """Write the games and return arena.json's contents. The parent of out_dir must exist."""
    if type(formal) is not bool or type(group_size) is not int or group_size < 1:
        raise ValueError("formal must be boolean and group_size a positive integer")
    if type(cap) is not int or cap < 0 or (formal and cap != 512):
        raise ValueError("cap must be a nonnegative integer, exactly 512 in formal mode")

    players, _ = _matchup(mode)
    root = Path(out_dir).absolute()
    for name in ("games", "game.jsonl", "arena.json"):
        if os.path.lexists(root / name):
            raise FileExistsError(f"refusing to reuse {root / name}")
    lines = _prepare(openings, formal)
    schedule = [(line, color) for line in lines for color in players]
    root.mkdir(exist_ok=True)
    (root / "games").mkdir()
    with (root / "game.jsonl").open("x+", encoding="utf-8", newline="\n") as ledger:
        for start in range(0, len(schedule), group_size):
            group = [
                _Game(line, color, line.board.copy(stack=True))
                for line, color in schedule[start:start + group_size]
            ]
            _play_group(ranker, group, cap, root, ledger, mode=mode)
            print(f"group {start // group_size + 1}: {start + len(group)}/{len(schedule)} games recorded",
                  flush=True)
        ledger.seek(0)
        report = _report(lines, map(json.loads, ledger), cap, group_size, formal, mode=mode)
    _publish(root / "arena.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report

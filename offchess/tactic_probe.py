"""Offline evaluation of solver first moves on a sealed tactic set."""

from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path
from tempfile import TemporaryDirectory

import chess

_ROLES = ("bc", "heads", "wdl")
_CUTOFFS = (4, 8)
_FIELDS = ("id", "game", "fen", "setup", "ref", "kind", "rating")
_CRITERIA = {
    "mate1": "all legal first moves delivering immediate checkmate",
    "mate2": "all legal first moves forcing checkmate by the solver's second move; no mate in one at root",
    "other": "reference-line proxy, not a verified unique good move; immediate checkmates also count",
}


def _require_ongoing(board, label):
    if not board.is_valid():
        raise ValueError(f"invalid {label}")
    outcome = board.outcome(claim_draw=False)
    if outcome is not None:
        raise ValueError(f"terminal {label}: {outcome.termination.name}")


def _legal_uci(board, text, label):
    if not isinstance(text, str):
        raise ValueError(f"{label} must be a UCI string")
    try:
        move = board.parse_uci(text)
    except ValueError as exc:
        raise ValueError(f"illegal {label}: {text!r}") from exc
    if not move or move.uci() != text:
        raise ValueError(f"null or noncanonical {label}: {text!r}")
    return move


def _immediate_mates(board):
    """Yield mate UCIs from an ongoing board, popping before every yield."""
    for move in board.legal_moves:
        board.push(move)
        try:
            if not board.is_check():
                continue
            outcome = board.outcome(claim_draw=False)
        finally:
            board.pop()
        if outcome is not None and outcome.termination == chess.Termination.CHECKMATE:
            yield move.uci()


def _every_reply_allows_mate(board):
    if board.outcome(claim_draw=False) is not None:
        return False
    for reply in board.legal_moves:
        board.push(reply)
        try:
            if board.outcome(claim_draw=False) is not None:
                return False
            if not any(_immediate_mates(board)):
                return False
        finally:
            board.pop()
    return True


def acceptable(board: chess.Board, kind: str, ref: str) -> set[str]:
    """Return accepted solver UCIs without modifying the board or its history."""
    if not isinstance(kind, str) or kind not in _CRITERIA:
        raise ValueError(f"unknown tactic kind: {kind!r}")
    work = board.copy(stack=True)
    _require_ongoing(work, "solver position")
    _legal_uci(work, ref, "reference")

    accepted = set(_immediate_mates(work))
    if kind == "other":
        accepted.add(ref)
        return accepted

    if kind == "mate2":
        if accepted:
            raise ValueError("mate2 root contains a mate in one")
        for first in work.legal_moves:
            work.push(first)
            try:
                if _every_reply_allows_mate(work):
                    accepted.add(first.uci())
            finally:
                work.pop()

    if ref not in accepted:
        raise ValueError(f"reference {ref!r} is not a proven {kind} first move")
    return accepted


def _prepare(puzzles):
    seen = {"id": set(), "game": set(), "solver position": set()}
    prepared = []
    for index, puzzle in enumerate(puzzles):
        if not isinstance(puzzle, Mapping):
            raise ValueError(f"puzzle {index} is not a mapping")
        missing = [field for field in _FIELDS if puzzle.get(field) is None]
        if missing:
            raise ValueError(f"puzzle {index}: missing or null {', '.join(missing)}")
        meta = {field: puzzle[field] for field in _FIELDS}
        try:
            json.dumps(meta, allow_nan=False)
            fen = meta["fen"]
            if not isinstance(fen, str) or len(fen.split()) != 6:
                raise ValueError("expected a six-field pre-setup FEN")
            board = chess.Board(fen)
            _require_ongoing(board, "pre-setup position")
            board.push(_legal_uci(board, meta["setup"], "setup"))
            meta["solver_fen"] = board.fen()
            position_key = " ".join(meta["solver_fen"].split()[:4])
            for field, value in (
                ("id", meta["id"]),
                ("game", meta["game"]),
                ("solver position", position_key),
            ):
                if isinstance(value, str) and not value.strip():
                    raise ValueError(f"empty {field}")
                if value in seen[field]:
                    raise ValueError(f"duplicate {field}: {value!r}")
                seen[field].add(value)
            accepted = acceptable(board, meta["kind"], meta["ref"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"puzzle {meta['id']!r}: {exc}") from exc
        prepared.append((meta, board, accepted))
    if not prepared:
        raise ValueError("empty puzzle set")
    return prepared


def _vector(value, count, label):
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise ValueError(f"{label} must contain exactly {count} entries")
    return list(value)


def _checked_row(board, row):
    if not isinstance(row, Mapping) or not isinstance(row.get("q"), Mapping):
        raise ValueError("expected a ranker row with role-indexed Q values")
    legal = {move.uci() for move in board.legal_moves}
    count = min(max(_CUTOFFS), len(legal))
    moves = _vector(row.get("moves"), count, "moves")
    if any(not isinstance(move, str) or move not in legal for move in moves):
        raise ValueError("ranker returned an illegal or null candidate")
    if len(set(moves)) != count:
        raise ValueError("ranker returned duplicate candidates")

    wins = _vector(row.get("win"), count, "win")
    if not all(isinstance(flag, bool) for flag in wins):
        raise ValueError("win flags must be booleans")
    scores = {}
    for role in _ROLES:
        values = _vector(row["q"].get(role), count, f"q[{role}]")
        if any(
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            for value in values
        ):
            raise ValueError(f"q[{role}] must contain finite numeric scores")
        scores[role] = [float(value) for value in values]
    return {"moves": moves, "q": scores, "win": wins}


def _chosen_move(row, role, prefix):
    from .ranksearch import choose  # rule-only dataset sealing must not load any network
    choice = choose(row, role, len(prefix))
    if isinstance(choice, Integral) and not isinstance(choice, bool):
        if 0 <= choice < len(prefix):
            return prefix[int(choice)]
        raise ValueError(f"choose returned an out-of-prefix index: {choice}")
    if isinstance(choice, chess.Move):
        choice = choice.uci()
    if not isinstance(choice, str) or choice not in prefix:
        raise ValueError(f"choose returned an out-of-prefix move: {choice!r}")
    return choice


def _audit(meta, accepted, row):
    first = row["moves"][0]
    covered = {}
    decisions = {}
    for cutoff in _CUTOFFS:
        key = str(cutoff)
        prefix = row["moves"][:cutoff]
        covered[key] = not accepted.isdisjoint(prefix)
        decisions[key] = {}
        for role in _ROLES:
            move = _chosen_move(row, role, prefix)
            decisions[key][role] = {"move": move, "correct": move in accepted}
    return {
        **meta,
        "criterion": _CRITERIA[meta["kind"]],
        "accepted": sorted(accepted),
        **row,
        "raw_bc_top1": {"move": first, "correct": first in accepted},
        "covered": covered,
        "decisions": decisions,
    }


def _observe(counts, audit):
    baseline = audit["raw_bc_top1"]["correct"]
    counts["total"] += 1
    counts["top1"] += baseline
    for key, choices in audit["decisions"].items():
        counts["covered", key] += audit["covered"][key]
        for role, choice in choices.items():
            counts[key, role, baseline, choice["correct"]] += 1


def _metrics(counts):
    total = counts["total"]
    top1 = counts["top1"]
    coverage = {}
    reranked = {}
    for cutoff in _CUTOFFS:
        key = str(cutoff)
        covered = counts["covered", key]
        coverage[key] = {"covered": covered, "total": total, "rate": covered / total}
        reranked[key] = {}
        for role in _ROLES:
            broken = counts[key, role, True, False]
            fixed = counts[key, role, False, True]
            correct = counts[key, role, True, True] + fixed
            reranked[key][role] = {
                "broken": broken,
                "fixed": fixed,
                "net": fixed - broken,
                "correct": correct,
                "total": total,
                "accuracy": correct / total,
            }
    return {
        "total": total,
        "raw_bc": {
            "top1": {"correct": top1, "total": total, "accuracy": top1 / total},
            "coverage": coverage,
        },
        "reranked": reranked,
    }


def run_tactics(ranker, puzzles, out_dir, *, group_size=32):
    """Write both audit files without overwriting either and return the summary."""
    if isinstance(group_size, bool) or not isinstance(group_size, Integral) or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    directory = Path(out_dir)
    summary_path = directory / "tactics.json"
    rows_path = directory / "tactics-rows.jsonl"
    for path in (summary_path, rows_path):
        if os.path.lexists(path):
            raise FileExistsError(f"refusing to overwrite {path}")

    prepared = _prepare(puzzles)
    total = len(prepared)
    overall = Counter()
    by_kind = defaultdict(Counter)
    directory.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=directory, prefix=".tactics-") as staging:
        staged_rows = Path(staging) / rows_path.name
        staged_summary = Path(staging) / summary_path.name
        with staged_rows.open("x", encoding="utf-8") as stream:
            for start in range(0, total, group_size):
                batch = prepared[start : start + group_size]
                boards = [board.copy(stack=True) for _, board, _ in batch]
                rows = list(ranker.analyse(boards, k=8, roles=_ROLES))
                if len(rows) != len(batch):
                    raise ValueError(f"ranker returned {len(rows)} rows for {len(batch)} boards")
                for (meta, board, accepted), row in zip(batch, rows):
                    try:
                        audit = _audit(meta, accepted, _checked_row(board, row))
                    except (ValueError, TypeError, OverflowError) as exc:
                        raise ValueError(f"puzzle {meta['id']!r}: {exc}") from exc
                    stream.write(json.dumps(audit, allow_nan=False, separators=(",", ":")) + "\n")
                    _observe(overall, audit)
                    _observe(by_kind[meta["kind"]], audit)
                print(f"tactics: {start + len(batch)}/{total} scored", file=sys.stderr, flush=True)

        report = {
            "criteria": dict(_CRITERIA),
            "comparison": "Broken and fixed are paired against raw BC top1; net is fixed minus broken.",
            "overall": _metrics(overall),
            "by_kind": {kind: _metrics(counts) for kind, counts in by_kind.items()},
        }
        staged_summary.write_text(
            json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
        def publish(src, dst):
            # Reserve without clobbering, then atomically replace our own placeholder.
            with dst.open('xb'):
                pass
            try:
                os.replace(src, dst)
            except BaseException:
                dst.unlink(missing_ok=True)
                raise
        publish(staged_rows, rows_path)
        try:
            publish(staged_summary, summary_path)
        except BaseException:
            rows_path.unlink()
            raise
    return report

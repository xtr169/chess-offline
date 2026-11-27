"""Engine-free, strict reference-line evaluation on local Lichess puzzle CSVs."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import closing
from itertools import islice
from pathlib import Path

import chess


def read_rows(path: str | Path) -> Iterator[dict[str, str]]:
    """Stream a headered .csv or .csv.zst without unpacking it to disk."""
    path = Path(path)
    opener = open
    read_errors = (OSError, UnicodeError, csv.Error)
    if path.name.lower().endswith(".csv.zst"):
        try:
            import zstandard
        except ImportError as exc:
            raise ValueError("reading .csv.zst requires the zstandard package") from exc
        opener = zstandard.open
        read_errors += (zstandard.ZstdError,)
    elif path.suffix.lower() != ".csv":
        raise ValueError(f"{path}: expected a .csv or .csv.zst file")
    emitted = 0
    try:
        with opener(str(path), "rt", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if not {"FEN", "Moves"}.issubset(reader.fieldnames or ()):
                raise ValueError(f"{path}: expected FEN and Moves columns (0 data rows read)")
            for row in reader:
                emitted += 1
                yield row
    except read_errors as exc:
        raise ValueError(f"{path}: CSV read failed after {emitted} data rows: {exc}") from exc


def _reference(row):
    if not isinstance(row, Mapping):
        raise ValueError("expected a puzzle row mapping")
    fen, moves = row.get("FEN"), row.get("Moves")
    if not isinstance(fen, str) or not isinstance(moves, str):
        raise ValueError("expected text FEN and Moves fields")
    board = chess.Board(fen)
    if not board.is_valid():
        raise ValueError("invalid standard chess position")
    tokens = moves.split()
    if len(tokens) < 2:
        raise ValueError("need both a setup move and a solver move")
    validator = board.copy(stack=False)
    line = []
    for token in tokens:
        move = validator.parse_uci(token)
        if not move:
            raise ValueError("null move in puzzle line")
        validator.push(move)
        line.append(move)
    return board, line


def evaluate(
    predictor: Callable[[chess.Board], chess.Move],
    iterable_of_rows: Iterable[Mapping[str, str]],
    limit: int = 100,
) -> dict[str, int | float]:
    """Inspect at most limit rows, including invalid ones. Rates use valid puzzles only.

    Moves[0] is the opponent's setup; later opponent replies are teacher-forced.
    Stop at the first solver mismatch. Even an alternative mate gets no credit.
    Invalid reference lines are discarded in full, before calling the predictor.
    """
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    rows_read = skipped_invalid = first_move_correct = full_line_correct = 0
    last_problem = ""
    for row in islice(iterable_of_rows, limit):
        rows_read += 1
        try:
            board, line = _reference(row)
        except ValueError as exc:
            skipped_invalid += 1
            last_problem = str(exc)
            continue
        for index, expected in enumerate(line):
            if index % 2 == 1:
                guess = predictor(board.copy())
                if not isinstance(guess, chess.Move) or not board.is_legal(guess):
                    raise ValueError(f"row {rows_read}, ply {index + 1}: predictor must return a legal chess.Move, got {guess!r}")
                if guess != expected:
                    break
                if index == 1:
                    first_move_correct += 1
            board.push(expected)
        else:
            full_line_correct += 1
    evaluated = rows_read - skipped_invalid
    if not evaluated:
        detail = f"; last invalid row: {last_problem}" if last_problem else ""
        raise ValueError(f"no valid puzzles (rows_read={rows_read}, skipped_invalid={skipped_invalid}){detail}")
    return {
        "rows_read": rows_read,
        "skipped_invalid": skipped_invalid,
        "evaluated": evaluated,
        "first_move_correct": first_move_correct,
        "full_line_correct": full_line_correct,
        "first_move_accuracy": first_move_correct / evaluated,
        "full_line_accuracy": full_line_correct / evaluated,
    }


def load_predictor(checkpoint: str | Path, device_name: str) -> Callable[[chess.Board], chess.Move]:
    """Load local weights only. Equal legal logits are broken by ascending UCI text."""
    import torch

    from .encoding import action_id, encode
    from .model import ChessNet

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"{device} requested but CUDA is unavailable")
    try:
        payload = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        raise ValueError("checkpoint is not readable with weights_only=True; expected a tensor/state-dict checkpoint") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("checkpoint must be a mapping")
    settings = payload.get("model_config", payload.get("config"))
    if isinstance(settings, Mapping):
        settings = settings.get("model_config", settings.get("model", settings))
    if not isinstance(settings, Mapping):
        raise ValueError("checkpoint needs a model_config or config mapping")
    config = {key: settings[key] for key in ("d", "layers", "heads", "dropout") if key in settings}
    if settings and not config:
        raise ValueError("no ChessNet architecture keys found in checkpoint config")
    state = payload.get("state_dict", payload.get("model"))
    if not isinstance(state, Mapping):
        raise ValueError("checkpoint needs weights under state_dict or model")
    model = ChessNet(**config)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    @torch.inference_mode()
    def predict(board):
        moves = sorted(board.legal_moves, key=chess.Move.uci)
        if not moves:
            raise ValueError("cannot predict from a position with no legal moves")
        squares, metadata = encode(board)
        square_batch = torch.as_tensor(squares, dtype=torch.long, device=device).unsqueeze(0)
        meta_batch = torch.as_tensor(metadata, dtype=torch.float32, device=device).unsqueeze(0)
        ids = torch.tensor([action_id(board, move) for move in moves], dtype=torch.long, device=device)
        logits = model(square_batch, meta_batch)["logits"][0]
        scores = logits.gather(0, ids)
        if not torch.isfinite(scores).all().item():
            raise ValueError("non-finite legal policy logits")
        return moves[scores.argmax().item()]

    return predict


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Local trusted, weights-only compatible checkpoint")
    parser.add_argument("--puzzles", required=True, type=Path, help="Local .csv or .csv.zst")
    parser.add_argument("--limit", "--games", type=int, default=100, help="Maximum input rows, invalid rows included")
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu, cuda, or cuda:1")
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("--limit must be positive")
    try:
        predictor = load_predictor(args.checkpoint, args.device)
        with closing(read_rows(args.puzzles)) as rows:
            report = evaluate(predictor, rows, args.limit)
    except (ImportError, EOFError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps({"scoring": "strict_reference_top1", "limit": args.limit, **report}, sort_keys=True))


if __name__ == "__main__":
    main()

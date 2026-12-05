"""Root-only KD4 evaluation. No training data, cache shards, or optimizers are used."""

import copy
import hashlib
import io
import json
import os
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from numbers import Integral
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import torch

from offchess import ranksearch
from offchess.bc_mode_picker import BCModePicker
from offchess.paired_arena import run_arena


POLICY = frozenset({
    "policy_head.square.weight",
    "policy_head.context.weight",
    "policy_head.context.bias",
})
MATCHES = (("bc", "kd-student-bc"), ("control", "kd-student-control"))
CAP = 512
BATCH = 64


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _field(record, *names):
    for name in names:
        if name in record:
            return record[name]
    raise ValueError(f"missing field: {' / '.join(names)}")


def _count(value):
    _require(isinstance(value, Integral) and not isinstance(value, bool)
             and value >= 0, f"invalid count: {value!r}")
    return int(value)


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write(path, document):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def _load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def _config(value):
    return asdict(value) if is_dataclass(value) else dict(value)


def _online_state(path, expected_config):
    config, state = ranksearch._read_online(path, 'bc', 996159)
    _require(config == expected_config, 'BC config mismatch')
    return state


def _new_net(config):
    return ranksearch.ChessNet(**config)


def _bytes(tensor):
    _require(isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu"
             and tensor.layout == torch.strided, "expected dense CPU state")
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


def _check_state(base, candidate, role, formal):
    _require(set(candidate) == set(base) and POLICY.issubset(base),
             f"{role}: state keys differ")
    if formal: _require(len(set(base) - POLICY) == 190, "expected 190 frozen state entries")
    changed = []
    for name, original in base.items():
        actual = candidate[name]
        _require(actual.shape == original.shape and actual.dtype == original.dtype,
                 f"{role}: shape/dtype mismatch at {name}")
        if not torch.equal(_bytes(actual), _bytes(original)):
            _require(name in POLICY, f"{role}: frozen state changed: {name}")
            changed.append(name)
    _require(changed, f"{role}: no policy weight changed")
    return sorted(changed)


def _native_usage(picker):
    policy=picker.usage['policy']
    _require(policy['candidate_children']==policy['changed_from_policy']==0 and not any(picker.usage['lookahead4'].values()), 'non-raw picker use')
    return _count(policy['decisions']), _count(policy['network_children'])


class _RawPolicy:
    def __init__(self, net, device, amp):
        self.picker = BCModePicker(net, device=device, amp=amp, batch_size=64)
        self.returned = 0

    def pick(self, boards):
        moves = self.picker.pick(boards, "policy")
        _require(len(moves) == len(boards), "picker returned the wrong batch size")
        self.returned += len(moves)
        return moves

    def snapshot(self):
        decisions, extra = _native_usage(self.picker)
        return {"returned": self.returned, "decisions": decisions, "extra_nodes": extra}


def _players(paths, hashes, device, amp, formal):
    checkpoints = {role: _load(paths[role]) for role in ("student", "control")}
    config = _config(checkpoints["student"]["model_config"])
    for role, checkpoint in checkpoints.items():
        _require(checkpoint["format"] == "offchess.kd4.v1"
                 and checkpoint["stage"] == "policy_distill"
                 and checkpoint["role"] == role, f"{role}: wrong checkpoint identity")
        step, rows = _count(checkpoint["step"]), _count(checkpoint["rows"])
        if formal:
            _require((step, rows) == (782, 200000)
                     and checkpoint["settings"]["formal"] is True
                     and hashes["bc"]=="6daecd148cc3a9ac06f68e70f8d4c1dfec36beedb219c2ee47fafaa471812ab2",
                     f"{role}: not a formal final checkpoint")
        _require(checkpoint["parent_sha256"] == hashes["bc"]
                 and checkpoint["cache_sha256"] == hashes["cache"],
                 f"{role}: BC or cache ancestry mismatch")
        _require(_config(checkpoint["model_config"]) == config, f"{role}: config mismatch")

    base = _online_state(paths["bc"], config)
    changes = {role: _check_state(base, checkpoint["model"], role, formal)
               for role, checkpoint in checkpoints.items()}
    states = {"bc": base, **{role: item["model"] for role, item in checkpoints.items()}}
    players = {}
    for role, state in states.items():
        net = _new_net(config)
        net.load_state_dict(state, strict=True, assign=True)
        players[role] = _RawPolicy(net.to(device).eval(), device, amp)
    return players, changes


def _uci(move):
    return move.uci() if isinstance(move, chess.Move) else move


def _legal(board, token):
    move = chess.Move.from_uci(token)
    _require(board.is_legal(move), f"illegal move {token} at {board.fen()}")
    return move


def _openings(source):
    if isinstance(source, Path):
        rows = _jsonl(source) if source.suffix.lower() in (".jsonl", ".ndjson") else _json(source)
    else:
        rows = source
    if isinstance(rows, Mapping):
        rows = rows["openings"] if "openings" in rows else rows.items()

    sealed = {}
    digest = hashlib.sha256()
    for row in rows:
        if isinstance(row, (tuple, list)) and len(row) == 2:
            identifier, prefix = row
        else:
            if not isinstance(row, Mapping):
                row = asdict(row) if is_dataclass(row) else vars(row)
            identifier = _field(row, "opening_id", "id")
            prefix = _field(row, "moves", "prefix_uci", "moves_uci", "uci", "prefix")
        _require(isinstance(identifier, (str, int)) and not isinstance(identifier, bool),
                 "invalid opening ID")
        identifier = str(identifier)
        _require(identifier and identifier not in sealed, f"duplicate/empty ID: {identifier}")
        prefix = tuple(_uci(move) for move in (prefix.split() if isinstance(prefix, str) else prefix))
        board = chess.Board()
        for token in prefix:
            _require(board.outcome(claim_draw=False) is None, f"terminal prefix: {identifier}")
            board.push(_legal(board, token))
        _require(board.outcome(claim_draw=False) is None, f"terminal opening: {identifier}")
        sealed[identifier] = prefix
        digest.update(json.dumps([identifier, prefix], separators=(",", ":")).encode() + b"\n")
    _require(len(sealed) == 64, "expected 64 sealed opening IDs")
    return sealed, digest.hexdigest()


def _ratio(hits, denominator):
    return {"hits": hits, "denominator": denominator,
            "rate": hits / denominator if denominator else None}


def _puzzles(path, players, file_hash):
    rows = _jsonl(path)
    _require(len(rows) == 1024 and len({row["id"] for row in rows}) == 1024,
             "expected 1024 distinct historical puzzles")
    counts = {role: Counter() for role in players}
    predictions, disagreements = [], 0
    for start in range(0, len(rows), BATCH):
        chunk = rows[start:start + BATCH]
        boards = []
        for row in chunk:
            board = chess.Board(row["fen"])
            _require(board.is_valid(), f"invalid puzzle FEN: {row['id']}")
            board.push(_legal(board, row["setup"]))
            _require(board.outcome(claim_draw=False) is None, f"terminal puzzle: {row['id']}")
            boards.append(board)
        picked = {role: [_uci(move) for move in player.pick([board.copy() for board in boards])]
                  for role, player in players.items()}
        for index, (row, board) in enumerate(zip(chunk, boards)):
            accepted = row["accepted"]
            _require(isinstance(accepted, list) and accepted, "missing accepted puzzle moves")
            raw = row["raw_bc_top1"]
            teacher = row["decisions"]["4"]["bc"]["move"]
            moves = {role: batch[index] for role, batch in picked.items()}
            for token in (*accepted, raw["move"], teacher, *moves.values()):
                _legal(board, token)
            _require(raw["correct"] is (raw["move"] in accepted), f"bad BC label: {row['id']}")
            _require(moves["bc"] == raw["move"], f"BC reproduction failed: {row['id']}")
            disagree = raw["move"] != teacher
            disagreements += int(disagree)
            for role, move in moves.items():
                counts[role]["raw"] += int(move in accepted)
                counts[role]["teacher"] += int(move == teacher)
                counts[role]["disagree"] += int(disagree and move == teacher)
            predictions.append({"id": row["id"], "kind": row["kind"], "moves": moves})

    metrics = {}
    for role, tally in counts.items():
        usage = players[role].snapshot()
        _require(usage == {"returned": 1024, "decisions": 1024, "extra_nodes": 0},
                 f"{role}: puzzle usage mismatch: {usage}")
        metrics[role] = {
            "raw_top1": _ratio(tally["raw"], len(rows)),
            "teacher_top1": _ratio(tally["teacher"], len(rows)),
            "teacher_top1_on_bc_teacher_disagreement": _ratio(tally["disagree"], disagreements),
            "usage": usage,
        }
    return {"source_sha256": file_hash, "bc_reproduced": len(rows),
            "bc_teacher_disagreements": disagreements, "roles": metrics, "rows": predictions}


class _Dispatcher:
    def __init__(self, players, opponent):
        self.players = players
        self.roles = ("student", opponent)
        self.slots = (self.roles,)
        self.mapping = {wire: role for pair in self.slots for wire, role in zip(pair, self.roles)}
        self.wire_counts = Counter()

    def pick(self, boards, role):
        _require(role in self.mapping, f"unknown arena role: {role!r}")
        moves = self.players[self.mapping[role]].pick(boards)
        self.wire_counts[role] += len(moves)
        return moves

    __call__ = pick

    def colors(self, white, black):
        names = {white, black}
        _require(names == set(self.roles) or names == set(self.wire_counts),
                 f"unexpected PGN roles: {white!r}, {black!r}")
        mapped = self.mapping[white], self.mapping[black]
        _require(set(mapped) == set(self.roles), "PGN does not contain both roles")
        return mapped


def _replay(game, sealed, dispatcher, ledger_id=None):
    _require(not game.errors, f"PGN parse errors: {game.errors}")
    headers = game.headers
    identifier = next((headers[name] for name in ("OpeningID", "OpeningId", "Opening_ID", "Opening")
                       if name in headers), ledger_id)
    _require(identifier in sealed and (ledger_id is None or identifier == ledger_id),
             f"wrong or missing opening ID: {identifier!r}")
    _require(headers.get("PolicyK")=="1" and headers.get("ChildNodes")=="0" and "LookaheadK" not in headers, "wrong inference protocol")
    white, black = headers["White"], headers["Black"]
    white_role, black_role = dispatcher.colors(white, black)
    board = game.board()
    _require(type(board) is chess.Board and not board.chess960 and board.fen() == chess.STARTING_FEN,
             f"{identifier}: not a standard-start PGN")
    prefix = sealed[identifier]
    decisions = dict.fromkeys(dispatcher.roles, 0)
    digest = hashlib.sha256()
    plies = 0
    for move in game.mainline_moves():
        _require(board.outcome(claim_draw=False) is None and board.is_legal(move),
                 f"{identifier}: illegal continuation at ply {plies + 1}")
        if plies < len(prefix):
            _require(move.uci() == prefix[plies], f"{identifier}: opening prefix mismatch")
        else:
            _require(plies - len(prefix) < CAP, f"{identifier}: exceeded cap")
            decisions[white_role if board.turn == chess.WHITE else black_role] += 1
        digest.update(move.uci().encode("ascii") + b"\n")
        board.push(move)
        plies += 1
    _require(plies >= len(prefix), f"{identifier}: truncated opening")
    extra = plies - len(prefix)
    outcome = board.outcome(claim_draw=False)
    result = headers["Result"]
    if outcome is None:
        _require(result == "*" and extra == CAP, f"{identifier}: invalid unresolved game")
        wdlu = "U"
    else:
        _require(result == outcome.result(), f"{identifier}: terminal result mismatch")
        if outcome.winner is None:
            wdlu = "D"
        else:
            winner = white_role if outcome.winner == chess.WHITE else black_role
            wdlu = "W" if winner == "student" else "L"
    return {"opening_id": identifier, "white": white, "black": black, "white_role": white_role,
            "black_role": black_role, "result": result, "wdlu": wdlu, "extra_plies": extra,
            "decisions": decisions, "mainline_sha256": digest.hexdigest()}


def _insert(table, game):
    key = game["opening_id"], game["white_role"]
    _require(key not in table, f"duplicate opening/color: {key}")
    table[key] = game


def _saved_games(folder, arena, sealed, dispatcher):
    table, ledgers = {}, []
    hashes = {"arena.json": _sha(folder / "arena.json")}
    for path in sorted(folder.rglob("*.pgn")):
        hashes[str(path.relative_to(folder))] = _sha(path)
        with path.open(encoding="utf-8-sig") as stream:
            while (game := chess.pgn.read_game(stream)) is not None:
                _insert(table, _replay(game, sealed, dispatcher))
    for name in ("games", "ledger"):
        if isinstance(arena.get(name), list):
            ledgers.append(arena[name])
    for path in sorted(folder.rglob("*.jsonl")):
        rows = _jsonl(path)
        hashes[str(path.relative_to(folder))] = _sha(path)
        if path.name in ("games.jsonl", "ledger.jsonl") or any(
            "pgn" in row or "extra_plies" in row for row in rows
        ):
            ledgers.append(rows)

    for rows in ledgers:
        mirror = {}
        for row in rows:
            identifier = str(_field(row, "opening_id", "id"))
            white = _field(row, "white", "white_role")
            black = _field(row, "black", "black_role")
            white_role, _ = dispatcher.colors(white, black)
            text = row.get("pgn")
            if isinstance(text, str) and text.lstrip().startswith("["):
                stream = io.StringIO(text)
                parsed = chess.pgn.read_game(stream)
                _require(parsed is not None and chess.pgn.read_game(stream) is None,
                         "expected one PGN in game ledger row")
                game = _replay(parsed, sealed, dispatcher, identifier)
            else:
                game = table[identifier, white_role]
            _require((game["opening_id"], game["white"], game["black"]) == (identifier, white, black),
                     f"{identifier}: PGN/ledger identity mismatch")
            if "extra_plies" in row:
                _require(_count(row["extra_plies"]) == game["extra_plies"], "ledger ply mismatch")
            if "result" in row:
                _require(row["result"] == game["result"], "ledger result mismatch")
            if "wdlu" in row:
                _require(row["wdlu"] == game["wdlu"], "ledger WDLU mismatch")
            _insert(mirror, game)
        if table:
            _require(mirror == table, "ledger and saved PGNs differ")
        else:
            table = mirror
    _require(len(ledgers)==1 and len(ledgers[0])==128 and len(list(folder.rglob("*.pgn")))==128, "incomplete game ledger or PGNs")
    expected = {(identifier, role) for identifier in sealed for role in dispatcher.roles}
    _require(table.keys() == expected, "missing or extra opening/color games")
    return table, hashes


def _pair_stats(table, sealed, roles):
    counts = Counter(game["wdlu"] for game in table.values())
    points = {"W": 1.0, "D": 0.5, "L": 0.0}
    scores = []
    for identifier in sealed:
        pair = [table[identifier, role]["wdlu"] for role in roles]
        if "U" not in pair:
            scores.append(sum(points[result] for result in pair) / 2)
    score, interval = None, None
    if scores:
        values = np.asarray(scores, dtype=np.float64)
        generator = np.random.Generator(np.random.PCG64(42))
        samples = generator.choice(values, size=(20000, len(values)), replace=True)
        score = float(values.mean())
        interval = np.percentile(samples.mean(axis=1), [2.5, 97.5]).tolist()
    return {"n_games": len(table), "unpaired_wdlu": {key: counts[key] for key in "WDLU"},
            "n_complete_pairs": len(scores), "complete_pair_score": score,
            "complete_pair_ci95": interval}


def _reported_wdlu(value):
    if isinstance(value, list):
        _require(len(value) == 4, "bad WDLU vector")
        return dict(zip("WDLU", map(_count, value)))
    aliases = {"w": "W", "win": "W", "wins": "W", "d": "D", "draw": "D", "draws": "D",
               "l": "L", "loss": "L", "losses": "L", "u": "U", "unresolved": "U"}
    result = {aliases[name.lower()]: _count(number) for name, number in value.items()}
    _require(len(value) == 4 and set(result) == set("WDLU"), "incomplete WDLU report")
    return result


def _audit(folder, sealed, dispatcher, delta, input_hashes):
    arena = _json(folder / "arena.json")
    _require(any(set(pair) == set(dispatcher.wire_counts) for pair in dispatcher.slots),
             f"unexpected arena dispatch slots: {list(dispatcher.wire_counts)}")
    table, artifacts = _saved_games(folder, arena, sealed, dispatcher)
    stats = _pair_stats(table, sealed, dispatcher.roles)
    _require(_count(arena["n_games"]) == stats["n_games"] == 128, "arena game count mismatch")
    _require(_reported_wdlu(arena["unpaired_wdlu"]) == stats["unpaired_wdlu"], "arena WDLU mismatch")
    for key in ("complete_pair_score", "complete_pair_ci95"):
        actual, expected = arena[key], stats[key]
        if expected is None:
            _require(actual is None or (key == "complete_pair_ci95" and actual == [None, None]),
                     f"arena {key} should be undefined")
        else:
            _require(np.shape(actual) == np.shape(expected), f"arena {key} shape mismatch")
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=False,
                                       err_msg=f"arena {key} mismatch")

    ledger_counts = Counter()
    for game in table.values():
        ledger_counts.update(game["decisions"])
    wire_counts = Counter()
    for wire, count in dispatcher.wire_counts.items():
        wire_counts[dispatcher.mapping[wire]] += count
    for role, usage in delta.items():
        _require(usage["decisions"] == usage["returned"] == ledger_counts[role] == wire_counts[role],
                 f"{role}: native usage, dispatch, and PGN decision counts differ")
        _require(usage["extra_nodes"] == 0, f"{role}: nonzero extra nodes")
    extra_plies = sum(game["extra_plies"] for game in table.values())
    _require(extra_plies == sum(ledger_counts.values()), "PGN extra-ply total mismatch")
    return {**stats, "mode": folder.name, "inputs_sha256": input_hashes,
            "artifacts_sha256": artifacts, "wire_roles": {
                wire: dispatcher.mapping[wire] for wire in dispatcher.wire_counts},
            "picker_usage_delta": delta, "pgn_decisions": dict(ledger_counts),
            "pgn_extra_plies": extra_plies, "extra_nodes": sum(item["extra_nodes"] for item in delta.values()),
            "games": [table[identifier, role] for identifier in sealed for role in dispatcher.roles]}


@torch.inference_mode()
def evaluate_and_play(bc_path, run_dir, cache_dir, old_puzzle_rows, openings, out,
                      device="cuda:0", amp=True, formal=True):
    """Evaluate sealed puzzles and play each formal pairing once; never resume partial output."""
    run_dir, cache_dir, out = (Path(path).resolve() for path in (run_dir, cache_dir, out))
    paths = {"bc": Path(bc_path).resolve(), "cache": cache_dir / "cache.json",
             "puzzles": Path(old_puzzle_rows).resolve(),
             **{role: run_dir / role / "last.pt" for role in ("student", "control")}}
    sources = [run_dir, cache_dir, *paths.values()]
    if isinstance(openings, (str, os.PathLike)):
        openings = Path(openings).resolve()
        paths["openings_file"] = openings
        sources.append(openings)
    else:
        openings = copy.deepcopy(openings) if isinstance(openings, Mapping) else list(openings)
    for source in sources:
        source = source.resolve()
        _require(not (out == source or out in source.parents or source in out.parents),
                 f"output overlaps input: {source}")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"output is not empty: {out}")

    with (out / "eval.log").open("x", encoding="utf-8", buffering=1) as stream:
        def log(message):
            print(datetime.now(timezone.utc).isoformat(), message, file=stream, flush=True)

        try:
            log("verifying inputs and frozen states")
            hashes = {name: _sha(path) for name, path in paths.items()}
            sealed, hashes["openings_ordered"] = _openings(openings)
            players, changed = _players(paths, hashes, device, amp, formal)
            log("evaluating 1024 sealed puzzle positions with all three raw policies")
            puzzles = _puzzles(paths["puzzles"], players, hashes["puzzles"])
            _write(out / "puzzles.json", puzzles)
            summary = {"inputs_sha256": hashes, "frozen_states_checked_per_role": len(players["bc"].picker.bc_net.state_dict())-len(POLICY),
                       "changed_policy_states": changed, "puzzles_sha256": _sha(out / "puzzles.json"),
                       "puzzles": puzzles["roles"], "matches": {}}

            for opponent, mode in MATCHES:
                folder = out / mode
                folder.mkdir()
                dispatcher = _Dispatcher(players, opponent)
                before = {role: player.snapshot() for role, player in players.items()}
                log(f"starting {mode}: 64 openings, both colors")
                run_arena(dispatcher, copy.deepcopy(openings), folder, cap=512,
                          group_size=16, formal=True, mode=mode)
                after = {role: player.snapshot() for role, player in players.items()}
                delta = {role: {key: value - before[role][key] for key, value in usage.items()}
                         for role, usage in after.items()}
                report = _audit(folder, sealed, dispatcher, delta, hashes)
                _write(folder / "audit.json", report)
                summary["matches"][mode] = {key: value for key, value in report.items() if key != "games"}
                summary["matches"][mode]["audit_sha256"] = _sha(folder / "audit.json")
                log(f"{mode}: WDLU={report['unpaired_wdlu']} CI={report['complete_pair_ci95']} "
                    f"decisions={report['pgn_extra_plies']} extra_nodes={report['extra_nodes']}")

            for name, path in paths.items():
                _require(_sha(path) == hashes[name], f"input changed during evaluation: {name}")
            _write(out / "summary.json", summary)
            log("both matches audited")
            return summary
        except Exception as error:
            log(f"FAILED {type(error).__name__}: {error}")
            raise

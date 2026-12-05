"""ops/autodl-2026-10/audit_bc_mode.py — independent BC replay audit."""
import json
from pathlib import Path
import chess.pgn
import numpy as np

COLORS, LOOK, POLICY = ("white", "black"), "lookahead4", "policy"

def require(ok, message):
    if not ok: raise ValueError(f"BC audit: {message}")

def norm(text): return "".join(char for char in str(text).casefold() if char.isalnum())

def field(record, names, default=...):
    values = {norm(key): value for key, value in record.items()}
    for name in names.split():
        if norm(name) in values: return values[norm(name)]
    if default is ...: raise ValueError(f"missing {names.split()[0]}")
    return default

def panel(source):
    if isinstance(source, (str, Path)):
        text = Path(source).read_text(encoding="utf-8-sig")
        try: source = json.loads(text)
        except json.JSONDecodeError: source = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(source, dict): source = field(source, "openings panel", source)
    rows = source.items() if isinstance(source, dict) else ((field(row, "opening_id id"), row) for row in source)
    prefixes = {}
    for ident, row in rows:
        tokens = field(row, "moves_uci uci_moves prefix_uci uci_prefix opening_uci uci moves prefix") if isinstance(row, dict) else row
        ident, start = str(ident), chess.Board()
        require(ident and ident not in prefixes, f"duplicate or empty opening ID: {ident}")
        prefixes[ident] = [start.push_uci(token) for token in (tokens.split() if isinstance(tokens, str) else tokens)]
    require(len(prefixes) == 64, "expected 64 openings")
    return prefixes

class MarkedGame(chess.pgn.GameBuilder):
    def visit_result(self, result):
        require(self.game.headers["Result"] == result and not hasattr(self.game, "audit_end"), "PGN result marker")
        self.game.audit_end = self.game.end()

def audit(out, openings) -> dict:
    root, prefixes = Path(out).resolve(), panel(openings)
    def load(name): return json.loads((root / name).read_text(encoding="utf-8-sig"))
    rows = [json.loads(line) for line in (root / "game.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    paths = {path for path in root.rglob("*") if path.suffix.lower() == ".pgn" and path.is_file()}
    require(len(rows) == len(paths) == 128, "expected 128 ledger rows and 128 PGNs")
    ids, pairs = set(), {ident: {} for ident in prefixes}
    by_color = {color: dict.fromkeys("WDLU", 0) for color in COLORS}
    decisions, candidates = dict.fromkeys((LOOK, POLICY), 0), 0
    for row in rows:
        gid, oid = str(field(row, "game_id id")), str(field(row, "opening_id opening"))
        path = root / field(row, "pgn_path pgn_relpath pgn_rel pgn_file pgn path")
        require(gid and gid not in ids and oid in pairs and path in paths and path.resolve() == path, f"ID/path: {gid}")
        ids.add(gid); paths.remove(path)
        with path.open(encoding="utf-8-sig") as stream:
            game = chess.pgn.read_game(stream, Visitor=MarkedGame)
            require(game is not None and not game.errors and chess.pgn.read_game(stream) is None, f"malformed/multiple games: {path}")
        headers, board, moves, prefix = game.headers, game.board(), list(game.mainline_moves()), prefixes[oid]
        require(type(board) is chess.Board and not board.chess960 and headers.get("FEN", board.fen()) == chess.STARTING_FEN, f"start: {gid}")
        require(str(field(headers, "game_id", path.stem)) == gid and getattr(game, "audit_end", None) is game.end(), f"ID/end: {gid}")
        require(str(field(headers, "opening_id opening")) == oid and moves[:len(prefix)] == prefix, f"opening: {gid}")
        roles = {side: headers[side.title()] for side in COLORS}
        require(set(roles.values()) == {LOOK, POLICY}, f"PGN players: {gid}")
        require(all(field(row.get("roles", row), f"{side}_role {side}") == roles[side] for side in COLORS), f"ledger roles: {gid}")
        color = next(side for side in COLORS if roles[side] == LOOK)
        require(row["lookahead4_color"] == color and color not in pairs[oid], f"pair/color: {gid}")
        extra = len(moves) - len(prefix)
        require(0 <= extra <= 512 and type(row["extra_plies"]) is int and row["extra_plies"] == extra, f"extra plies: {gid}")
        for ply, move in enumerate(moves):
            require(move and board.is_legal(move) and board.outcome(claim_draw=False) is None, f"illegal/post-terminal: {gid} ply {ply+1}")
            if ply >= len(prefix):
                role = roles["white" if board.turn else "black"]; decisions[role] += 1
                if role == LOOK: candidates += min(4, board.legal_moves.count())
            board.push(move)
        end = board.outcome(claim_draw=False)
        result = end.result() if end else "*"
        require((end or extra == 512) and headers["Result"] == row["result"] == result and row["final_fen"] == board.fen(), f"result/FEN: {gid}")
        cap = field(row, "max_extra_plies cap_extra_plies extra_plies_cap extra_ply_cap ply_cap cap")
        require(type(cap) is int and cap == 512 and field(row, "capped hit_cap", end is None) is (end is None), f"cap: {gid}")
        exact_reason = end.termination.name.lower() if end else "ply_cap"
        require(row["termination"] == headers.get("TerminationCause") == exact_reason, f"termination cause: {gid}")
        require(headers.get("Termination") == ("normal" if end else "unterminated"), f"PGN termination: {gid}")
        require(row["pair_id"] == oid and headers.get("LookaheadK") == "4" and headers.get("PolicyK") == "1", f"protocol: {gid}")
        grade = "U" if not end else "D" if end.winner is None else "W" if end.winner == (color == "white") else "L"
        pairs[oid][color] = grade; by_color[color][grade] += 1
    require(not paths and all(set(pair) == set(COLORS) for pair in pairs.values()), "PGN/pair coverage")
    total = {grade: sum(counts[grade] for counts in by_color.values()) for grade in "WDLU"}
    points = [sum({"W": 1, "D": .5, "L": 0}[grade] for grade in pair.values()) for pair in pairs.values() if "U" not in pair.values()]
    bins = {index / 2: points.count(index / 2) for index in range(5)}
    scores = np.asarray(points, dtype=float) / 2; count = len(scores)
    rng = np.random.Generator(np.random.PCG64(42))
    ci = np.percentile(rng.choice(scores, size=(20000, count)).mean(axis=1), [2.5, 97.5]).tolist() if count else None
    earned = total["W"] + total["D"] / 2
    report = dict(n_games=128, n_openings=64, unpaired_wdlu=total, wdlu_by_lookahead4_color=by_color, complete_pairs=count,
                  pair_points_bins={f"{key:g}": value for key, value in bins.items()}, complete_pair_score=float(scores.mean()) if count else None,
                  complete_pair_ci95=ci, all_game_score_interval=[earned / 128, (earned + total["U"]) / 128], usage={})
    arena = load("arena.json")
    require(arena["formal"] is True and arena["n_pairs"] == 64 and arena["methods"]["bootstrap"]["unit"] == "complete two-game pair", "protocol/size")
    for name in ("n_games", "complete_pairs", "complete_pair_ci95", "all_game_score_interval"):
        recorded = arena[name]
        if isinstance(recorded, dict) and name in ("complete_pair_ci95", "all_game_score_interval"):
            recorded = [field(recorded, aliases) for aliases in ("lo low lower min", "hi high upper max")]
        require(recorded == report[name] or (name == "complete_pair_ci95" and not count and recorded == [None, None]), name)
    for name, expected in (("n_openings", 64), ("incomplete_pairs", 64-count), ("max_extra_plies", 512)):
        if name in arena: require(arena[name] == expected, name)
    def wdlu(raw, expected):
        if isinstance(raw, dict): raw = [field(raw, names) for names in ("W win wins", "D draw draws", "L loss losses", "U unresolved")]
        require(raw == list(expected.values()), f"W/D/L/U: {raw} != {expected}")
    wdlu(arena["unpaired_wdlu"], total)
    per = arena["wdlu_by_lookahead4_color"]; require(set(per) == set(COLORS), "color keys")
    for color in COLORS: wdlu(per[color], by_color[color])
    require(field(arena, "complete_pair_score complete_pair_mean_score complete_pair_score_mean") == report["complete_pair_score"], "pair score")
    counts = field(arena, "pair_points_bins pair_point_bins pair_bins complete_pair_points_bins pair_points_histogram pair_points")
    if isinstance(counts, dict):
        sparse = {}
        for label, frequency in counts.items():
            if norm(label) in {"u", "incomplete", "unresolved"}: require(frequency == 64-count, "incomplete bin"); continue
            point = float(label); require(point in bins and point not in sparse, f"pair bin: {label}"); sparse[point] = frequency
        counts = [sparse.get(point, 0) for point in bins]
    require(counts == list(bins.values()), "pair points bins")
    raw = load("usage.json"); usage = field(raw, "roles by_role usage_by_role role_usage", raw)
    require(set(decisions) <= usage.keys() and (usage is raw or set(usage) == set(decisions)), "usage roles")
    keys = ("decisions", "candidate_children", "network_children", "changed_from_policy")
    for role in decisions:
        values = [usage[role][key] for key in keys]
        require(all(type(value) is int and value >= 0 for value in values), f"{role}: nonnegative integer counters required")
        observed, children, neural, changed = values
        require(observed == decisions[role] and children == (candidates if role == LOOK else 0), f"{role}: decisions/children")
        require((0 < neural <= children and changed <= observed) if role == LOOK else neural == changed == 0, f"{role}: network/changed")
        report["usage"][role] = dict(zip(keys, values))
    with (root / "independent-audit.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"BC audit: 128 games {total}; {count}/64 complete pairs, CI95={ci}; {candidates} lookahead4 children")
    return report

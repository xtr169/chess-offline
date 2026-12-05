#!/usr/bin/env python3
import csv, io, json, re, sys
from hashlib import sha256
from pathlib import Path

import chess
from freeze_rankprobe import OPENING_QUOTAS, fen4, json_bytes, opening_line

DOMAIN = "offchess-bc-rank4-vs-policy-v1"
PRIOR = "e5d609bf36f39004400ea6b271477b75a0aa764630c014b8a732559cf43f882d"
MANIFEST = Path(__file__).resolve().parents[1] / "ops/benchmarks/rankprobe-sources.json"


def line_info(eco, opening_id, line):
    if isinstance(line, tuple) and len(line) == 2:
        line = line[0]
    moves = tuple(map(str, line.split() if isinstance(line, str) else line or ()))
    board = chess.Board()
    path = [fen4(board)]
    for move in moves:
        board.push_uci(move)
        path.append(fen4(board))
    return moves, path, {("eco", eco), ("id", opening_id), ("moves", moves), ("end", path[-1])}


def main(source_dir, previous, output, *, extra=(), domain=DOMAIN, prefix="bc4-"):
    raw = previous.read_bytes()
    if sha256(raw).hexdigest() != PRIOR:
        raise SystemExit("Previous openings.json SHA-256 mismatch")
    document = json.loads(raw)
    old = document["openings"] if isinstance(document, dict) else document
    if not isinstance(old, list) or len(old) != 64:
        raise SystemExit("Expected exactly 64 previous openings")
    sample = old[0]
    id_key = next(key for key in ("id", "opening_id", "openingId") if key in sample)
    move_key = next(key for key in ("moves_uci", "uci_moves", "uci", "moves", "line") if key in sample)
    seen, old_ends, old_late = set(), set(), set()
    extra_hashes = []
    for other, expected in extra:
        more = other.read_bytes()
        if sha256(more).hexdigest() != expected: raise ValueError('historical opening hash mismatch')
        rows = json.loads(more)
        if len(rows) != 64: raise ValueError('expected another full historic panel')
        old = [*old, *rows]
        extra_hashes.append(expected)
    for row in old:
        eco = row.get("eco") or re.search(r"\b[A-E][0-9]{2}\b", row["name"]).group()
        _, path, keys = line_info(eco.upper(), row[id_key], row[move_key])
        seen.update(keys)
        old_ends.add(path[-1])
        old_late.update(path[8:])

    source = json.loads(MANIFEST.read_bytes())["openings"]
    ranked = []
    for band in "abcde":
        filename = band + ".tsv"
        raw = (source_dir / filename).read_bytes()
        if sha256(raw).hexdigest() != source["sha256"][filename]:
            raise SystemExit(f"{filename}: SHA-256 mismatch")
        for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), delimiter="\t"):
            fields = row["eco"], row["name"], row["pgn"]
            rank = sha256("\0".join((domain, *fields)).encode("utf-8")).hexdigest()
            ranked.append((rank, *fields))

    quotas = {band.upper(): limit for band, limit in OPENING_QUOTAS.items()}
    counts, panel = dict.fromkeys("ABCDE", 0), []
    for rank, eco, name, pgn in sorted(ranked):
        band, opening_id = eco[0], prefix + rank[:16]
        if counts[band] >= quotas[band] or ("eco", eco) in seen:
            continue
        moves, path, keys = line_info(eco, opening_id, opening_line(pgn))
        display = name if "eco" in sample else f"{eco} {name}"
        keys.add(("name", display))
        if not 8 <= len(moves) <= 14 or keys & seen:
            continue
        if not old_ends.isdisjoint(path[1:]) or path[-1] in old_late:
            continue
        encoded = " ".join(moves) if isinstance(sample[move_key], str) else list(moves)
        entry = {id_key: opening_id, "eco": eco, "name": display, move_key: encoded,
                 "fen4": path[-1], "end_fen4": path[-1], "plies": len(moves)}
        panel.append({key: value for key, value in entry.items() if key in sample})
        seen.update(keys)
        counts[band] += 1

    if counts != quotas or counts != dict(A=13, B=13, C=13, D=13, E=12):
        raise SystemExit(f"Opening quotas unmet: {counts}")
    data = json_bytes({"openings": panel} if isinstance(document, dict) else panel)
    seal = {"openings_sha256": sha256(data).hexdigest(), "count": len(panel), "quotas": counts,
            "rank_domain": domain, "source": source,
            "exclusions": {"prior_sha256": PRIOR, "prior_count": len(old),
                           "matches": ["eco", "id", "move_sequence", "legal_fen4_endpoint"],
                           "any_ply_hits_prior_endpoint": True, "endpoint_hits_prior_from_ply": 8}}
    if extra_hashes: seal["exclusions"]["extra_panel_sha256"] = extra_hashes
    files = (("openings.json", data), ("seal.json", json_bytes(seal)))
    output.mkdir(parents=True, exist_ok=False)
    for filename, payload in files:
        with (output / filename).open("xb") as stream:
            stream.write(payload)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: freeze_bc_mode_openings.py SOURCE_DIR OLD_OPENINGS_JSON NEW_DIR")
    main(*map(Path, sys.argv[1:]))

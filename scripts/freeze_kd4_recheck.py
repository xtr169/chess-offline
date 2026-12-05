import csv
import io
import json
import sys
from hashlib import sha256
from pathlib import Path

import chess
from freeze_rankprobe import fen4, json_bytes, opening_line

BENCH = Path(__file__).resolve().parents[1] / "ops/benchmarks"
SEED, SIZE = "KD4R-book-v1", 1024
PAST = {
    "rankprobe-v1/openings.json": "e5d609bf36f39004400ea6b271477b75a0aa764630c014b8a732559cf43f882d",
    "bc-rank4-policy-v1/openings.json": "c586b0b6e29419c8c64866538cc73a510598b45946c6303fb0aee68473936c1f",
    "distill-rank4-200k-v1/openings.json": "6c7c1aa32da87cf819092b7ff3a79eb32f5cd8259d87b9be8cc8e31f8bec9988",
}


def book_hash(tag, *fields):
    return sha256("\0".join((f"{SEED}:{tag}", *fields)).encode("utf-8")).hexdigest()


def ordered(tag, ends):
    return sorted(ends, key=lambda end: (book_hash(tag, end), end))


def verified(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch: {path}")
    return data


def positions(uci):
    board = chess.Board()
    for move in uci.split():
        board.push_uci(move)
        yield fen4(board)


def main(src, out):
    old_ends, old_late = set(), set()
    for path, expected in PAST.items():
        panel = json.loads(verified(BENCH / path, expected))
        if not isinstance(panel, list) or len(panel) != 64:
            raise ValueError(f"expected 64 openings: {path}")
        for row in panel:
            trail = list(positions(row["uci"]))
            old_ends.add(trail[-1])
            old_late.update(trail[7:])

    source = json.loads((BENCH / "rankprobe-sources.json").read_bytes())["openings"]
    pins = source.pop("sha256")
    inputs = {name: pins[name] for name in ("a.tsv", "b.tsv", "c.tsv", "d.tsv", "e.tsv")}
    best = {}
    for filename, expected in inputs.items():
        data = verified(src / filename, expected)
        for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), delimiter="\t"):
            eco, name, pgn = row["eco"], row["name"], row["pgn"]
            line = opening_line(pgn)
            if line is None:
                continue
            uci, end = line
            if end in old_late or any(pos in old_ends for pos in positions(uci)):
                continue
            key = (book_hash("represent", eco, name, pgn), eco, name, pgn)
            if end not in best or key < best[end][0]:
                best[end] = key, {"eco": eco, "name": name, "uci": uci}

    eligible = len(best)
    if eligible != 1042:
        raise ValueError(f"expected 1042 eligible endpoints, found {eligible}")
    groups = {family: [] for family in "ABCDE"}
    for end, (_, row) in best.items():
        groups[row["eco"][0]].append(end)
    counts = {family: len(ends) for family, ends in groups.items()}
    quotas, remainders = {}, {}
    for family, count in counts.items():
        quotas[family], remainders[family] = divmod(SIZE * count, eligible)
    seats = SIZE - sum(quotas.values())
    for family in sorted(groups, key=lambda family: (-remainders[family], family))[:seats]:
        quotas[family] += 1

    chosen = []
    for family, ends in groups.items():
        chosen.extend(ordered("select", ends)[:quotas[family]])
    panel = [{"id": "re-" + book_hash("id", end)[:20], **best[end][1]}
             for end in ordered("order", chosen)]
    omitted = sorted(set(best).difference(chosen))
    if len(panel) != SIZE or len({row["id"] for row in panel}) != SIZE or len(omitted) != 18:
        raise ValueError("invalid panel size or duplicate ID")

    payload = json_bytes(panel)
    seal = json_bytes({
        "seed": SEED,
        "source": {**source, "manifest": "ops/benchmarks/rankprobe-sources.json#/openings"},
        "past_sha256": PAST, "input_sha256": inputs, "openings_sha256": sha256(payload).hexdigest(),
        "counts": {"eligible": eligible, "eligible_by_family": counts,
                   "selected": len(panel), "omitted": len(omitted)},
        "quotas": quotas, "omitted_fen4": omitted,
    })
    out.mkdir(parents=True, exist_ok=False)
    (out / "openings.json").write_bytes(payload)
    (out / "seal.json").write_bytes(seal)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python scripts/freeze_kd4_recheck.py SOURCE_TSV_DIR NEW_OUT_DIR")
    main(Path(sys.argv[1]), Path(sys.argv[2]))

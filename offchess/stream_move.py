"""Verified, atomic BC migration primitive. Its caller authenticates physical shard lineage under the trainer lock."""

import hashlib
import json
import os
import re
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile

from offchess.train import _load, atomic_save


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _json_object(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs), "duplicate JSON key")
    return result


def _same_json(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False
    )


def _manifest(filename):
    path = Path(filename).resolve(strict=True)
    raw = path.read_bytes()
    doc = json.loads(raw, object_pairs_hook=_json_object)
    _require(isinstance(doc, dict), "manifest is not an object")
    return path, doc, hashlib.sha256(raw).hexdigest()


def _valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def train_names(names, bounds):
    _require(isinstance(bounds, (list, tuple)) and len(bounds) == 2, "invalid train bounds")
    first, stop = bounds
    _require(type(first) is type(stop) is int and 0 <= first < stop
             and isinstance(names, list) and len(names) == stop - first, "invalid train bounds")
    _require(all(name == f"train-{index:06d}.npz" for index, name in enumerate(names, first)),
             "train shards do not match bounds")


def _split_names(names, split):
    _require(isinstance(names, list)
             and all(isinstance(name, str) and re.fullmatch(rf"{split}-[0-9]{{6}}\.npz", name)
                     for name in names)
             and len(set(names)) == len(names), f"invalid {split} shard names")


def _segment(doc):
    _require(doc.get("kind") == "offchess.bc.segment.v1" and isinstance(doc.get("source"), dict),
             "not a BC segment")
    _require(all(type(doc["source"].get(key)) is int for key in ("max_games", "per_game", "split_seed")),
             "invalid segment source settings")
    splits, counts, hashes = doc["splits"], doc["shard_counts"], doc["shard_sha256"]
    _require(isinstance(splits, dict) and set(splits) == {"train", "val", "test"}
             and splits["test"] == [], "invalid segment splits")
    train_names(splits["train"], doc["bounds"])
    val = splits["val"]
    _split_names(val, "val")
    _require(isinstance(counts, dict) and isinstance(hashes, dict)
             and counts.keys() == hashes.keys() == set(splits["train"] + val), "shard inventory mismatch")
    _require(all(type(rows) is int and rows > 0 for rows in counts.values()), "invalid shard counts")
    _require(all(_valid_sha(digest) for digest in hashes.values()), "invalid shard SHA256")
    return [(name, hashes[name], counts[name]) for name in val]


def _check_final(after, new, old):
    source = old["source"]
    _require(type(new.get("version")) is int and new["version"] == 1
             and "kind" not in new and "format" not in new, "not a canonical prepared v1 manifest")
    _require(after == (Path(source["final"]) / "manifest.json").resolve(strict=True),
             "wrong final manifest path")
    fields = (("max_games", "max_games"), ("games_seen", "max_games"),
              ("per_game", "per_game"), ("seed", "split_seed"))
    _require(all(type(new.get(key)) is int and new[key] == source[source_key]
                 for key, source_key in fields), "incomplete final dataset or different preparation settings")

    first, stop = old["bounds"]
    splits = new["splits"]
    _require(isinstance(splits, dict) and set(splits) == {"train", "val", "test"}, "invalid final splits")
    train_names(splits["train"], (0, stop))
    _split_names(splits["val"], "val")
    _split_names(splits["test"], "test")
    for split, names in splits.items():
        physical = list(after.parent.glob(f"{split}-*.npz"))
        _require(all(shard.is_file() for shard in physical)
                 and {shard.name for shard in physical} == set(names),
                 f"physical {split} shards differ from final manifest")
    _require(splits["train"][first:stop] == old["splits"]["train"], "wrong final training tail")
    old_val = old["splits"]["val"]
    _require(splits["val"][:len(old_val)] == old_val, "wrong final validation prefix")
    counts = new["shard_counts"]
    _require(isinstance(counts, dict)
             and all(type(counts.get(name)) is int and counts[name] == rows
                     for name, rows in old["shard_counts"].items()), "final shard row counts differ")


def _cursor_matches(cursor, expected):
    return (isinstance(cursor, dict) and all(type(value) is int for value in cursor.values())
            and cursor == expected)


def _read_receipt(path, *, sync=False):
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return None
    _require(stat.S_ISREG(mode), f"not a regular receipt file: {path}")
    with path.open("rb") as stream:
        receipt = json.load(stream, object_pairs_hook=_json_object)
        _require(isinstance(receipt, dict), f"invalid receipt: {path}")
        if sync:
            os.fsync(stream.fileno())
    return receipt


def _entry_step(entry, old_sha, start, end):
    _require(isinstance(entry, dict)
             and set(entry) == {"old_sha256", "new_sha256", "old_cursor", "new_cursor", "step"},
             "invalid segment entry receipt")
    _require(_valid_sha(entry["old_sha256"]) and entry["old_sha256"].lower() != old_sha
             and entry["new_sha256"] == old_sha and _cursor_matches(entry["old_cursor"], end)
             and _cursor_matches(entry["new_cursor"], start), "wrong segment entry receipt")
    step = entry["step"]
    _require(type(step) is int and step > 0, "invalid segment entry step")
    return step


def _publish_receipt(sidecar, receipt):
    with NamedTemporaryFile(dir=sidecar.parent) as staged:
        staged.write((json.dumps(receipt, sort_keys=True) + "\n").encode("utf-8"))
        staged.flush()
        os.fsync(staged.fileno())
        try:
            os.link(staged.name, sidecar)
        except FileExistsError:
            pass
    _require(_same_json(_read_receipt(sidecar, sync=True), receipt), "conflicting handoff receipt")
    directory = os.open(sidecar.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def move_checkpoint(path, old_manifest_path, new_manifest_path, *, final=False, expected_start_step=None):
    """Caller holds the trainer/receipt lock and authenticates the source and physical shards.

    Supply expected_start_step only from independently verified contiguous manifest
    hashes, source identities and bounds. For a manual entry, authenticate both
    manifests, the pinned predecessor checkpoint and the immutable manual start receipt.
    """
    _require(type(final) is bool, "final must be a bool")
    path = Path(path).resolve(strict=True)
    before, old, old_sha = _manifest(old_manifest_path)
    after, new, new_sha = _manifest(new_manifest_path)
    val = _segment(old)
    first, stop = old["bounds"]
    if final:
        _check_final(after, new, old)
    else:
        _require(_segment(new) == val and new["bounds"][0] == stop,
                 "changed validation set or discontinuous bounds")
        _require(_same_json(new["source"], old["source"]), "source changed")

    state, _ = _load(path, "bc")
    batch = state["settings"]["batch_size"]
    _require(type(batch) is int and batch > 0, "invalid checkpoint batch size")
    slots = state["optimizer"]["state"]
    _require(isinstance(slots, dict) and len(slots) > 0, "missing optimizer state")
    _require(state["rng"] is not None and len(state["rng"]) > 0, "missing RNG state")
    data, step = state["dataset"], state["step"]
    _require(Path(data["manifest"]).resolve(strict=True) == before and data["sha256"] == old_sha,
             "checkpoint dataset mismatch")
    start = dict(epoch=0, shard=0, offset=0)
    end = dict(epoch=1, shard=0, offset=0)
    _require(_cursor_matches(state["cursor"], end), "not at epoch end")

    if expected_start_step is not None:
        _require(type(expected_start_step) is int
                 and (expected_start_step == 0 if first == 0 else expected_start_step > 0),
                 "invalid authenticated segment origin")
    base = 0 if first == 0 else expected_start_step
    entry = _read_receipt(path.with_name(f"{path.name}.to-{old_sha}.json"))
    if entry is not None:
        recorded = _entry_step(entry, old_sha, start, end)
        _require(base is None or recorded == base, "entry receipt conflicts with segment origin")
        base = recorded
    _require(base is not None, "missing durable entry receipt or authenticated segment origin")
    embedded = state.get("handoff")
    if embedded is not None:
        _require(_entry_step(embedded, old_sha, start, end) == base
                 and (entry is None or _same_json(embedded, entry)), "conflicting checkpoint handoff")

    updates = sum(1 + (old["shard_counts"][name] - 1) // batch for name in old["splits"]["train"])
    _require(type(step) is int and step == base + updates, "incorrect segment end step")
    backup = path.with_name(f"before-{step}-{old_sha[:16]}.pt")
    _require(backup != path, "cannot move a rollback checkpoint")
    try:
        os.link(path, backup)
    except FileExistsError:
        _require(not backup.is_symlink() and backup.samefile(path), "conflicting rollback checkpoint")
    with backup.open("rb") as rollback:
        os.fsync(rollback.fileno())

    cursor = end if final else start
    receipt = dict(old_sha256=old_sha, new_sha256=new_sha, old_cursor=end, new_cursor=cursor, step=step)
    _publish_receipt(path.with_name(f"{path.name}.to-{new_sha}.json"), receipt)
    state = {**state, "dataset": {**data, "manifest": str(after), "sha256": new_sha},
             "cursor": cursor, "handoff": receipt}
    atomic_save(path, state)
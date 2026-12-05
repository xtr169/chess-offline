"""ops/autodl-2026-10/kd4_label_funnel.py — read-only, IN-SAMPLE KD4 diagnostic."""

import hashlib
import json
import re
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from offchess.encoding import action_id
from offchess.kd4_train import make_targets
from offchess.reanalysis import board_at


_CACHE_SHA = "ba24f02ab9a405f86b4186a35f5c8ec048e47ac47f382df7e79b6589ad7f7930"
_DATA_SHA = "04b54cc17951ebac79b5486feab63206dfdc869e9bebbcc1ca3bc0e2ae848c45"
_STAGES = ("label", "student", "control")
_BATCH = 64


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _path(base, name):
    relative = Path(name)
    _require(not relative.is_absolute() and ".." not in relative.parts, f"unsafe path: {name}")
    path = (base / relative).resolve()
    path.relative_to(base)
    return path


def _manifest(base, name, pin, formal):
    contents = _path(base, name).read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    _require(not formal or digest == pin, f"{name}: SHA-256 mismatch")
    return json.loads(contents), digest


@contextmanager
def _archive(base, entry):
    path = _path(base, entry["file"])
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        _require(digest.hexdigest() == entry["sha256"], f"{path.name}: SHA-256 mismatch")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            yield archive


def _train_files(node, marked=False):
    """For unpinned caches, require TRAIN provenance before opening a source shard."""
    if isinstance(node, dict):
        split = node.get("split")
        if isinstance(split, str):
            if split.casefold() != "train":
                return
            marked = True
        for key in ("splits", "shards", "parts", "files", "file", "train", "train_shards"):
            if key in node:
                yield from _train_files(node[key], marked or key in ("train", "train_shards"))
    elif isinstance(node, list):
        for item in node:
            yield from _train_files(item, marked)
    elif isinstance(node, str):
        tokens = set(re.split("[^a-z]+", node.casefold()))
        if (marked or "train" in tokens) and not tokens.intersection(
            {"test", "heldout", "holdout", "val", "valid", "validation"}
        ):
            yield node


def _changed(archive, size, used, seen):
    def column(key, dtype=None, tail=()):
        values = archive[key]
        shape_ok = values.ndim > 0 and len(values) == size
        type_ok = values.dtype.kind in "iu" if dtype is None else values.dtype == dtype
        _require(shape_ok and (tail is None or values.shape[1:] == tail) and type_ok,
                 f"invalid cache column {key}: {values.shape}, {values.dtype}")
        return values

    shard = column("source_shard" if "source_shard" in archive.files else "shard")
    row = column("source_row")
    for index in np.unique(shard):
        rows = row[shard == index]
        _require(index in used and 0 <= int(rows.min()),
                 f"source outside used TRAIN shard bounds: {index}")
        bucket = seen[int(index)]
        expected = len(bucket) + len(rows)
        bucket.update(rows.tolist())
        _require(len(bucket) == expected and len(bucket) <= used[index]["n"], f"duplicate source row in shard {index}")

    raw, choice = column("raw"), column("choice")
    keep = np.flatnonzero(raw != choice)
    if not keep.size:
        return None
    data = dict(raw=raw[keep], choice=choice[keep], shard=shard[keep], row=row[keep])
    for key, dtype, tail in (
        ("s", np.uint8, (64,)), ("m", np.float32, (15,)), ("legal", np.int16, (256,)),
        ("a", None, ()), ("prior", np.float32, None), ("gate", np.float32, None),
    ):
        data[key] = column(key, dtype, tail)[keep]
    for key in ("m", "prior", "gate"):
        _require(np.isfinite(data[key]).all(), f"nonfinite changed-row input: {key}")

    legal = data["legal"]
    ordered = np.sort(legal, axis=1)
    _require((legal >= -1).all() and not np.any(
        (ordered[:, 1:] >= 0) & (ordered[:, 1:] == ordered[:, :-1])
    ), "invalid padding or duplicate legal action")
    for key in ("a", "raw", "choice"):
        ids = data[key]
        _require((ids >= 0).all() and ((legal == ids[:, None]).sum(1) == 1).all(),
                 f"{key} is not a unique legal action")
    return data


def _scores(student, data, batch, device, cuda_amp):
    legal, human, prior, raw, choice, gate = (
        torch.from_numpy(data[key][batch]).to(device=device) for key in ("legal", "a", "prior", "raw", "choice", "gate")
    )
    legal = legal.long()
    with torch.autocast(device.type, enabled=False):
        control, label = make_targets(legal, human.long(), prior, raw.long(), choice.long(), gate)

    padded = np.minimum(batch.start + np.arange(_BATCH), batch.stop - 1)
    squares = torch.from_numpy(data["s"][padded]).to(device=device, dtype=torch.long)
    meta = torch.from_numpy(data["m"][padded]).to(device=device, dtype=torch.float32)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda_amp):
        heads = student(squares, meta)
    policy = next((heads[key] for key in ("policy_logits", "policy", "logits", "pi", "p")
                   if key in heads), None)
    _require(torch.is_tensor(policy) and policy.ndim == 2 and policy.shape[0] == _BATCH,
             "expected a global ChessNet policy head with physical batch 64")

    indices = legal.clamp_min(0)
    largest = int(data["legal"][batch].max())

    def slots(values, target=False):
        _require(values.ndim == 2 and values.shape[0] == len(legal), "invalid score shape")
        values = values.float()
        if not (target and values.shape == legal.shape):
            _require(values.shape[1] > largest, "action outside global head")
            values = values.gather(1, indices.to(values.device))
        return values.cpu().numpy()

    return np.stack((slots(label, True), slots(policy[:len(legal)]), slots(control, True)))


def _record(scores, data, batch, offset, ranks, categories, pending):
    legal, choice = data["legal"][batch], data["choice"][batch]
    valid = legal >= 0
    _require(np.isfinite(scores[:, valid]).all(), "nonfinite legal target or student score")
    scores[:, ~valid] = -np.inf
    choice_slot = (legal == choice[:, None]).argmax(1)
    own = scores[:, np.arange(len(choice)), choice_slot][:, :, None]
    equal = scores == own
    lower_rank = 1 + (scores > own).sum(2)
    ranks[:, offset:offset + len(choice)] = lower_rank
    top, shared = lower_rank == 1, equal.sum(2) > 1
    for column, mask in enumerate((top & ~shared, top & shared, ~top)):
        categories[:, column] += mask.sum(1)

    needed = top & shared
    needed[0] = shared[0]  # A submaximum tie can affect the exact label rank.
    for local in np.flatnonzero(needed.any(0)):
        source = batch.start + local
        groups = [(stage, legal[local, equal[stage, local]])
                  for stage in np.flatnonzero(needed[:, local])]
        pending[int(data["shard"][source])].append(
            (int(data["row"][source]), offset + local, int(choice[local]), groups)
        )


def _resolve(data_dir, entry, jobs, ranks):
    with _archive(data_dir, entry) as archive:
        fields = {key: archive[key] for key in ("root", "prefix")}
    length=len(fields['root']); _require(length == len(fields['prefix']) and length >= entry['n'], 'invalid physical source shard size')
    for row, position, teacher, groups in jobs:
        _require(0 <= row < length, 'tie row outside physical shard')
        values = (fields[key][row] for key in ('root','prefix'))
        board=board_at(*(value.decode() if isinstance(value,bytes) else str(value) for value in values))
        moves = list(board.legal_moves)
        names = {int(action_id(board, move)): move.uci() for move in moves}
        _require(len(names) == len(moves) and teacher in names, "invalid native action mapping")
        for stage, candidates in groups:
            _require(all(int(candidate) in names for candidate in candidates),
                     f"illegal tied candidate in {entry['file']} row {row}")
            ranks[stage, position] += sum(names[int(candidate)] < names[teacher]
                                          for candidate in candidates)


@torch.inference_mode()
def diagnose(student, cache_dir, data_dir, output, *, device='cuda:0', amp=True, formal=True) -> dict:
    """Score changed TRAIN-cache rows without moving or changing the supplied frozen model."""
    cache_dir, data_dir = Path(cache_dir).resolve(), Path(data_dir).resolve()
    output, device = Path(output), torch.device(device)
    if output.exists():
        raise FileExistsError(output)
    _require(not any(module.training for module in student.modules()) and
             not any(param.requires_grad for param in student.parameters()), "student must be frozen/eval")
    cuda_amp = bool(amp and device.type == "cuda")
    cache, cache_sha = _manifest(cache_dir, "cache.json", _CACHE_SHA, formal)
    original, data_sha = _manifest(data_dir, "manifest.json", _DATA_SHA, formal)
    parts, sources = cache["parts"], cache["used_shards"]
    used = {entry["index"]: entry for entry in sources}
    _require(len(used) == len(sources) == len({entry["file"] for entry in sources})
             and all(type(index) is int and index >= 0 for index in used), "invalid used_shards")
    _require(all(type(entry["n"]) is int and entry["n"] >= 0 for entry in parts + sources),
             "invalid manifest length")
    total = sum(entry["n"] for entry in parts)
    _require(total == cache["count"] and (not formal or total == 200_000), "cache count mismatch")

    seen, pending = defaultdict(set), defaultdict(list)
    ranks = np.empty((len(_STAGES), total), dtype=np.int16)
    categories = np.zeros((len(_STAGES), 3), dtype=np.int64)
    changed = 0
    for entry in parts:
        with _archive(cache_dir, entry) as archive:
            data = _changed(archive, entry["n"], used, seen)
        if data is None:
            continue
        size = len(data["choice"])
        for start in range(0, size, _BATCH):
            batch = slice(start, min(start + _BATCH, size))
            scores = _scores(student, data, batch, device, cuda_amp)
            _record(scores, data, batch, changed, ranks, categories, pending)
            changed += batch.stop - batch.start
        del data
    _require(sum(map(len, seen.values())) == total and (not formal or changed == 100_516),
             "source coverage or teacher-changed count mismatch")

    train = original['splits']['train']
    for index, entry in used.items():
        _require(0<=index<len(train) and train[index]==entry['file'] and original['shard_sha256'][entry['file']]==entry['sha256'] and len(seen[index])==entry['n'], 'original TRAIN membership, SHA or consumption mismatch')
    for index, jobs in pending.items():
        _resolve(data_dir, used[index], jobs, ranks)

    ranks = ranks[:, :changed]
    first = ranks == 1
    stages = {}
    for name, counts, winners in zip(_STAGES, categories, first):
        unique, tied, below = map(int, counts)
        wins = int(winners.sum())
        _require(unique + tied + below == changed and unique <= wins <= unique + tied,
                 f"inconsistent {name} counts")
        stages[name] = dict(unique_max=unique, tied_max=tied, not_max=below,
                            tied_max_won=wins - unique, first=wins)

    label, student_first = first[:2]
    both = int((label & student_first).sum())
    label_only = int((label & ~student_first).sum())
    student_only = int((~label & student_first).sum())
    neither = int((~label & ~student_first).sum())
    histogram = {str(int(rank)): int(freq)
                 for rank, freq in zip(*np.unique(ranks[0], return_counts=True))}
    _require(both + label_only + student_only + neither == changed
             and both + label_only == stages["label"]["first"]
             and both + student_only == stages["student"]["first"]
             and sum(histogram.values()) == changed
             and histogram.get("1", 0) == stages["label"]["first"], "inconsistent funnel or ranks")

    result = dict(
        scope="IN-SAMPLE", formal=bool(formal), cache_manifest_sha256=cache_sha,
        data_manifest_sha256=data_sha, cache_rows=total, teacher_unchanged=total - changed,
        teacher_changed=changed, denominator="All raw != choice TRAIN rows for every stage and funnel cell",
        scoring="Label/control: make_targets. Student: frozen root logits over all legal moves; no search.",
        ordering="Descending score, then ascending native UCI; label ranks are one-based.",
        device=str(device), physical_batch=_BATCH, cuda_bf16_autocast=cuda_amp,
        teacher_choice=stages, label_rank_histogram=histogram,
        funnel=dict(both_first=both, label_first_but_not_student=label_only,
                    student_first_but_not_label=student_only, neither=neither),
        source_shards_opened=len(pending), boards_reconstructed=sum(map(len, pending.values())),
    )
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with output.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    return result

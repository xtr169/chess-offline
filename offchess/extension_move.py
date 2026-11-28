"""Offline, POSIX-only BC checkpoint handoff.

The caller holds exclusive locks on the checkpoint, sidecars and dataset views,
and independently verifies shard provenance, the training ranges and the old
chain. No training range or production boundary is inferred here.

A candidate is verified before its inode is published. The receipt is published
last, without replacement. Readers accepting a transition must honor the locks
and require the receipt. A crash can leave a verified new checkpoint without a
receipt; that state is deliberately not certified on retry. The rollback link
is never consumed, overwritten or chmodded.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import shutil
import stat
import struct
import tempfile
from collections import OrderedDict
from contextlib import closing, contextmanager
from copy import copy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from . import train
from .batches import BC_FIELDS, EVAL_FIELDS, Cursor, Shards


_END = {"epoch": 1, "shard": 0, "offset": 0}
_START = {"epoch": 0, "shard": 0, "offset": 0}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_IO_CHUNK = 4 * 1024 * 1024


class BoundaryMismatch(ValueError):
    """The checkpoint's actual step is not the caller's boundary."""


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _mapping(value, label, required=()):
    _need(isinstance(value, dict), f"{label} must be a dictionary")
    missing = set(required).difference(value)
    _need(not missing, f"{label} is missing keys: {sorted(missing)}")
    return value


def _integer(value, label, minimum=0):
    _need(type(value) is int and value >= minimum,
          f"{label} must be an integer >= {minimum}")
    return value


def _number(value, label):
    _need(type(value) in (int, float) and math.isfinite(value),
          f"{label} must be a finite number")
    return value


def _sha(value, label):
    _need(type(value) is str and _SHA256.fullmatch(value) is not None,
          f"{label} must be a full lowercase SHA-256 digest")
    return value


def _dense_cpu(value):
    return (isinstance(value, torch.Tensor) and value.device.type == "cpu"
            and value.layout == torch.strided and not value.is_quantized)


def _tensor_bytes(value):
    flat = value.detach().resolve_conj().resolve_neg().reshape(-1)
    if flat.stride(0) != 1:
        flat = flat.clone(memory_format=torch.contiguous_format)
    return flat.view(torch.uint8)


def eq_state(a, b):
    """Exact equality for CPU checkpoint trees, including float bits and metadata."""
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        if not (_dense_cpu(a) and _dense_cpu(b)):
            return False
        if (a.dtype != b.dtype or a.shape != b.shape or a.stride() != b.stride()
                or a.storage_offset() != b.storage_offset()
                or a.requires_grad != b.requires_grad or a.is_conj() != b.is_conj()
                or a.is_neg() != b.is_neg()):
            return False
        return ((not a.numel() or torch.equal(_tensor_bytes(a), _tensor_bytes(b)))
                and eq_state(vars(a), vars(b)))
    if isinstance(a, dict):
        if len(a) != len(b):
            return False
        if isinstance(a, OrderedDict) and not eq_state(tuple(a), tuple(b)):
            return False
        right_keys = {(type(key), key): key for key in b}
        for key, value in a.items():
            typed = (type(key), key)
            if typed not in right_keys:
                return False
            other = right_keys[typed]
            if not eq_state(key, other) or not eq_state(value, b[other]):
                return False
        return not hasattr(a, "__dict__") or eq_state(vars(a), vars(b))
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(eq_state(left, right) for left, right in zip(a, b))
    if isinstance(a, (np.ndarray, np.generic)):
        return (a.shape == b.shape and a.dtype == b.dtype and not a.dtype.hasobject
                and a.tobytes() == b.tobytes())
    if type(a) is float:
        return struct.pack("!d", a) == struct.pack("!d", b)
    if type(a) is complex:
        return eq_state(a.real, b.real) and eq_state(a.imag, b.imag)
    if a is None or isinstance(a, (bool, int, str, bytes, bytearray, torch.dtype, torch.device)):
        return a == b
    return False


def _leaf(path):
    path = Path(path)
    _need(path.name not in ("", ".", ".."), f"Expected an explicit filename: {path}")
    return path.parent.resolve(strict=True) / path.name


def _stat_tag(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _tag(path):
    info = path.lstat()
    _need(stat.S_ISREG(info.st_mode), f"Expected a regular, non-symlink file: {path}")
    return _stat_tag(info)


def _untouched_tag(path):
    info = path.lstat()
    return _stat_tag(info) + (info.st_ctime_ns, info.st_mode, info.st_nlink)


def _present(path):
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _inode_is(path, tag):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return (info.st_dev, info.st_ino) == tag[:2]


def _still(path, tag):
    if _tag(path) != tag:
        raise RuntimeError(f"File changed during the operation: {path}")


@contextmanager
def _reader(path, tag):
    _still(path, tag)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if _stat_tag(os.fstat(stream.fileno())) != tag:
            raise RuntimeError(f"Opened a different file: {path}")
        yield stream
        if _stat_tag(os.fstat(stream.fileno())) != tag:
            raise RuntimeError(f"File changed while open: {path}")
    _still(path, tag)


def _stream_digest(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(_IO_CHUNK), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _digest(path, tag):
    with _reader(path, tag) as stream:
        return _stream_digest(stream)


def _sync_dir(directory):
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode("utf-8")


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        _need(key not in result, f"Duplicate manifest JSON key: {key!r}")
        result[key] = value
    return result


@dataclass(frozen=True)
class _Manifest:
    path: Path
    sha: str
    tag: tuple
    validation: tuple

    def identity(self):
        return {"manifest": str(self.path), "sha256": self.sha}


def _manifest(path, expected):
    path = _leaf(path)
    _need(path.name == "manifest.json", f"Not a Shards manifest path: {path}")
    tag = _tag(path)
    with _reader(path, tag) as stream:
        raw = stream.read()
    _need(hashlib.sha256(raw).hexdigest() == expected, f"Manifest SHA-256 mismatch: {path}")
    doc = _mapping(json.loads(raw, object_pairs_hook=_unique_keys), str(path),
                   ("splits", "shard_sha256", "shard_counts"))
    splits = _mapping(doc["splits"], "splits", ("train", "val"))
    _need(splits.get("test", []) == [], f"Expected no test shards: {path}")
    digests = _mapping(doc["shard_sha256"], "shard_sha256")
    counts = _mapping(doc["shard_counts"], "shard_counts")
    seen = set()
    validation = []
    for split in ("train", "val"):
        names = splits[split]
        _need(isinstance(names, list) and names, f"Expected a nonempty {split} list: {path}")
        for name in names:
            _need(type(name) is str, f"Invalid {split} shard name: {name!r}")
            relative = Path(name)
            _need(not relative.is_absolute() and ".." not in relative.parts
                  and relative.suffix == ".npz" and relative not in seen,
                  f"Unsafe or repeated shard name in {path}: {name!r}")
            seen.add(relative)
            if split == "val":
                validation.append((name, _sha(digests.get(name), f"{path}:{name}:sha256"),
                                   _integer(counts.get(name), f"{path}:{name}:rows", 1)))
    return _Manifest(path, expected, tag, tuple(validation))


def _physical_validation(old, new):
    measured = {}
    for manifest in (old, new):
        root = manifest.path.parent
        for name, expected_hash, expected_rows in manifest.validation:
            path = (root / name).resolve(strict=True)
            _need(root in path.parents and path.suffix == ".npz", f"Invalid val shard: {path}")
            tag = _tag(path)
            if tag not in measured:
                with _reader(path, tag) as stream:
                    digest = _stream_digest(stream)
                    _need(digest == expected_hash, f"Physical val hash mismatch: {path}")
                    stream.seek(0)
                    with np.load(stream, allow_pickle=False) as archive:
                        actions = archive["a"]
                        _need(actions.ndim == 1 and actions.dtype.kind in "iu",
                              f"Invalid val action column: {path}")
                        measured[tag] = (digest, len(actions))
            _need(measured[tag] == (expected_hash, expected_rows),
                  f"Physical val identity or row count mismatch: {path}")


@dataclass(frozen=True)
class _Move:
    path: Path
    old: _Manifest
    new: _Manifest
    boundary: int

    def identity(self):
        return {"protocol": "offchess.bc-cross.v1", "checkpoint": str(self.path),
                "old_dataset": self.old.identity(), "new_dataset": self.new.identity(),
                "step": self.boundary, "old_cursor": dict(_END), "new_cursor": dict(_START)}

    def sidecars(self):
        key = hashlib.sha256(_canonical(self.identity())).hexdigest()
        stem = f"{self.path.name}.cross-{key}"
        return self.path.with_name(stem + ".bak"), self.path.with_name(stem + ".json")


def _plan(path, old_manifest, new_manifest, boundary, old_sha, new_sha):
    _integer(boundary, "boundary", 1)
    _sha(old_sha, "old_sha")
    _sha(new_sha, "new_sha")
    _need(old_sha != new_sha, "Old and new manifest digests must be distinct")
    old = _manifest(old_manifest, old_sha)
    new = _manifest(new_manifest, new_sha)
    _need(old.path != new.path, "Old and new manifest paths must be distinct")
    _need(tuple(entry[1:] for entry in old.validation)
          == tuple(entry[1:] for entry in new.validation),
          "The ordered validation shard hashes or row counts changed")
    return _Move(_leaf(path), old, new, boundary)


def _load(path, tag):
    _still(path, tag)
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    _still(path, tag)
    _mapping(saved, str(path), ("format", "stage", "dataset", "cursor", "step", "model",
                                "model_config", "settings", "optimizer", "rng", "schedule",
                                "parents", "runtime"))
    _need(eq_state(saved["format"], train.FORMAT) and saved["stage"] == "bc",
          f"Expected the trainer's BC checkpoint format: {path}")
    return saved


def _bound_to(saved, manifest):
    dataset = _mapping(saved["dataset"], "dataset", ("manifest", "sha256"))
    return all(eq_state(dataset[key], value) for key, value in manifest.identity().items())


def _position(saved, manifest, boundary, expected_cursor):
    _need(_bound_to(saved, manifest), f"Checkpoint is not bound to {manifest.path}")
    step = _integer(saved["step"], "checkpoint step")
    if step != boundary:
        raise BoundaryMismatch(f"Expected boundary step {boundary}, found {step}")
    cursor = _mapping(saved["cursor"], "cursor")
    _need(set(cursor) == set(expected_cursor)
          and all(eq_state(cursor[key], value) for key, value in expected_cursor.items()),
          f"Expected local cursor {expected_cursor!r}, found {cursor!r}")


def _validate_rng(rng, device_type):
    _mapping(rng, "rng", ("python", "numpy", "torch", "cuda"))
    numpy_state = rng["numpy"]
    _need(isinstance(numpy_state, tuple) and len(numpy_state) == 5,
          "Malformed NumPy RNG tuple")
    name, keys, position, has_gauss, cached = numpy_state
    _need(name == "MT19937" and isinstance(keys, list) and len(keys) == 624
          and all(type(key) is int and 0 <= key <= 0xffffffff for key in keys)
          and any(keys), "Invalid NumPy MT19937 state")
    _need(type(position) is int and 0 <= position <= 624
          and type(has_gauss) is int and has_gauss in (0, 1), "Invalid NumPy RNG cursor")
    _number(cached, "NumPy RNG Gaussian cache")
    for backend in ("torch", "cuda"):
        blob = rng[backend]
        if backend == "cuda" and device_type == "cpu":
            _need(blob is None, "A CPU run should not have a CUDA RNG state")
        else:
            _need(_dense_cpu(blob) and blob.dtype == torch.uint8
                  and blob.ndim == 1 and blob.numel() > 0,
                  f"Invalid serialized {backend} RNG state")
    try:
        random.Random(0).setstate(rng["python"])
        np.random.RandomState(0).set_state(
            (name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
        torch.Generator(device="cpu").set_state(rng["torch"])
    except (ValueError, TypeError, IndexError, OverflowError, RuntimeError) as error:
        raise ValueError("Checkpoint RNG state cannot be restored on CPU") from error


def _finite_tensor(value, label, *, nonnegative=False):
    _need(_dense_cpu(value), f"{label} is not a dense CPU tensor")
    if not (value.is_floating_point() or value.is_complex()):
        return
    flat = value.detach().reshape(-1)
    for chunk in flat.split(1 << 20):
        _need(bool(torch.isfinite(chunk).all()), f"Nonfinite value in {label}")
        if nonnegative:
            real = torch.view_as_real(chunk) if chunk.is_complex() else chunk
            _need(bool((real >= 0).all()), f"Negative second moment in {label}")


def _model_schema(config):
    _mapping(config, "model_config")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"), torch.no_grad():
        net = train._network(config, None, torch.device("cpu"))
        schema = {name: (value.shape, value.dtype) for name, value in net.state_dict().items()}
        parameters = tuple(name for name, parameter in net.named_parameters())
    return schema, parameters


def _adam_step(value, limit, label):
    if isinstance(value, torch.Tensor):
        _need(_dense_cpu(value) and value.ndim == 0, f"{label} must be a scalar")
        value = value.item()
    value = _number(value, label)
    _need(1 <= value <= limit and value == int(value), f"Invalid {label}: {value}")
    return int(value)


def _validate_optimizer(saved, parameters):
    optimizer = _mapping(saved["optimizer"], "optimizer", ("param_groups", "state"))
    groups = optimizer["param_groups"]
    _need(isinstance(groups, list) and len(groups) == 1,
          "Expected the BC trainer's single AdamW parameter group")
    group = _mapping(groups[0], "AdamW group",
                     ("params", "lr", "weight_decay", "betas", "eps", "amsgrad"))
    ids = group["params"]
    _need(isinstance(ids, list) and all(type(key) is int for key in ids)
          and ids == list(range(len(parameters))), "AdamW parameter registration mismatch")
    if "param_names" in group:
        _need(tuple(group["param_names"]) == parameters, "AdamW parameter names mismatch")
    for key in ("lr", "weight_decay"):
        _need(_number(group[key], f"AdamW {key}") == saved["settings"][key],
              f"AdamW {key} disagrees with settings")
    betas = group["betas"]
    _need(isinstance(betas, (tuple, list)) and len(betas) == 2
          and all(0 <= _number(beta, "AdamW beta") < 1 for beta in betas),
          "Invalid AdamW betas")
    _need(_number(group["eps"], "AdamW eps") > 0, "Invalid AdamW eps")
    _need(type(group["amsgrad"]) is bool, "Invalid AdamW amsgrad setting")
    if "decoupled_weight_decay" in group:
        _need(group["decoupled_weight_decay"] is True, "Expected decoupled AdamW decay")

    states = _mapping(optimizer["state"], "AdamW state")
    _need(bool(states), "No updated AdamW slots at a positive boundary")
    for key, slot in states.items():
        _need(type(key) is int and 0 <= key < len(parameters), f"Unknown AdamW slot: {key!r}")
        name = parameters[key]
        weight = saved["model"][name]
        _mapping(slot, f"AdamW slot {name}", ("step", "exp_avg", "exp_avg_sq"))
        _adam_step(slot["step"], saved["step"], f"AdamW step for {name}")
        moments = ["exp_avg", "exp_avg_sq"]
        if group["amsgrad"] or "max_exp_avg_sq" in slot:
            moments.append("max_exp_avg_sq")
        for field in moments:
            moment = slot.get(field)
            _need(_dense_cpu(moment) and moment.shape == weight.shape
                  and moment.dtype == weight.dtype, f"Malformed AdamW {name}:{field}")
            _finite_tensor(moment, f"AdamW {name}:{field}", nonnegative=field != "exp_avg")


def _validate_source(saved):
    settings = _mapping(saved["settings"], "settings", ("lr", "weight_decay", "batch_size", "seed"))
    _integer(settings["batch_size"], "batch_size", 1)
    _need(_integer(settings["seed"], "seed") <= 0xffffffff, "Seed is outside NumPy seed range")
    _need(_number(settings["lr"], "settings.lr") > 0, "Learning rate must be positive")
    _need(_number(settings["weight_decay"], "settings.weight_decay") >= 0, "Negative weight decay")
    for key, value in settings.items():
        if type(value) is float:
            _number(value, f"settings.{key}")
    schedule = _mapping(saved["schedule"], "schedule",
                        ("steps", "eval_steps", "eval_every", "save_every", "log_every"))
    _integer(schedule["steps"], "schedule.steps", saved["step"])
    for key in ("eval_steps", "eval_every", "save_every", "log_every"):
        if schedule[key] is not None:
            _integer(schedule[key], f"schedule.{key}")
    _mapping(saved["parents"], "parents")
    runtime = _mapping(saved["runtime"], "runtime", ("device", "amp", "threads", "torch_version"))
    _need(type(runtime["device"]) is str, "Missing runtime device name")
    device_type = torch.device(runtime["device"]).type
    _need(device_type in ("cpu", "cuda") and runtime["amp"] in ("off", "bf16")
          and (device_type == "cuda" or runtime["amp"] == "off"), "Invalid recorded device/AMP")
    _need(type(runtime["torch_version"]) is str and runtime["torch_version"],
          "Invalid runtime torch_version")
    if runtime["threads"] is not None:
        _integer(runtime["threads"], "runtime.threads")
    _validate_rng(saved["rng"], device_type)

    model = _mapping(saved["model"], "model")
    schema, parameters = _model_schema(saved["model_config"])
    _need(parameters and model.keys() == schema.keys(), "Model names disagree with model_config")
    for name, (shape, dtype) in schema.items():
        weight = model[name]
        _need(_dense_cpu(weight) and weight.shape == shape and weight.dtype == dtype,
              f"Model tensor disagrees with model_config: {name}")
        _finite_tensor(weight, f"model.{name}")
    _validate_optimizer(saved, parameters)


def _retarget(saved, manifest, cursor):
    result = copy(saved)
    result["dataset"] = copy(saved["dataset"])
    result["dataset"].update(manifest.identity())
    result["cursor"] = copy(saved["cursor"])
    result["cursor"].update(cursor)
    return result


def _prove_move(source, destination, move):
    _position(source, move.old, move.boundary, _END)
    _position(destination, move.new, move.boundary, _START)
    normalized = _retarget(destination, move.old, _END)
    _need(eq_state(source, normalized),
          "Checkpoint state differs outside dataset.manifest, dataset.sha256 or the local cursor")


def _record(move, backup_tag, source_hash, destination_hash):
    backup, receipt = move.sidecars()
    return {**move.identity(), "backup": backup.name, "receipt": receipt.name,
            "source_device": backup_tag[0], "source_inode": backup_tag[1],
            "source_sha256": source_hash, "checkpoint_sha256": destination_hash,
            "preserved": True}


def _check_record(path, expected):
    content = _canonical(expected)
    with _reader(path, _tag(path)) as stream:
        _need(not (os.fstat(stream.fileno()).st_mode & 0o222), f"Writable receipt: {path}")
        _need(stream.read(len(content) + 1) == content, f"Conflicting transition receipt: {path}")


def _check_manifests(move):
    for manifest in (move.old, move.new):
        _need(_digest(manifest.path, manifest.tag) == manifest.sha,
              f"Manifest changed during migration: {manifest.path}")


def _link_backup(path, backup, source_tag):
    _still(path, source_tag)
    try:
        os.link(path, backup, follow_symlinks=False)
    except FileExistsError:
        if not _inode_is(backup, source_tag):
            raise FileExistsError(f"Rollback name belongs to a different inode: {backup}") from None
    _still(path, source_tag)
    with _reader(backup, source_tag) as stream:
        os.fsync(stream.fileno())
    _sync_dir(path.parent)


def _recover(move, live, live_tag):
    backup, receipt = move.sidecars()
    if not (_present(backup) and _present(receipt)):
        raise ValueError("New checkpoint without its exact backup and receipt; refusing recovery")
    backup_tag = _tag(backup)
    _need(backup_tag[:2] != live_tag[:2], "Rollback aliases the migrated live file")
    expected = _record(move, backup_tag, _digest(backup, backup_tag), _digest(move.path, live_tag))
    _check_record(receipt, expected)
    source = _load(backup, backup_tag)
    _position(source, move.old, move.boundary, _END)
    _validate_source(source)
    _prove_move(source, live, move)
    _check_manifests(move)
    _still(backup, backup_tag)
    _still(move.path, live_tag)
    _sync_dir(move.path.parent)
    return expected


def _publish(move, source, source_tag):
    path = move.path
    backup, receipt = move.sidecars()
    if _present(receipt):
        raise FileExistsError(f"Old checkpoint has an existing transition receipt: {receipt}")
    _validate_source(source)
    source_hash = _digest(path, source_tag)
    _link_backup(path, backup, source_tag)

    payload = _retarget(source, move.new, _START)
    _prove_move(source, payload, move)
    with tempfile.TemporaryDirectory(prefix=".bc-cross-", dir=path.parent) as directory:
        private = Path(directory)
        candidate = private / "next.pt"
        undo = private / "rollback"
        draft = private / "receipt"
        os.link(backup, undo, follow_symlinks=False)
        _still(undo, source_tag)

        train.atomic_save(candidate, payload)
        _sync_dir(private)
        candidate_tag = _tag(candidate)
        _need(candidate_tag[:2] != source_tag[:2], "Candidate aliases the rollback")
        original = _load(backup, source_tag)
        _prove_move(original, _load(candidate, candidate_tag), move)
        result = _record(move, source_tag, source_hash, _digest(candidate, candidate_tag))
        with draft.open("xb") as stream:
            stream.write(_canonical(result))
            stream.flush()
            os.fchmod(stream.fileno(), 0o444)
            os.fsync(stream.fileno())
        draft_tag = _tag(draft)
        _sync_dir(private)
        _check_manifests(move)
        _still(path, source_tag)
        _still(backup, source_tag)
        if _present(receipt):
            raise FileExistsError(f"Receipt appeared before publication: {receipt}")

        try:
            os.replace(candidate, path)
            _sync_dir(path.parent)
            _sync_dir(private)
            _prove_move(original, _load(path, candidate_tag), move)
            _need(_digest(path, candidate_tag) == result["checkpoint_sha256"],
                  "Published checkpoint bytes differ from the verified candidate")
            _need(_digest(backup, source_tag) == source_hash, "Rollback bytes changed")
            _check_manifests(move)
            # Publish the already fsynced file in one non-replacing rename; do not
            # keep a link into a short-lived staging directory for the receipt.
            from .extension_data import _publish as publish_new
            publish_new(draft, receipt)
            # Reassert the seal through its final path (also works on user-space FS).
            os.chmod(receipt, 0o444, follow_symlinks=False)
            _still(receipt, draft_tag)
            _check_record(receipt, result)
            _sync_dir(path.parent)
        except BaseException:
            try:
                try:
                    if _inode_is(receipt, draft_tag):
                        receipt.unlink()
                finally:
                    if not _inode_is(path, source_tag):
                        _still(undo, source_tag)
                        os.replace(undo, path)
                    _sync_dir(path.parent)
                    _still(path, source_tag)
            except BaseException as rollback_error:
                raise RuntimeError(
                    f"Could not establish durable rollback; keep locks held and inspect {backup}"
                ) from rollback_error
            raise
    return result


def migrate(path: Path, old_manifest: Path, new_manifest: Path, *,
            boundary: int, old_sha: str, new_sha: str) -> dict:
    """Move one locked end-of-segment BC checkpoint, or verify its existing receipt."""
    move = _plan(path, old_manifest, new_manifest, boundary, old_sha, new_sha)
    live_tag = _tag(move.path)
    live = _load(move.path, live_tag)
    if _bound_to(live, move.old):
        _position(live, move.old, boundary, _END)
        _physical_validation(move.old, move.new)
        return _publish(move, live, live_tag)
    if _bound_to(live, move.new):
        _position(live, move.new, boundary, _START)
        _physical_validation(move.old, move.new)
        return _recover(move, live, live_tag)
    raise ValueError("Live checkpoint has neither the exact old nor the exact new manifest identity")


def _reject_resume(saved, view):
    try:
        train._same_data(saved, view)
    except ValueError:
        return
    raise RuntimeError("The trainer's ordinary resume guard accepted the wrong dataset digest")


def _first(iterator):
    with closing(iterator):
        try:
            return next(iterator)
        except StopIteration as error:
            raise ValueError("Expected a nonempty shard batch") from error


def _batch_rows(batch, fields):
    _need(set(batch) == set(fields), "Unexpected fields in QA batch")
    _need(all(_dense_cpu(value) and value.ndim >= 1 for value in batch.values()),
          "Expected CPU tensors with a row dimension in QA batch")
    rows = len(batch["a"])
    _need(rows > 0 and all(len(value) == rows for value in batch.values()),
          "Inconsistent QA batch row count")
    return rows


def _qa_batches(saved, old_view, new_view, move):
    settings = saved["settings"]
    size, seed = settings["batch_size"], settings["seed"]
    cursor = Cursor(**saved["cursor"])
    batch, following = _first(new_view.training(size, seed=seed, cursor=cursor,
                                                history=False, fields=BC_FIELDS))
    rows = _batch_rows(batch, BC_FIELDS)
    paths = new_view.splits["train"]
    order = np.random.default_rng([seed, cursor.epoch, 0]).permutation(len(paths))
    shard_id = int(order[cursor.shard])
    with np.load(paths[shard_id], allow_pickle=False) as archive:
        actions = archive["a"]
    count = len(actions)
    indices = np.random.default_rng([seed, cursor.epoch, shard_id + 1]).permutation(count)
    expected = torch.from_numpy(np.array(actions[indices[:size]], dtype=np.int64, copy=True))
    _need(eq_state(batch["a"], expected) and rows == min(count, size),
          "First suffix batch disagrees with the seeded rows of its physical shard")
    if rows < count:
        expected_next = Cursor(cursor.epoch, cursor.shard, rows)
    elif cursor.shard + 1 < len(paths):
        expected_next = Cursor(cursor.epoch, cursor.shard + 1, 0)
    else:
        expected_next = Cursor(cursor.epoch + 1, 0, 0)
    _need(following == expected_next, "Incorrect first suffix batch cursor")

    old_batch, old_next = _first(old_view.epoch("val", size, fields=EVAL_FIELDS))
    new_batch, new_next = _first(new_view.epoch("val", size, fields=EVAL_FIELDS))
    val_rows = _batch_rows(new_batch, EVAL_FIELDS)
    _need(val_rows == min(size, move.old.validation[0][2]) and old_next == new_next
          and eq_state(old_batch, new_batch), "Fixed validation batch or cursor differs")
    return {"first_train_shard": str(paths[shard_id]), "first_train_rows": rows,
            "first_train_next_cursor": asdict(following), "first_val_rows": val_rows,
            "validation_rows": sum(entry[2] for entry in move.old.validation)}


def preflight(work: Path, real_boundary_backup: Path, old_manifest: Path,
              new_manifest: Path, *, boundary: int, old_sha: str, new_sha: str) -> dict:
    """Exercise the real handoff on a private byte copy, leaving the QA directory for audit.

    Supply a separately named, stable boundary backup, not the live last.pt.
    The caller attests its provenance. No production checkpoint is linked or saved.
    """
    source = _leaf(real_boundary_backup)
    _need(source.name != "last.pt", "Use a frozen, explicitly named boundary backup, not last.pt")
    source_tag = _tag(source)
    untouched = _untouched_tag(source)
    source_hash = _digest(source, source_tag)
    options = {"boundary": boundary, "old_sha": old_sha, "new_sha": new_sha}
    try:
        work = Path(work)
        work.mkdir(parents=True, exist_ok=True)
        private = Path(tempfile.mkdtemp(prefix="bc-cross-qa-", dir=work.resolve(strict=True)))
        path = private / "last.pt"
        with _reader(source, source_tag) as incoming, path.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing, length=_IO_CHUNK)
            outgoing.flush()
            os.fsync(outgoing.fileno())
        _sync_dir(private)
        _sync_dir(private.parent)
        copy_tag = _tag(path)
        _need(copy_tag[:2] != source_tag[:2] and _digest(path, copy_tag) == source_hash,
              "QA input is not an independent exact byte copy")

        move = _plan(path, old_manifest, new_manifest, boundary, old_sha, new_sha)
        old_view, new_view = Shards(move.old.path.parent), Shards(move.new.path.parent)
        for view, manifest in ((old_view, move.old), (new_view, move.new)):
            _need(view.manifest_path == manifest.path and view.digest == manifest.sha,
                  "Trainer Shards opened a different manifest")
        before = _load(path, copy_tag)
        _position(before, move.old, boundary, _END)
        train._same_data(before, old_view)
        _reject_resume(before, new_view)
        wrong_digest_only = _retarget(before, move.new, _END)
        wrong_digest_only["dataset"]["sha256"] = move.old.sha
        _reject_resume(wrong_digest_only, new_view)
        del wrong_digest_only, before

        copy_untouched = _untouched_tag(path)
        entries = set(private.iterdir())
        try:
            migrate(path, old_manifest, new_manifest, **{**options, "boundary": boundary + 1})
        except BoundaryMismatch:
            pass
        else:
            raise RuntimeError("Migration accepted a wrong boundary on the private copy")
        _need(set(private.iterdir()) == entries and _untouched_tag(path) == copy_untouched
              and _digest(path, copy_tag) == source_hash,
              "Wrong-boundary migration modified the QA copy or its directory")

        result = migrate(path, old_manifest, new_manifest, **options)
        backup, receipt = move.sidecars()
        _still(backup, copy_tag)
        live_tag = _tag(path)
        _need(live_tag[:2] not in (source_tag[:2], copy_tag[:2]),
              "Migrated QA file aliases a source")
        _need(_digest(backup, copy_tag) == source_hash == result["source_sha256"]
              and _digest(path, live_tag) == result["checkpoint_sha256"],
              "QA rollback or destination hash mismatch")
        _check_record(receipt, result)
        after = _load(path, live_tag)
        _prove_move(_load(source, source_tag), after, move)
        train._same_data(after, new_view)
        batches = _qa_batches(after, old_view, new_view, move)
        slots = after["optimizer"]["state"]
        steps = [_adam_step(slot["step"], boundary, "QA AdamW step") for slot in slots.values()]
        counts = {"step": after["step"], "model_tensors": len(after["model"]),
                  "adamw_slots": len(slots), "adamw_step_min": min(steps),
                  "adamw_step_max": max(steps)}
        del after, slots

        tracked = (path, backup, receipt)
        stamps = tuple(_untouched_tag(item) for item in tracked)
        replay = migrate(path, old_manifest, new_manifest, **options)
        _need(eq_state(replay, result) and stamps == tuple(_untouched_tag(item) for item in tracked),
              "Idempotent verification rewrote QA state or returned a different receipt")
        return {"qa_dir": str(private), "source": str(source), "source_sha256": source_hash,
                "source_unchanged": True, "wrong_resume_rejected": True,
                "wrong_boundary_rejected": True, "idempotent": True,
                **counts, **batches, "receipt": result}
    finally:
        if _untouched_tag(source) != untouched or _digest(source, source_tag) != source_hash:
            raise RuntimeError(f"The real boundary backup changed during preflight: {source}")

"""One-pass, paired policy-head distillation on an ordered KD4 cache."""

import hashlib
import json
import os
import random
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import ChessNet
from .ranksearch import _read_online


_ACTIONS = 4352
_BC_STEP = 996159
_FORMAL_PARENT = "6daecd148cc3a9ac06f68e70f8d4c1dfec36beedb219c2ee47fafaa471812ab2"
_ROLES = ("control", "student")
_HEAD = ("policy_head.square.weight", "policy_head.context.weight", "policy_head.context.bias")
_VECTORS = ("a", "raw", "choice", "gate", "source_shard", "source_row")
_FIELDS = ("s", "m", "legal", "prior", *_VECTORS)
_COUNTS = ("changed", "gated_changed", "changed_prior_ties", "different_targets",
           "human_teacher_matches")
_LR = 1e-4
_DECAY = 0.01


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _vector(value, size, name):
    if value.shape == (size, 1):
        return value[:, 0]
    if size == 1 and value.ndim == 0:
        return value.reshape(1)
    _require(value.shape == (size,), f"{name}: expected one value per row")
    return value


def _ids(value, device, name):
    value = torch.as_tensor(value, device=device)
    _require(not value.is_floating_point() and not value.is_complex()
             and value.dtype != torch.bool, f"{name}: expected integer action IDs")
    return value.long()


def _distribution(value, valid, tolerance, name):
    entries_ok = torch.isfinite(value) & value.ge(0) & (valid | value.eq(0))
    mass_ok = (value.sum(dim=1) - 1).abs().le(tolerance)
    _require(entries_ok.all() & mass_ok.all(),
             f"{name}: expected finite nonnegative unit mass and zero padding")


@torch.no_grad()
def _target_data(legal, a, prior, raw, choice, gate):
    device = legal.device if torch.is_tensor(legal) else getattr(prior, "device", None)
    legal = _ids(legal, device, "legal")
    _require(legal.ndim == 2 and min(legal.shape) > 0, "legal: expected nonempty [B,L]")
    size = legal.shape[0]
    valid = legal.ne(-1)
    ordered = legal.sort(dim=1).values
    duplicates = ordered[:, 1:].eq(ordered[:, :-1]) & ordered[:, 1:].ge(0)
    _require((legal.ge(-1) & legal.lt(_ACTIONS)).all() & ~duplicates.any(),
             "out-of-range or duplicate legal action")

    labels = torch.stack([
        _vector(_ids(value, legal.device, name), size, name)
        for name, value in (("a", a), ("raw", raw), ("choice", choice))
    ], dim=1)
    hits = valid[:, None, :] & legal[:, None, :].eq(labels[:, :, None])
    _require(hits.sum(dim=2).eq(1).all(), "a, raw and choice must each occur exactly once")
    raw_slot, choice_slot = hits[:, 1:].long().argmax(dim=2).split(1, dim=1)

    prior = torch.as_tensor(prior, device=legal.device)
    _require(prior.shape == legal.shape and not prior.is_complex(), "invalid prior shape/type")
    tolerance = 1e-5
    if prior.dtype in (torch.float16, torch.bfloat16):
        tolerance += torch.finfo(prior.dtype).eps / 2
    prior = prior if prior.dtype == torch.float64 else prior.float()
    _distribution(prior, valid, tolerance, "prior")
    prior = prior.float()

    gate = torch.as_tensor(gate, device=legal.device)
    gate = _vector(gate.expand(size) if gate.ndim == 0 else gate, size, "gate")
    _require(not gate.is_complex() and (gate.ge(0) & gate.le(1)).all(),
             "gate must be finite and in [0,1]")
    weight = torch.where(labels[:, 1].ne(labels[:, 2]), gate.float(), 0.0)[:, None]
    raw_mass = prior.gather(1, raw_slot)
    choice_mass = prior.gather(1, choice_slot)

    def mix(original, other):
        return torch.where(weight.eq(0), original, torch.where(
            weight.eq(1), other, torch.lerp(original, other, weight)))

    swapped = prior.clone()
    swapped.scatter_(1, raw_slot, mix(raw_mass, choice_mass))
    swapped.scatter_(1, choice_slot, mix(choice_mass, raw_mass))
    _require((swapped.sum(1) - prior.sum(1)).abs().le(1e-6).all(), "swap changed row mass")
    human = hits[:, 0].float() * 0.25
    control = prior * 0.75 + human
    student = swapped * 0.75 + human
    _distribution(control, valid, tolerance, "control target")
    _distribution(student, valid, tolerance, "student target")
    return control, student, raw_mass.eq(choice_mass).squeeze(1)


def make_targets(legal, a, prior, raw, choice, gate):
    """Return detached float32 (control, student) distributions in legal-slot order."""
    return _target_data(legal, a, prior, raw, choice, gate)[:2]


def _stream_sha256(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def _file_sha256(path):
    with path.open("rb") as stream:
        return _stream_sha256(stream)


def _publish(path, writer):
    """Atomically publish a complete file without replacing an existing destination."""
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        with path.open('xb'):
            pass
        try:
            os.replace(temporary, path)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    finally:
        Path(temporary).unlink(missing_ok=True)


def _publish_json(path, value):
    data = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _publish(path, lambda stream: stream.write(data))


def _parts(root, manifest):
    parts = []
    paths = set()
    for spec in manifest["parts"]:
        path = (root / spec["file"]).resolve()
        size = spec["n"]
        _require(root in path.parents and path not in paths, f"invalid/repeated part: {path}")
        _require(type(size) is int and size >= 0, f"invalid part count: {path}")
        paths.add(path)
        parts.append((path, size, spec["sha256"].lower()))
    _require(sum(size for _, size, _ in parts) == manifest["count"], "part count mismatch")
    return parts


def _read_part(path, size, expected_sha):
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        _require(_stream_sha256(stream) == expected_sha, f"SHA256 mismatch: {path}")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            data = {key: archive[key] for key in _FIELDS}
        after = os.fstat(stream.fileno())
        _require((before.st_size, before.st_ctime_ns) == (after.st_size, after.st_ctime_ns),
                 f"part changed while being read: {path}")
    for key, value in data.items():
        _require(value.ndim >= 1 and len(value) == size, f"{path}: bad {key} row count")
    for key in _VECTORS:
        data[key] = _vector(data[key], size, key)
    for key in ("legal", "a", "raw", "choice", "source_row"):
        _require(data[key].dtype.kind in "iu", f"{path}: {key} must be integral")
    _require(data["source_shard"].dtype.kind in "iuUS", f"{path}: invalid shard IDs")
    _require(data["legal"].ndim == 2 and data["prior"].shape == data["legal"].shape,
             f"{path}: prior and legal must have matching [N,L] shapes")
    return data


def _join(pieces):
    if len(pieces) == 1:
        return pieces[0]
    width = max(piece["legal"].shape[1] for piece in pieces)
    result = {}
    for key in _FIELDS:
        arrays = [piece[key] for piece in pieces]
        if key in ("legal", "prior"):
            arrays = [
                value if value.shape[1] == width else np.pad(
                    value.astype(np.int64, copy=False) if key == "legal" else value,
                    ((0, 0), (0, width - value.shape[1])),
                    constant_values=-1 if key == "legal" else 0)
                for value in arrays
            ]
        elif key == "source_shard":
            arrays = [value.astype(object, copy=False) for value in arrays]
        result[key] = np.concatenate(arrays, axis=0)
    return result


def _batches(parts, batch_size):
    pieces = []
    held = 0
    for index, (path, size, digest) in enumerate(parts):
        data = _read_part(path, size, digest)
        offset = 0
        while offset < size:
            end = min(size, offset + batch_size - held)
            pieces.append({key: value[offset:end] for key, value in data.items()})
            held += end - offset
            offset = end
            if held == batch_size:
                cursor = {"part": index + 1, "row": 0} if end == size else {
                    "part": index, "row": end}
                yield _join(pieces), cursor
                pieces.clear()
                held = 0
            else:
                pieces[-1] = {key: value.copy() for key, value in pieces[-1].items()}
        del data
    if held:
        yield _join(pieces), {"part": len(parts), "row": 0}


def _identity_block(batch, seen):
    encoded = bytearray()
    for shard, row in zip(batch["source_shard"].tolist(), batch["source_row"].tolist()):
        if isinstance(shard, bytes):
            shard = shard.decode("utf-8")
        _require(type(shard) in (int, str) and type(row) is int and row >= 0,
                 "invalid source identity")
        shard_rows = seen[shard]
        if row in shard_rows:
            raise ValueError(f"duplicate source identity: {(shard, row)!r}")
        shard_rows.add(row)
        encoded.extend(json.dumps([shard, row], ensure_ascii=True,
                                  separators=(",", ":")).encode("ascii"))
        encoded.append(10)
    return encoded


def _bits(value):
    return value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def _audit(net, optimizer, source, step):
    named = dict(net.named_parameters())
    trainable = sorted(name for name, param in named.items() if param.requires_grad)
    gradients = sorted(name for name, param in named.items() if param.grad is not None)
    _require(trainable == sorted(_HEAD), "incorrect trainable parameter set")
    _require(gradients == (trainable if step else []), "incorrect gradient parameter set")
    _require(not any(module.training for module in net.modules()), "model left eval mode")
    params = [named[name] for name in _HEAD]
    groups = optimizer.param_groups
    _require(len(groups) == 1 and list(map(id, groups[0]["params"])) == list(map(id, params)),
             "incorrect optimizer parameter group")
    _require(len(optimizer.state) == (len(params) if step else 0), "incorrect optimizer slots")
    if step:
        for param in params:
            slot = optimizer.state.get(param)
            _require(slot is not None and float(slot["step"]) == step
                     and slot["exp_avg"].shape == param.shape
                     and slot["exp_avg_sq"].shape == param.shape, "invalid AdamW slot")

    state = net.state_dict()
    _require(state.keys() == source.keys(), "model state keys differ from parent")
    changed = []
    for name, value in state.items():
        parent = source[name]
        _require(value.shape == parent.shape and value.dtype == parent.dtype,
                 f"shape/dtype changed: {name}")
        if not torch.equal(_bits(value), _bits(parent)):
            _require(step and name in _HEAD, f"unexpected byte difference: {name}")
            changed.append(name)
    return {
        "step": step, "trainable_names": trainable, "gradient_names": gradients,
        "changed_names": sorted(changed), "optimizer_slots": len(optimizer.state),
        "frozen_state_tensors": len(state) - len(_HEAD),
        "frozen_byte_identical": True, "eval_mode": True,
    }


def _prepare(batch, device):
    legal = _ids(batch["legal"], device, "legal")
    labels = tuple(_ids(batch[key], device, key) for key in ("a", "raw", "choice"))
    human, raw, choice = labels
    gate = torch.as_tensor(batch["gate"], device=device)
    control, student, tied = _target_data(legal, human, batch["prior"], raw, choice, gate)
    changed = raw.ne(choice)
    counts = torch.stack((
        changed.sum(), (changed & gate.gt(0)).sum(), (changed & tied).sum(),
        control.ne(student).any(dim=1).sum(), human.eq(choice).sum(),
    )).tolist()
    inputs = (
        torch.as_tensor(batch["s"], device=device, dtype=torch.long),
        torch.as_tensor(batch["m"], device=device, dtype=torch.float32),
        legal.clamp_min(0), legal.ge(0), labels,
    )
    return inputs, {"control": control, "student": student}, dict(zip(_COUNTS, counts))


@torch.enable_grad()
def _update(net, optimizer, inputs, target, use_amp):
    states, meta, indices, valid, labels = inputs
    size = states.shape[0]
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(states.device.type, dtype=torch.bfloat16, enabled=use_amp):
        logits = net(states, meta)["logits"]
    _require(logits.shape == (size, _ACTIONS), "unexpected ChessNet logits shape")
    with torch.autocast(states.device.type, enabled=False):
        scores = logits.gather(1, indices).float()
        _require((torch.isfinite(scores) | ~valid).all(), "nonfinite legal logit")
        scores = scores.masked_fill(~valid, -torch.inf)
        logp = F.log_softmax(scores, dim=1).masked_fill(target.eq(0), 0.0)
        loss = -(target * logp).sum(dim=1).mean()
    _require(torch.isfinite(loss), "nonfinite policy loss")
    loss.backward()
    params = optimizer.param_groups[0]["params"]
    _require(all(param.grad is not None for param in params), "disconnected head parameter")
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optimizer.step()

    with torch.no_grad():
        best, slot = scores.max(dim=1, keepdim=True)
        predicted = indices.gather(1, slot).squeeze(1)
        human, raw, choice = labels
        values = torch.stack((
            loss.detach(), norm, predicted.eq(human).sum(), predicted.eq(choice).sum(),
            predicted.eq(raw).sum(), scores.eq(best).sum(dim=1).gt(1).sum(),
        )).tolist()
    return {
        "batch_rows": size, "loss": values[0], "grad_norm_before_clip": values[1],
        "human_agreement": values[2] / size, "teacher_agreement": values[3] / size,
        "raw_agreement": values[4] / size, "top1_tied_rows": int(values[5]),
    }


def _cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def _rng(device):
    kind, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (kind, keys.tolist(), int(position), int(has_gauss), float(cached)),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def train_pair(bc_path, cache_dir, out, *, device='cuda:0', amp=True, formal=True,
               batch_size=256):
    """Train both arms on the same batches, publish final checkpoints, and return the summary."""
    bc_path = Path(bc_path).resolve()
    cache_dir = Path(cache_dir).resolve()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"output directory is not empty: {out}")

    device = torch.device(device)
    _require(device.type in ("cuda", "cpu"), "expected a CUDA or CPU device")
    _require(type(batch_size) is int and batch_size > 0, "invalid batch size")
    use_amp = bool(amp and device.type == "cuda")
    cache_path = cache_dir / "cache.json"
    manifest_bytes = cache_path.read_bytes()
    cache_sha = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    count = manifest["count"]
    _require(type(count) is int and count > 0, "invalid cache count")
    _require(type(manifest["changed"]) is int and 0 <= manifest["changed"] <= count,
             "invalid cache changed count")
    parts = _parts(cache_dir, manifest)
    parent_sha = _file_sha256(bc_path)
    if formal:
        _require(parent_sha == _FORMAL_PARENT, "wrong formal BC parent SHA256")
        _require(count == 200000 and batch_size == 256, "incorrect formal batch schedule")
        _require(use_amp, "formal training requires CUDA BF16 autocast")
        _require(manifest['manifest_sha256']=='04b54cc17951ebac79b5486feab63206dfdc869e9bebbcc1ca3bc0e2ae848c45' and manifest['seed']==20261205, 'unexpected formal cache ancestry')

    settings = {
        "formal": bool(formal), "device": str(device), "amp": use_amp,
        "forward_precision": "bf16_autocast" if use_amp else "fp32",
        "loss_precision": "fp32", "batch_size": batch_size, "passes": 1, "shuffle": False,
        "bc_step": _BC_STEP, "optimizer": "AdamW", "lr": _LR, "weight_decay": _DECAY,
        "betas": [0.9, 0.999], "eps": 1e-8, "clip_grad_norm": 1.0,
        "optimizer_param_names": list(_HEAD), "eval_mode": True,
        "prior_weight": 0.75, "human_weight": 0.25, "metrics_interval_steps": 1,
        "trace_encoding": "compact ASCII JSON [source_shard,source_row] plus LF per row",
        "cursor_convention": "zero-based next unread part and row",
        "agreement": "pre-update legal top-1; first stored slot on ties; teacher=choice",
    }
    common = {
        "format": "offchess.kd4.v1", "stage": "policy_distill", "parent_sha256": parent_sha,
        "cache_sha256": cache_sha, "manifest_sha256": manifest["manifest_sha256"],
        "seed": manifest["seed"], "settings": settings,
    }

    cfg, loaded = _read_online(bc_path, "bc", _BC_STEP)
    source = {name: value.detach().cpu() for name, value in loaded.items()}
    del loaded
    nets, optimizers, initial = {}, {}, {}
    for role in _ROLES:
        net = ChessNet(**cfg)
        net.load_state_dict(source, strict=True)
        net.to(device).eval().requires_grad_(False)
        net.policy_head.requires_grad_(True)
        named = dict(net.named_parameters())
        group = {"params": [named[name] for name in _HEAD], "param_names": list(_HEAD)}
        optimizer = torch.optim.AdamW([group], lr=_LR, weight_decay=_DECAY)
        initial[role] = _audit(net, optimizer, source, 0)
        nets[role], optimizers[role] = net, optimizer

    seen = defaultdict(set)
    input_trace = hashlib.sha256()
    traces = {role: hashlib.sha256() for role in _ROLES}
    arm_rows = dict.fromkeys(_ROLES, 0)
    arm_steps = dict.fromkeys(_ROLES, 0)
    totals = dict.fromkeys(_COUNTS, 0)
    rows = steps = last_batch = 0

    with (out / "metrics.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        for role in _ROLES:
            (out / role).mkdir()
        for batch, cursor in _batches(parts, batch_size):
            size = len(batch["a"])
            _require(size == min(batch_size, count - rows), "short or extra interior batch")
            identities = _identity_block(batch, seen)
            inputs, targets, diagnostics = _prepare(batch, device)
            input_trace.update(identities)
            reports = {}
            for role in _ROLES:
                report = _update(nets[role], optimizers[role], inputs, targets[role], use_amp)
                arm_steps[role] += 1
                arm_rows[role] += report["batch_rows"]
                traces[role].update(identities)
                reports[role] = dict(report, rows=arm_rows[role],
                                     trace_sha256=traces[role].hexdigest())
            del inputs, targets, batch
            rows += size
            steps += 1
            last_batch = size
            for key in _COUNTS:
                totals[key] += diagnostics[key]
            record = {
                "step": steps, "rows": rows, "batch_size": size, "cursor": cursor,
                "batch_identity_sha256": hashlib.sha256(identities).hexdigest(),
                "trace_sha256": input_trace.hexdigest(), "batch_counts": diagnostics,
                "human_teacher_agreement": diagnostics["human_teacher_matches"] / size,
                **reports,
            }
            log.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
            if steps == 1:
                evidence = {"step": steps, "rows": rows, "trace_sha256": input_trace.hexdigest()}
                for role in _ROLES:
                    params = optimizers[role].param_groups[0]["params"]
                    clipped = torch.stack([param.grad.detach().float().norm() for param in params])
                    evidence[role] = {
                        **reports[role], "grad_norm_after_clip": clipped.norm().item(),
                        "before": initial[role],
                        "after": _audit(nets[role], optimizers[role], source, steps),
                    }
                _publish_json(out / "first-update.json", evidence)

    expected_steps = (count + batch_size - 1) // batch_size
    unique_rows = sum(map(len, seen.values()))
    _require(rows == unique_rows == count and steps == expected_steps
             and last_batch == (count - 1) % batch_size + 1, "incomplete one-pass schedule")
    _require(totals["changed"] == manifest["changed"], "raw != choice count differs from cache")
    trace_sha = input_trace.hexdigest()
    audits = {}
    for role in _ROLES:
        _require(arm_rows[role] == rows and arm_steps[role] == steps
                 and traces[role].hexdigest() == trace_sha, f"incomplete {role} consumption")
        audits[role] = _audit(nets[role], optimizers[role], source, steps)
        if formal:
            _require(audits[role]["changed_names"], f"no {role} policy-head tensor changed")
    heads = [dict(nets[role].named_parameters()) for role in _ROLES]
    identical_heads = all(torch.equal(_bits(heads[0][name]), _bits(heads[1][name]))
                          for name in _HEAD)
    _require(totals["different_targets"] or identical_heads,
             "identical target streams produced different policy heads")
    _require(_file_sha256(bc_path) == parent_sha and _file_sha256(cache_path) == cache_sha,
             "parent or cache.json changed during training")

    end_cursor = {"part": len(parts), "row": 0}
    rng = _rng(device)
    artifacts = {}
    for role in _ROLES:
        path = out / role / "last.pt"
        checkpoint = {
            **common, "role": role, "step": arm_steps[role], "rows": arm_rows[role],
            "model_config": dict(cfg), "model": _cpu_tree(nets[role].state_dict()),
            "optimizer": _cpu_tree(optimizers[role].state_dict()), "cursor": end_cursor,
            "trace_sha256": traces[role].hexdigest(), "audit": audits[role], "rng": rng,
        }
        _publish(path, lambda stream: torch.save(checkpoint, stream))
        del checkpoint
        artifacts[role] = {
            "file": f"{role}/last.pt", "sha256": _file_sha256(path),
            "steps": arm_steps[role], "rows": arm_rows[role],
            "trace_sha256": traces[role].hexdigest(), "audit": audits[role],
        }
    summary = {
        **common, "count": count, "rows": rows, "unique_rows": unique_rows, "steps": steps,
        "last_batch_size": last_batch, "parts": len(parts), "end_cursor": end_cursor,
        "trace_sha256": trace_sha, **totals, "heads_byte_identical": identical_heads,
        "metrics_file": "metrics.jsonl", "first_update_file": "first-update.json",
        "artifacts": artifacts,
    }
    _publish_json(out / "train-summary.json", summary)
    return summary

"""Read-only audit of one heads-only TD milestone and its matched z010 control."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch


BC_STEP = 996159
BC_SHA256 = "6daecd148cc3a9ac06f68e70f8d4c1dfec36beedb219c2ee47fafaa471812ab2"
MANIFEST_SHA256 = "04b54cc17951ebac79b5486feab63206dfdc869e9bebbcc1ca3bc0e2ae848c45"
MILESTONES = (2000, 4000, 6000, 8000, 10000)
HEADS = {"wdl_head.weight", "wdl_head.bias", "value_residual.weight", "value_residual.bias"}
COHORT = {"positions": 32317, "known_wdl": 21675, "ends": 649, "untrusted_ends": 185}
METRICS = (
    "value_mae", "end_value_mae", "value_abs_lt_0_1_all",
    "wdl_nll", "policy_top1", "policy_nll",
)
NLL_ATOL = 1e-7


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_checkpoint(path, stage, step):
    ck = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    assert ck["format"] == "offchess.training.v1", f"{path}: wrong format"
    assert ck["stage"] == stage and type(ck["step"]) is int and ck["step"] == step, (
        f"{path}: expected {stage} step {step}"
    )
    assert ck["dataset"]["sha256"] == MANIFEST_SHA256, f"{path}: wrong manifest"
    if stage == "td":
        assert ck["model"] and ck["ema"] and ck["optimizer"]["state"], f"{path}: incomplete TD snapshot"
        assert ck["rng"]["cuda"] is not None, f"{path}: missing CUDA RNG state"
    return ck


def identical(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(identical(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(identical(first, second) for first, second in zip(left, right))
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and torch.equal(left, right)
    return left == right


def check_bc_parent(parents):
    assert set(parents) == {"bc"}, "expected BC as the only parent"
    parent = parents["bc"]
    assert (parent["stage"], parent["step"], parent["sha256"]) == ("bc", BC_STEP, BC_SHA256)


def settings(ck, frozen):
    result = ck["settings"].copy()
    assert result.pop("td_freeze_backbone", False) is frozen, f"expected td_freeze_backbone={frozen}"
    weight = result["td_outcome_weight"]
    assert type(weight) is float and weight == 0.1, "expected scalar td_outcome_weight=0.1"
    return result


def audit_weights(base, current, label):
    assert base.keys() == current.keys(), f"{label}: state_dict keys differ from BC"
    changed = set()
    total_numel = 0
    for name, original in base.items():
        tensor = current[name]
        assert isinstance(original, torch.Tensor) and isinstance(tensor, torch.Tensor), f"{label}.{name}: not a tensor"
        assert (tensor.shape, tensor.dtype, tensor.layout) == (original.shape, original.dtype, original.layout), (
            f"{label}.{name}: shape, dtype or layout differs from BC"
        )
        total_numel += tensor.numel()
        if not torch.equal(tensor.contiguous().reshape(-1).view(torch.uint8),
                           original.contiguous().reshape(-1).view(torch.uint8)):
            changed.add(name)
    assert changed == HEADS, (
        f"{label}: unchanged or missing heads={sorted(HEADS - changed)}, "
        f"unexpected changes={sorted(changed - HEADS)}"
    )
    updated_numel = sum(current[name].numel() for name in changed)
    assert len(changed) == 4 and updated_numel == 3076, f"{label}: wrong trainable size"
    return {
        "updated_tensors": len(changed), "updated_numel": updated_numel,
        "frozen_tensors": len(current) - len(changed), "frozen_numel": total_numel - updated_numel,
    }


def audit_optimizer(optimizer, step, model):
    params = [param for group in optimizer["param_groups"] for param in group["params"]]
    slots = optimizer["state"]
    assert len(params) == len(set(params)) == len(slots) == 4, "expected four unique optimizer entries and slots"
    assert set(params) == slots.keys(), "optimizer slots do not match param_groups"
    for param in params:
        saved = slots[param]["step"]
        if isinstance(saved, torch.Tensor):
            assert saved.numel() == 1, f"optimizer slot {param}: nonscalar step"
            saved = saved.item()
        assert type(saved) in (int, float) and saved == step, f"optimizer slot {param}: step {saved!r} != {step}"
    shapes = sorted(tuple(model[name].shape) for name in HEADS)
    for key in ("exp_avg", "exp_avg_sq"):
        assert sorted(tuple(slot[key].shape) for slot in slots.values()) == shapes, f"wrong {key} shapes"
    return {"param_group_entries": len(params), "state_slots": len(slots), "saved_step": step}


def read_eval(path, snapshot, stage, step):
    def finite_float(token):
        value = float(token)
        assert math.isfinite(value), f"{path}: nonfinite number {token}"
        return value

    with path.open(encoding="utf-8") as stream:
        report = json.load(stream, parse_float=finite_float, parse_constant=finite_float)
    assert report["stage"] == stage and report["dataset_sha256"] == MANIFEST_SHA256, f"{path}: wrong stage or manifest"
    for key, expected in {"step": step, **COHORT}.items():
        assert type(report[key]) is int and report[key] == expected, f"{path}: expected {key}={expected}"
    if "checkpoint_sha256" in report:
        expected = BC_SHA256 if stage == "bc" else file_sha256(snapshot)
        assert report["checkpoint_sha256"] == expected, f"{path}: wrong checkpoint digest"
    keys = METRICS + (("value_rmse",) if "value_rmse" in report else ())
    values = {key: report[key] for key in keys}
    for key, value in values.items():
        assert type(value) in (int, float), f"{path}: nonnumeric {key}"
    return values


def training_trace(root, step):
    lower = step - 2000
    expected = ([1] if lower == 0 else []) + list(range(lower + 25, step + 1, 25))
    path = root / "metrics.jsonl"
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            if "positions_since_log" not in row:
                continue
            logged = row["step"]
            assert type(logged) is int, f"{path}:{line_number}: invalid step"
            if lower < logged <= step:
                positions, skipped = row["positions_since_log"], row["skipped_untrusted_since_log"]
                assert type(positions) is int and positions >= 0, f"{path}:{line_number}: invalid positions"
                assert type(skipped) is int and skipped >= 0, f"{path}:{line_number}: invalid skips"
                assert row["cursor"] is not None, f"{path}:{line_number}: null cursor"
                rows.append((logged, row["cursor"], positions, skipped))
    assert [row[0] for row in rows] == expected, f"{path}: expected {len(expected)} ordered training rows through {step}"
    return rows


def main():
    if not __debug__:
        raise SystemExit("Audit requires assertions; disable -O/PYTHONOPTIMIZE.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int, choices=MILESTONES)
    for name in ("bc_checkpoint", "new_snapshot", "matched_z010_snapshot", "bc_baseline_json",
                 "new_eval_json", "z010_eval_json", "new_run_dir", "z010_run_dir"):
        parser.add_argument(name, metavar=name.upper(), type=Path)
    args = parser.parse_args()
    step = args.step

    assert file_sha256(args.bc_checkpoint) == BC_SHA256, f"{args.bc_checkpoint}: wrong BC file digest"
    bc = load_checkpoint(args.bc_checkpoint, "bc", BC_STEP)
    heads = load_checkpoint(args.new_snapshot, "td", step)
    z010 = load_checkpoint(args.matched_z010_snapshot, "td", step)
    for key in ("parents", "cursor", "model_config", "schedule", "runtime"):
        assert identical(heads[key], z010[key]), f"TD snapshots differ in {key}"
    assert identical(heads["model_config"], bc["model_config"]), "model_config differs from BC"
    check_bc_parent(heads["parents"])
    assert identical(settings(heads, True), settings(z010, False)), "unmatched TD settings"

    metrics = {
        "BC": read_eval(args.bc_baseline_json, args.bc_checkpoint, "bc", BC_STEP),
        "heads": read_eval(args.new_eval_json, args.new_snapshot, "td", step),
        "z010": read_eval(args.z010_eval_json, args.matched_z010_snapshot, "td", step),
    }
    baseline, candidate = metrics["BC"], metrics["heads"]
    policy = {
        "top1_exact": candidate["policy_top1"] == baseline["policy_top1"],
        "nll_within_atol": math.isclose(candidate["policy_nll"], baseline["policy_nll"], rel_tol=0, abs_tol=NLL_ATOL),
    }
    assert all(policy.values()), f"heads policy differs from BC: {policy}"

    rows = training_trace(args.new_run_dir, step)
    control = training_trace(args.z010_run_dir, step)
    for actual, reference in zip(rows, control, strict=True):
        assert identical(actual, reference), f"training trace mismatch: heads={actual!r}, z010={reference!r}"

    result = {
        "step": step,
        "heads_policy_matches_bc": policy,
        "policy_nll_atol": NLL_ATOL,
        "optimizer": audit_optimizer(heads["optimizer"], step, heads["model"]),
        "online": audit_weights(bc["model"], heads["model"], "online"),
        "ema": audit_weights(bc["model"], heads["ema"], "ema"),
        "matched_trace": {
            "after_step": step - 2000, "through_step": rows[-1][0], "rows": len(rows),
            "samples": sum(row[2] for row in rows), "skipped_untrusted": sum(row[3] for row in rows),
        },
        "metrics": metrics,
    }
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, KeyError, OSError, TypeError, ValueError, RuntimeError) as error:
        raise SystemExit(f"audit failed: {error}") from None

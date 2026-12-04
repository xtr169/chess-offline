#!/usr/bin/env bash
set -euo pipefail; umask 077
# Operational continuation only: use the already verified, immutable z010 trainer release.
B=/root/autodl-tmp/chess-offline; N=td-2026-10-bc996159-z010-10k-v1
J=$B/jobs/$N; R=$B/runs/$N
[[ $# == 0 && ! -e $R && ! -L $R ]]
mkdir -m 700 -- "$J/once"
mkdir -m 700 -- "$R"
# The deployer launches this script directly via setsid -f with detached stdio.
Z=td-2026-10-bc996159-z010-4k-v1; QZ=$B/jobs/$Z; RZ=$B/runs/$Z
C=$QZ/code; P=$B/.venv/bin/python; T=$RZ/step-4000.pt
O=td-2026-10-bc996159-pilot2k-v1; X=td-2026-10-bc996159-extend10k-v1
Q=$B/jobs/$O; E=$B/jobs/$X; ER=$B/runs/$X
K=$B/runs/bc-2026-10-30m/last.pt; D=$B/data/bc-suffix-2026-10-50m-fixedval-v1
BC=6daecd148cc3a9ac06f68e70f8d4c1dfec36beedb219c2ee47fafaa471812ab2
DATA=04b54cc17951ebac79b5486feab63206dfdc869e9bebbcc1ca3bc0e2ae848c45
Z4=f2230b6e3cd5708cdcd3eea92a79eef4f7f3fb13b8ffcd6914350e11df5f414c
VAL_LIB=f342777fb7bb58b987b6ea86b290f5c6833775b73a0b4a9dcf21edc76e5560f8
export TZ=Asia/Shanghai PYTHONPATH="$C" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
unset PYTHONOPTIMIZE

phase(){ printf '%s\n' "$1" >"$J/.status.$$"; mv -fT -- "$J/.status.$$" "$J/status"; printf '%s %s\n' "$(date -Is)" "$1" | tee -a "$J/events"; }
trap 'rc=$?; if ((rc)); then phase "FAILED exit=$rc"; fi' EXIT
phase PREFLIGHT; printf '%s\n' "$$" >"$J/pid"
[[ $(<"$QZ/status") == DONE && $(<"$Q/status") == DONE && $(<"$E/status") == DONE && $(<"$B/jobs/bc-auto80-v1/status") == SUFFIX_COMPLETE ]]
cd -- "$C"; rev=$(git rev-parse --verify HEAD); dirty=$(git status --porcelain)
[[ -z $dirty && $rev == 64ed9d5505a5ad30a5706c59a37664e2c49d8e23 && $rev == "$(<"$QZ/revision")" && $rev == "$(<"$QZ/native.ok")" ]]
test "$(df -B1 --output=avail "$R" | tail -1)" -ge $((8*1024*1024*1024))
printf '%s  %s\n' "$BC" "$K" "$Z4" "$T" "$DATA" "$D/manifest.json" "$VAL_LIB" "$QZ/fixed-eval.lib.sh" >"$J/inputs.sha256"
sha256sum "$Q/baseline.json" "$QZ/eval-2000.json" "$QZ/eval-4000.json" "$E"/eval-{6000,8000,10000}.json >>"$J/inputs.sha256"
sha256sum -c "$J/inputs.sha256"
cp -- "$QZ/fixed-eval.lib.sh" "$J/fixed-eval.lib.sh"; printf '%s  %s\n' "$VAL_LIB" "$J/fixed-eval.lib.sh" | sha256sum -c -
bash -n "$J/fixed-eval.lib.sh"; source "$J/fixed-eval.lib.sh"; declare -F eval_fixed >/dev/null

origin=(--resume "$T")
for step in 6000 8000 10000; do
    phase "TD_TO_$step"
    cmd=("$P" -u -m offchess.train td "${origin[@]}" --data "$D" --out "$R" --device cuda:0 --amp bf16
         --threads 2 --batch-size 256 --seed 42 --lr 3e-5 --weight-decay .01 --tau .7 --ema-decay .99
         --steps "$step" --log-every 25 --eval-every 500 --eval-steps 128 --save-every 500 --tensorboard --td-outcome-weight 0.1)
    printf '%q ' "${cmd[@]}"; printf '\n'
    "${cmd[@]}" >>"$J/train.log" 2>&1
    snap=$R/step-$step.pt; ln -T -- "$R/last.pt" "$snap"
    phase "VALIDATE_$step"; eval_fixed "$snap" "$J/eval-$step.json" td "$step"
    sha256sum "$snap" "$J/eval-$step.json" >>"$J/snapshots.sha256"
    origin=(--resume "$R/last.pt")
done
[[ "$R/last.pt" -ef "$R/step-10000.pt" && ! "$R/step-6000.pt" -ef "$R/step-8000.pt" && ! "$R/step-8000.pt" -ef "$R/step-10000.pt" ]]

phase COMPARE
"$P" - "$J" "$R" "$Q" "$E" "$QZ" "$ER" "$DATA" <<'PY' | tee "$J/comparison.tsv"
import json, sys, torch
from pathlib import Path
job, run, pilot, ext, initial, ext_run = map(Path, sys.argv[1:7])
digest = sys.argv[7]

def meta(path, step):
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    assert ck["stage"] == "td" and ck["step"] == step and ck["dataset"]["sha256"] == digest
    assert ck["ema"] and ck["optimizer"]["state"] and ck["rng"]["cuda"] is not None
    return {k: ck[k] for k in ("parents", "settings", "model_config", "cursor", "schedule", "runtime")}

for step in (6000, 8000, 10000):
    ref = ext_run/f"step-{step}.pt"
    old, new = meta(ref, step), meta(run/f"step-{step}.pt", step)
    assert new["settings"].pop("td_outcome_weight") == 0.1
    assert new == old, f"parent, settings, validation schedule, runtime or cursor differ at {step}"

keys = ("step", "positions_since_log", "skipped_untrusted_since_log", "cursor")
def trace(root, lo, hi):
    rows = []
    for path in (root/"metrics.jsonl",):
        with path.open() as stream:
            rows.extend(tuple(row[k] for k in keys) for row in map(json.loads, stream)
                        if "positions_since_log" in row and lo <= row["step"] <= hi)
    assert rows and rows[-1][0] == hi, f"incomplete training trace: {root} through {hi}"
    return rows

reference = trace(ext_run, 4001, 10000)
assert trace(run, 4001, 10000) == reference, "training steps, positions, skips or cursors differ"

cols = ("value_mae", "end_value_mae", "value_abs_lt_0_1_all", "value_rmse", "wdl_nll", "policy_top1", "policy_nll")
print("run", "step", *cols, sep="\t")
cohort = None
reports = [("BC", 996159, pilot/"baseline.json"), ("z010", 2000, initial/"eval-2000.json"),
           ("z010", 4000, initial/"eval-4000.json")]
for t in (6000, 8000, 10000):
    reports.extend((("oldTD", t, ext/f"eval-{t}.json"), ("z010", t, job/f"eval-{t}.json")))
for label, step, path in reports:
    m = json.loads(path.read_text())
    assert (m["stage"], m["step"], m["dataset_sha256"], m["positions"]) == ("bc" if label == "BC" else "td", step, digest, 32317), path
    counts = tuple(m[k] for k in ("known_wdl", "ends", "untrusted_ends"))
    if cohort is None: cohort = counts
    assert counts == cohort and counts[0] > 0, path
    print(label, step, *(f"{m[k]:.6f}" for k in cols), sep="\t")
PY
cat "$J/inputs.sha256" "$J/snapshots.sha256" >"$J/final.sha256"
sha256sum "$R/last.pt" "$J/fixed-eval.lib.sh" "$J/comparison.tsv" >>"$J/final.sha256"
sha256sum -c "$J/final.sha256"
phase DONE

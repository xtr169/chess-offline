#!/usr/bin/env bash
# Bound experiment: only the two value heads are trainable; old runs are immutable inputs.
set -euo pipefail; umask 077
B=/root/autodl-tmp/chess-offline; N=td-2026-10-bc996159-z010-heads-10k-v1; J=$B/jobs/$N; R=$B/runs/$N; C=$J/code; P=$B/.venv/bin/python
D=$B/data/bc-suffix-2026-10-50m-fixedval-v1; K=$B/runs/bc-2026-10-30m/last.pt
PILOT=$B/jobs/td-2026-10-bc996159-pilot2k-v1; S=td-2026-10-bc996159-z010-4k-v1; X=td-2026-10-bc996159-z010-10k-v1
BC=6daecd148cc3a9ac06f68e70f8d4c1dfec36beedb219c2ee47fafaa471812ab2; DATA=04b54cc17951ebac79b5486feab63206dfdc869e9bebbcc1ca3bc0e2ae848c45; LIB=f342777fb7bb58b987b6ea86b290f5c6833775b73a0b4a9dcf21edc76e5560f8
export TZ=Asia/Shanghai PYTHONPATH="$C" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
unset PYTHONOPTIMIZE
[[ $# == 0 && ! -e $R && ! -L $R ]]; mkdir -m 700 -- "$J/once"; mkdir -m 700 -- "$R"; cd "$C"
phase(){ printf '%s\n' "$1" >"$J/.status.$$"; mv -fT -- "$J/.status.$$" "$J/status"; printf '%s %s\n' "$(date -Is)" "$1" | tee -a "$J/events"; }
trap 'rc=$?; if ((rc)); then phase "FAILED exit=$rc"; fi' EXIT
phase PREFLIGHT; echo "$$" >"$J/pid"; rev=$(git rev-parse HEAD); [[ $rev == "$(<"$J/revision")" && $rev == "$(<"$J/native.ok")" && -z $(git status --porcelain) ]]
[[ $(<"$B/jobs/bc-auto80-v1/status") == SUFFIX_COMPLETE && $(<"$B/jobs/$S/status") == DONE && $(<"$B/jobs/$X/status") == DONE && $(<"$PILOT/status") == DONE ]]
[[ $(df -B1 --output=avail "$R"|tail -1) -ge $((10*1024*1024*1024)) ]]
printf '%s  %s\n' "$BC" "$K" "$DATA" "$D/manifest.json" "$LIB" "$B/jobs/$S/fixed-eval.lib.sh" >"$J/inputs.sha256"
sha256sum "$PILOT/baseline.json" "$B/jobs/$S/snapshots.sha256" "$B/jobs/$X/snapshots.sha256" >>"$J/inputs.sha256"
sha256sum -c "$J/inputs.sha256"; sha256sum -c "$B/jobs/$S/snapshots.sha256" "$B/jobs/$X/snapshots.sha256"
source "$B/jobs/$S/fixed-eval.lib.sh"; declare -F eval_fixed >/dev/null
"$P" "$C/ops/autodl-2026-10/fingerprint_legal.py" "$K" "$D" >"$J/policy-bc.json"
origin=(--bc "$K")
for step in 2000 4000 6000 8000 10000; do
    phase "TD_TO_$step"
    cmd=("$P" -u -m offchess.train td "${origin[@]}" --data "$D" --out "$R" --device cuda:0 --amp bf16 --threads 2 --batch-size 256 --seed 42 --lr 3e-5 --weight-decay .01 --tau .7 --ema-decay .99 --steps "$step" --log-every 25 --eval-every 500 --eval-steps 128 --save-every 500 --tensorboard --td-outcome-weight 0.1 --td-freeze-backbone)
    printf '%q ' "${cmd[@]}"; printf '\n'; "${cmd[@]}" >>"$J/train.log" 2>&1
    snap=$R/step-$step.pt; ln -T -- "$R/last.pt" "$snap"; phase "VALIDATE_$step"; eval_fixed "$snap" "$J/eval-$step.json" td "$step"
    "$P" "$C/ops/autodl-2026-10/fingerprint_legal.py" "$snap" "$D" >"$J/policy-$step.json"; cmp -- "$J/policy-bc.json" "$J/policy-$step.json"
    ctrl=$S; if ((step>4000)); then ctrl=$X; fi
    "$P" "$C/ops/autodl-2026-10/audit_td_heads.py" "$step" "$K" "$snap" "$B/runs/$ctrl/step-$step.pt" "$PILOT/baseline.json" "$J/eval-$step.json" "$B/jobs/$ctrl/eval-$step.json" "$R" "$B/runs/$ctrl" | tee "$J/audit-$step.json"
    sha256sum "$snap" "$J/eval-$step.json" "$J/policy-$step.json" "$J/audit-$step.json" >>"$J/snapshots.sha256"; origin=(--resume "$R/last.pt")
done
[[ "$R/last.pt" -ef "$R/step-10000.pt" ]]; cat "$J/inputs.sha256" "$J/snapshots.sha256" >"$J/final.sha256"; sha256sum "$R/last.pt" "$J/policy-bc.json" >>"$J/final.sha256"; sha256sum -c "$J/final.sha256"; phase DONE

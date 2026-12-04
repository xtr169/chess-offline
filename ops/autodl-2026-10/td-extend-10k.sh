#!/usr/bin/env bash
# Continue the completed 2k TD pilot with the unmodified trainer, up to 10k total.
set -euo pipefail; umask 077
B=/root/autodl-tmp/chess-offline; N=td-2026-10-bc996159-extend10k-v1; O=td-2026-10-bc996159-pilot2k-v1
J=$B/jobs/$N; R=$B/runs/$N; Q=$B/jobs/$O; T=$B/runs/$O/last.pt; C=$B/jobs/bc-auto80-v1/code; D=$B/data/bc-suffix-2026-10-50m-fixedval-v1; K=$B/runs/bc-2026-10-30m/last.pt; P=$B/.venv/bin/python
BC=6daecd148cc3a9ac06f68e70f8d4c1dfec36beedb219c2ee47fafaa471812ab2; TD=30fe50074786e103a7d3c5b8474680a05e7a1a343f659381cd5ee341b00dca3d; DATA=04b54cc17951ebac79b5486feab63206dfdc869e9bebbcc1ca3bc0e2ae848c45
export TZ=Asia/Shanghai PYTHONPATH="$C" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
unset PYTHONOPTIMIZE
cd -- "$C"; mkdir -m 700 -- "$J/once"; test ! -e "$R"; test ! -L "$R"; mkdir -m 700 -- "$R"
phase(){ printf '%s\n' "$1" >"$J/.status.$$"; mv -T "$J/.status.$$" "$J/status"; printf '%s %s\n' "$(date -Is)" "$1" | tee -a "$J/events"; }
trap 'rc=$?; if ((rc)); then phase "FAILED exit=$rc"; fi' EXIT
phase PREFLIGHT; echo "$$" >"$J/pid"
test "$(cat "$Q/status")" = DONE; test "$(cat "$B/jobs/bc-auto80-v1/status")" = SUFFIX_COMPLETE
test "$(git rev-parse HEAD)" = 433c9afcb9eb0a32b82aa008857c8a38694b526b; test -z "$(git status --porcelain)"
test "$(df -B1 --output=avail "$R" | tail -1)" -ge $((10*1024*1024*1024))
printf '%s  %s\n' "$BC" "$K" "$TD" "$T" "$DATA" "$D/manifest.json" b0b0be6ed8d719ccb829da94707887dfb4da9e3bc28e3c0a4faff54747a30643 "$Q/start.sh" | sha256sum -c -
# Import ONLY the fixed evaluator function from the exact SHA-verified pilot. Never source its launcher.
sed -n '/^eval_fixed(){ /,/^}$/p' "$Q/start.sh" >"$J/fixed-eval.lib.sh"; bash -n "$J/fixed-eval.lib.sh"; source "$J/fixed-eval.lib.sh"; declare -F eval_fixed >/dev/null
resume=$T
for step in 4000 6000 8000 10000; do
    phase "TD_TO_$step"
    "$P" -u -m offchess.train td --resume "$resume" --data "$D" --out "$R" --device cuda:0 --amp bf16 --threads 2 --batch-size 256 --seed 42 --lr 3e-5 --weight-decay .01 --tau .7 --ema-decay .99 --steps "$step" --log-every 25 --eval-every 500 --eval-steps 128 --save-every 500 --tensorboard >>"$J/train.log" 2>&1
    # The trainer atomically replaces last.pt; a hard link preserves each boundary without a concurrent watcher.
    resume=$R/last.pt; snap=$R/step-$step.pt; ln -- "$resume" "$snap"; phase "VALIDATE_$step"
    eval_fixed "$snap" "$J/eval-$step.json" td "$step"; sha256sum "$snap" >>"$J/snapshots.sha256"
done
printf '%s  %s\n' "$BC" "$K" "$TD" "$T" | sha256sum -c -; phase DONE

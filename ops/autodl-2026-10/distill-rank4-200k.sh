#!/usr/bin/env bash
# Single detached job; a fresh experiment, never rerun to replay the same pilot.
set -euo pipefail; umask 077
B=/root/autodl-tmp/chess-offline; N=distill-bc996159-rank4-policy-200k-v1; J=$B/jobs/$N; R=$B/runs/$N; C=$J/code; P=$B/.venv/bin/python; K=$B/runs/bc-2026-10-30m/last.pt; D=$B/data/bc-suffix-2026-10-50m-fixedval-v1; OLD=$B/jobs/eval-bc996159-heads10k-rank8-pairs64-v1; WIN=$B/jobs/eval-bc996159-rank4-vs-policy-pairs64-v1
export TZ=Asia/Shanghai PYTHONPATH="$C" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8; unset PYTHONOPTIMIZE
[[ $# == 0 && ! -e $J/status && ! -e $R && ! -L $R ]]; mkdir -m 700 "$J/once"; cd "$C"
phase(){ printf '%s\n' "$1" >"$J/status.new"; mv -fT "$J/status.new" "$J/status"; printf '%s %s\n' "$(date -Is)" "$1" | tee -a "$J/events"; }
trap 'rc=$?; if ((rc)); then phase "FAILED exit=$rc"; fi' EXIT
phase PREFLIGHT; echo "$$" >"$J/pid"; [[ $(git rev-parse HEAD) == "$(<"$J/revision")" && -z $(git status --porcelain) && $(<"$WIN/status") == DONE && $(<"$OLD/status") == DONE && $(<"$B/jobs/bc-auto80-v1/status") == SUFFIX_COMPLETE ]]
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && $(df -B1 --output=avail "$J"|tail -1) -ge $((6*1024*1024*1024)) ]]
printf '%s  %s\n' 6daecd148cc3a9ac06f68e70f8d4c1dfec36beedb219c2ee47fafaa471812ab2 "$K" 04b54cc17951ebac79b5486feab63206dfdc869e9bebbcc1ca3bc0e2ae848c45 "$D/manifest.json" >"$J/inputs.sha256"; sha256sum -c "$J/inputs.sha256"; (cd ops/benchmarks/distill-rank4-200k-v1 && sha256sum -c SHA256SUMS); (cd "$OLD/results" && grep -F '  ./tactics-rows.jsonl' ../results.sha256 | sha256sum -c -)
CUDA_VISIBLE_DEVICES='' "$P" -m unittest discover -s tests -p 'test_kd4*.py' -v >"$J/native-tests.log" 2>&1 || { cat "$J/native-tests.log"; exit 1; }; grep -E 'Ran [1-9][0-9]* tests?' "$J/native-tests.log"
invoke(){ "$P" -B ops/autodl-2026-10/run_kd4.py "$1" "$J" "$R" "$K" "$D" "$OLD/results/tactics-rows.jsonl"; }
phase NATIVE_PREFLIGHT; invoke preflight
phase LABEL_200000; invoke cache
phase TRAIN_MATCHED_HEADS; invoke train
phase VALIDATE_FIXED; invoke val
phase RAW_POLICY_ARENAS; invoke arena
phase VERIFY; invoke verify; sha256sum -c "$J/inputs.sha256"; sha256sum "$R/student/last.pt" "$R/control/last.pt" "$J/cache/cache.json" "$J/accepted.json" >"$J/final.sha256"; sha256sum -c "$J/final.sha256"; phase DONE

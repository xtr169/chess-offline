#!/usr/bin/env bash
# Evaluation only: run once in its own detached session. Never launch/modify a trainer.
set -euo pipefail
umask 077
B=/root/autodl-tmp/chess-offline; J=$B/jobs/eval-bc996159-heads10k-rank8-pairs64-v1; C=$J/code; P=$B/.venv/bin/python
BC=$B/runs/bc-2026-10-30m/last.pt; TD=$B/runs/td-2026-10-bc996159-z010-heads-10k-v1/step-10000.pt
export TZ=Asia/Shanghai PYTHONPATH="$C" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONOPTIMIZE
[[ $# == 0 && ! -e $J/status && ! -e $J/results ]]; mkdir -m 700 -- "$J/once"; cd "$C"
phase(){ printf '%s\n' "$1" >"$J/status.new"; mv -fT -- "$J/status.new" "$J/status"; printf '%s %s\n' "$(date -Is)" "$1" | tee -a "$J/events"; }
trap 'rc=$?; if ((rc)); then phase "FAILED exit=$rc"; fi' EXIT
phase PREFLIGHT; printf '%s\n' "$$" >"$J/pid"
[[ $(git rev-parse HEAD) == "$(<"$J/revision")" && -z $(git status --porcelain) ]]
[[ $(<"$B/jobs/td-2026-10-bc996159-z010-heads-10k-v1/status") == DONE && $(<"$B/jobs/bc-auto80-v1/status") == SUFFIX_COMPLETE ]]
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
printf '%s  %s\n' 6daecd148cc3a9ac06f68e70f8d4c1dfec36beedb219c2ee47fafaa471812ab2 "$BC" 421d85ded22e74cb44d1e5ecf857305e5663293ddeb16b602acbd1000be7f17d "$TD" >"$J/inputs.sha256"
sha256sum -c "$J/inputs.sha256"; (cd ops/benchmarks/rankprobe-v1 && sha256sum -c SHA256SUMS)
CUDA_VISIBLE_DEVICES='' "$P" -m unittest discover -s tests -p 'test_rankprobe*.py' -v >"$J/native-tests.log" 2>&1 || { cat "$J/native-tests.log"; exit 1; }; grep -E 'Ran [1-9][0-9]* tests?' "$J/native-tests.log"
"$P" -c 'import torch,chess; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__,chess.__version__,torch.cuda.get_device_name(0))'
mkdir -m 700 -- "$J/results"; phase TACTICS
"$P" -B ops/autodl-2026-10/run_rankprobe.py tactics "$BC" "$TD" "$J/results"
phase PAIRED_ARENA
"$P" -B ops/autodl-2026-10/run_rankprobe.py arena "$BC" "$TD" "$J/results"
phase VERIFY
"$P" -B ops/autodl-2026-10/run_rankprobe.py audit "$BC" "$TD" "$J/results"
sha256sum -c "$J/inputs.sha256"; (cd "$J/results" && find . -type f -print0 | sort -z | xargs -0 -r sha256sum) >"$J/results.sha256"; (cd "$J/results" && sha256sum -c "$J/results.sha256" >/dev/null)
phase DONE

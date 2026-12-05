#!/usr/bin/env bash
# One independent match. No TD weights, training, follow-up tasks, or power commands.
set -euo pipefail; umask 077
B=/root/autodl-tmp/chess-offline; N=eval-bc996159-rank4-vs-policy-pairs64-v1; J=$B/jobs/$N; C=$J/code; P=$B/.venv/bin/python
K=$B/runs/bc-2026-10-30m/last.pt; OLD=$B/jobs/eval-bc996159-heads10k-rank8-pairs64-v1; D=$C/ops/benchmarks/bc-rank4-policy-v1
export TZ=Asia/Shanghai PYTHONPATH="$C" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONOPTIMIZE
[[ $# == 0 && ! -e $J/status && ! -e $J/results ]]; mkdir -m 700 "$J/once"; cd "$C"
phase(){ printf '%s\n' "$1" >"$J/status.new"; mv -fT "$J/status.new" "$J/status"; printf '%s %s\n' "$(date -Is)" "$1" | tee -a "$J/events"; }
trap 'rc=$?; if ((rc)); then phase "FAILED exit=$rc"; fi' EXIT
phase PREFLIGHT; echo "$$" >"$J/pid"; [[ $(git rev-parse HEAD) == "$(<"$J/revision")" && -z $(git status --porcelain) ]]
[[ $(<"$OLD/status") == DONE && $(<"$B/jobs/bc-auto80-v1/status") == SUFFIX_COMPLETE && -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
printf '%s  %s\n' 6daecd148cc3a9ac06f68e70f8d4c1dfec36beedb219c2ee47fafaa471812ab2 "$K" >"$J/input.sha256"; sha256sum -c "$J/input.sha256"; (cd "$D" && sha256sum -c SHA256SUMS)
(cd "$OLD/results" && grep -F '  ./tactics-rows.jsonl' "$OLD/results.sha256" | sha256sum -c -)
CUDA_VISIBLE_DEVICES='' "$P" -m unittest discover -s tests -p 'test_bc_mode*.py' -v >"$J/native-tests.log" 2>&1 || { cat "$J/native-tests.log"; exit 1; }; grep -E 'Ran [1-9][0-9]* tests?' "$J/native-tests.log"
"$P" -c 'import torch,chess; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__,chess.__version__,torch.cuda.get_device_name(0))'
mkdir -m 700 "$J/results"; phase PAIRED_ARENA
"$P" -B ops/autodl-2026-10/run_bc_mode.py play "$K" "$J/results" --control "$OLD/results/tactics-rows.jsonl"
phase VERIFY
"$P" -B ops/autodl-2026-10/run_bc_mode.py audit "$K" "$J/results"
sha256sum -c "$J/input.sha256"; (cd "$J/results" && find . -type f -print0 | sort -z | xargs -0 -r sha256sum) >"$J/results.sha256"; (cd "$J/results" && sha256sum -c "$J/results.sha256" >/dev/null)
"$P" - "$J" "$D" <<'PY'
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import sys
j, book=map(Path,sys.argv[1:]); folder=j/'results'; pgns=sorted((folder/'games').glob('*.pgn')); assert len(pgns)==128
with ZipFile(j/'BC996159-top4-vs-policy-128games.zip','x',ZIP_DEFLATED) as z:
    for p in sorted(folder.rglob('*')):
        if p.is_file(): z.write(p,p.relative_to(folder).as_posix())
    for p in [book/'openings.json', book/'seal.json', j/'revision', j/'input.sha256', j/'results.sha256', j/'code/docs/bc-rank4-vs-policy-2026-10.md']: z.write(p,p.name)
    z.writestr('all-games.pgn','\n'.join(p.read_text(encoding='utf8').rstrip()+'\n' for p in pgns))
with ZipFile(j/'BC996159-top4-vs-policy-128games.zip') as z: assert z.testzip() is None
PY
(cd "$J" && sha256sum BC996159-top4-vs-policy-128games.zip >review.sha256); phase DONE

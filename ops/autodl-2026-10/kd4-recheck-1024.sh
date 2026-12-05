#!/usr/bin/env bash
# Read-only evaluation of three already-fitted models. Never call a trainer or power command.
set -euo pipefail; umask 077
B=/root/autodl-tmp/chess-offline; N=recheck-bc996159-kd4-1024pairs-v1; J=$B/jobs/$N; C=$J/code; P=$B/.venv/bin/python
PREV=distill-bc996159-rank4-policy-200k-v1; D=$B/data/bc-suffix-2026-10-50m-fixedval-v1; OLD=$B/jobs/$PREV; R=$B/runs/$PREV; BC=$B/runs/bc-2026-10-30m/last.pt; BOOK=$C/ops/benchmarks/kd4-recheck-1024-v1
export TZ=Asia/Shanghai PYTHONPATH="$C" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8; unset PYTHONOPTIMIZE
[[ $# == 0 && ! -e $J/status && ! -e $J/results && ! -e $J/summary ]]; mkdir -m 700 "$J/once"; cd "$C"
phase(){ printf '%s\n' "$1" >"$J/status.new"; mv -fT "$J/status.new" "$J/status"; printf '%s %s\n' "$(date -Is)" "$1" | tee -a "$J/events"; }
trap 'rc=$?; if ((rc)); then phase "FAILED exit=$rc"; fi' EXIT
phase PREFLIGHT; echo "$$" >"$J/pid"; [[ $(git rev-parse HEAD) == "$(<"$J/revision")" && -z $(git status --porcelain) && $(<"$OLD/status") == DONE && $(<"$OLD/revision") == 298477c20615ff71bf0db882e18ded3d111c246e ]]
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && $(df -B1 --output=avail "$J"|tail -1) -ge $((2*1024*1024*1024)) ]]
printf '%s  %s\n' 6daecd148cc3a9ac06f68e70f8d4c1dfec36beedb219c2ee47fafaa471812ab2 "$BC" d31fe6fc0176f6481d50590025ce96bd00b90a5e8a9c97037db2ddf3bde8c5a8 "$R/student/last.pt" bc93b934f1394f821af045781582081d2083c2a49c88c87ce0cb37472f49290d "$R/control/last.pt" ba24f02ab9a405f86b4186a35f5c8ec048e47ac47f382df7e79b6589ad7f7930 "$OLD/cache/cache.json" 04b54cc17951ebac79b5486feab63206dfdc869e9bebbcc1ca3bc0e2ae848c45 "$D/manifest.json" 3b2c777384fd3aeb77ef1dc5316745150b08db50dc2711a6a0a265f0544fc36f "$OLD/accepted.json" >"$J/inputs.sha256"
sha256sum -c "$J/inputs.sha256"; (cd "$BOOK" && sha256sum -c SHA256SUMS)
CUDA_VISIBLE_DEVICES='' "$P" -m unittest discover -s tests -p 'test_recheck*.py' -v >"$J/native-tests.log" 2>&1 || { cat "$J/native-tests.log"; exit 1; }; grep -E 'Ran [1-9][0-9]* tests?' "$J/native-tests.log"
invoke(){ "$P" -B ops/autodl-2026-10/run_kd4_recheck.py "$1" "$J" "$BC" "$R" "$OLD" "$D"; }
phase MATCH_4096; invoke play
phase GLOBAL_AND_ECO_AUDIT; invoke summarize
phase READ_ONLY_LABEL_DIAGNOSTIC; invoke diagnose
phase VERIFY; sha256sum -c "$J/inputs.sha256"; (cd "$BOOK" && sha256sum -c SHA256SUMS); invoke archive
(cd "$J" && sha256sum summary/*.json label-funnel.json KD4-recheck-4096games.zip >final.sha256 && sha256sum -c final.sha256);phase DONE

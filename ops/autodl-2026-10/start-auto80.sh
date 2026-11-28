#!/usr/bin/env bash
# ops/autodl-2026-10/start-auto80.sh
set -euo pipefail; set -C; umask 077
die() { printf 'start-auto80: %s\n' "$*" >&2; exit 1; }
B=/root/autodl-tmp/chess-offline; Y=$B/jobs/bc-auto80-v1
cd -- "$Y/code"
sha=$(git rev-parse --verify 'HEAD^{commit}')
[[ $(<"$Y/revision") == "$sha" && $(<"$Y/native.ok") == "$sha" ]] || die 'missing matching revision and native pass'
read -r sid parent < <(ps -p "$$" -o sid= -o ppid=)
[[ $sid == "$$" && $parent == 1 ]] || die 'not a detached PID-1 child and session leader'

boot=$Y/bootstrap.once; evidence=$Y/${AUTO80_BOOT_QA_REL:-qa.json}
mkdir -m 700 -- "$boot" || die 'bootstrap already attempted or reservation unavailable'
exec 9>"$boot/lock"; flock -n 9 || die 'bootstrap lock busy'
[[ ! -e $Y/status && ! -L $Y/status ]] || die 'runtime status already exists'
[[ ! -e $evidence && ! -L $evidence ]] || die "QA evidence already exists: $evidence"

export B Y TMPDIR="$Y/tmp" XDG_CACHE_HOME="$Y/cache" PYTHONPATH="$Y/code" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONOPTIMIZE
CUDA_VISIBLE_DEVICES='' nice -n 8 ionice -c2 -n7 "$B/.venv/bin/python" -u \
    "$Y/code/scripts/auto_suffix_bc.py" qa >"$boot/qa.log" 2>&1 9>&- || {
    rc=$?; printf 'QA exited %d; see %s/qa.log\n' "$rc" "$boot" >&2; exit "$rc"
}
[[ -f $evidence && ! -L $evidence && -s $evidence ]] || die "QA returned without fresh evidence: $evidence"
sha256sum -- "$evidence" >"$boot/qa.sha256"
git diff --no-ext-diff --quiet "$sha" -- || die 'QA changed tracked files'
unset CUDA_VISIBLE_DEVICES
exec "$B/.venv/bin/python" -u "$Y/code/scripts/auto_suffix_bc.py" arm-run

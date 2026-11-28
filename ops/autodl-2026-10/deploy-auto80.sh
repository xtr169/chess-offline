#!/usr/bin/env bash
# ops/autodl-2026-10/deploy-auto80.sh
set -euo pipefail; umask 077
die() { printf 'deploy-auto80: %s\n' "$*" >&2; exit 1; }

(( $# == 0 )) || die "no arguments; this deploy targets only the verified October production jobs"
old=bc-2026-10-30m; first=prepare-2026-10-30m; evidence=qa.json

id=pro-795883864576; B=/root/autodl-tmp/chess-offline; Y=$B/jobs/bc-auto80-v1
pin=3ad47a1f02edfd8aea7f7b91d3201580331d9a75
pinned() {
    local file files=(offchess/{train,batches,objectives,model,encoding,reanalysis}.py configs/pro6000-100m.json)
    git diff --no-ext-diff --quiet "$pin" HEAD -- "${files[@]}" || die "training tree differs from $pin"
    for file in "${files[@]}"; do
        git cat-file blob "$pin:$file" | cmp -s - "$file" || die "pinned checkout mismatch: $file"
    done
}

cd -- "$(git rev-parse --show-toplevel)"
dirty=$(git status --porcelain --untracked-files=all --ignore-submodules=none)
[[ -z $dirty && $(git symbolic-ref -q HEAD) == refs/heads/main ]] || die 'clean local main required'
sha=$(git rev-parse --verify 'HEAD^{commit}')
pinned
git ls-files --error-unmatch -- tests/native_auto80.py scripts/auto_suffix_bc.py ops/autodl-2026-10/start-auto80.sh >/dev/null
tmp=$(mktemp -d); bundle=$tmp/source.bundle
trap 'rm -f -- "$bundle"; rmdir -- "$tmp"' EXIT
git bundle create "$bundle" refs/heads/main
git bundle verify "$bundle"
[[ $(git bundle list-heads "$bundle" refs/heads/main) == "$sha refs/heads/main" ]] || die 'bundle main moved'
digest=$(sha256sum <"$bundle"); digest=${digest%% *}

prereqs() {
    local suffix=$B/jobs/prepare-2026-10-30m-to-80m
    [[ ! "$J" -ef "$P" && ! "$J" -ef "$suffix" && ! "$P" -ef "$suffix" &&
       $(<"$J/status") == BC_STREAM && $(<"$P/status") == DONE && $(<"$suffix/status") == DONE ]] ||
        die "expected $J at BC_STREAM and distinct prepares $P and $suffix at DONE"
    df -Pk -- "$B/jobs" | awk 'NR==2 && $4+0 >= 15*1024*1024 {ok=1} END {exit !ok}' || die 'need 15 GiB free'
}
cloud() {
    local body; body=$(cat)
    autodl --no-sweep exec --timeout "$1" "$id" "bash -s <<'AUTO80_CLOUD'
set -euo pipefail; set -C; umask 077
B='$B'; Y='$Y'; J='$B/jobs/$old'; P='$B/jobs/$first'
pin='$pin'; sha='$sha'; digest='$digest'; export AUTO80_BOOT_QA_REL='$evidence'
$(declare -f die pinned prereqs)
$body
AUTO80_CLOUD"
}

cloud 20s <<'CLAIM'
prereqs
mkdir -m 700 -- "$Y"
CLAIM
autodl --no-sweep push "$id" "$bundle" "$Y/source.bundle"
cloud 300s <<'INSTALL'
[[ -d $Y && ! -L $Y ]] || die 'lost job reservation'
cd -- "$Y"; shopt -s dotglob nullglob
entries=(*)
[[ ${#entries[@]} == 1 && -f source.bundle && ! -L source.bundle ]] || die "unexpected contents in $Y"
exec 8>deploy.lock; flock -n 8 || die 'deployment lock busy'
printf '%s  source.bundle\n' "$digest" | sha256sum -c -
git clone -q --single-branch --branch main "$Y/source.bundle" "$Y/code"
cd -- "$Y/code"; git remote remove origin
dirty=$(git status --porcelain --untracked-files=all --ignore-submodules=none)
[[ -z $dirty && $(git rev-parse HEAD) == "$sha" ]] || die 'checkout mismatch'
pinned
printf '%s\n' "$sha" >"$Y/revision"

mkdir -m 700 -- "$Y/tmp" "$Y/cache"
export B Y TMPDIR="$Y/tmp" XDG_CACHE_HOME="$Y/cache" PYTHONPATH="$Y/code" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONOPTIMIZE
CUDA_VISIBLE_DEVICES='' nice -n 8 ionice -c2 -n7 "$B/.venv/bin/python" -u \
    "$Y/code/tests/native_auto80.py" >"$Y/native.log" 2>&1 8>&- || { rc=$?; cat "$Y/native.log" >&2; exit "$rc"; }
grep -q '^OK$' "$Y/native.log" && grep -Eq '^Ran [5-9][0-9]* tests?' "$Y/native.log" || die 'incomplete native acceptance'
cat "$Y/native.log"
git diff --no-ext-diff --quiet "$sha" -- || die 'native smoke changed tracked files'
prereqs
printf '%s\n' "$sha" >"$Y/native.ok"
setsid -f bash "$Y/code/ops/autodl-2026-10/start-auto80.sh" </dev/null >>"$Y/agent.log" 2>&1 8>&-
printf 'Controller submitted: %s/agent.log\n' "$Y"
INSTALL

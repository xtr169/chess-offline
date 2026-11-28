#!/bin/bash
# Upload a Git bundle to a NEW job only. Native QA must pass before the detached CPU producer starts.
set -euo pipefail; umask 077
id=pro-795883864576; b=/root/autodl-tmp/chess-offline; j=$b/jobs/prepare-2026-10-30m-to-80m
cd "$(git rev-parse --show-toplevel)"; [[ -z $(git status --porcelain) ]]; sha=$(git rev-parse HEAD)
a=artifacts/extend-50m; mkdir -p "$a"; pack="$a/suffix-$sha.bundle"; git bundle create "$pack" main HEAD; git bundle verify "$pack"
h=$(sha256sum "$pack"|cut -d' ' -f1)
autodl --no-sweep exec --timeout 12s "$id" "set -eu; umask 077; mkdir -m700 -p '$j'; test ! -e '$j/status'; test ! -e '$j/range'; test ! -e '$j/code'; test ! -e '$j/revision'; test ! -e '$b/data/extensions/2026-10-games-30000001-80000000-v1'"
autodl --no-sweep push "$id" "$pack" "$j/suffix-$sha.bundle"
script=$(cat <<'REMOTE'
set -euo pipefail; umask 077; cd "$j"; exec 8>deploy.lock; flock -n 8
[[ ! -e status && ! -e code && ! -e range && ! -e revision ]]
printf '%s  suffix-%s.bundle\n' "$h" "$sha" | sha256sum -c -
git clone -q --branch main "suffix-$sha.bundle" code; git -C code remote remove origin
cd code; [[ $(git rev-parse HEAD) == "$sha" && -z $(git status --porcelain) ]]
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
nice -n 10 ionice -c2 -n7 "$b/.venv/bin/python" -m unittest discover -s tests -p 'test_prepare_range*.py' -v >"$j/qa.log" 2>&1 || { cat "$j/qa.log"; exit 1; }
grep -q '^OK$' "$j/qa.log" && grep -Eq 'Ran [1-9][0-9]* tests?' "$j/qa.log"; cat "$j/qa.log"
printf '%s\n' "$sha" >"$j/revision"; cd "$j"; setsid -f bash "$j/code/ops/autodl-2026-10/start-suffix.sh" </dev/null >>"$j/prepare.log" 2>&1 8>&-
echo "detached CPU launcher submitted: $j"
REMOTE
)
autodl --no-sweep exec --timeout 70s "$id" "export b='$b' j='$j' sha='$sha' h='$h'; $script"

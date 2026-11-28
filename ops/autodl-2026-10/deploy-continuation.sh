#!/bin/bash
# Only stage a tested Git revision and atomically signal the ALREADY running cloud supervisor.
# Argument: cloud QA directory of a passed isolated migration on the current real checkpoint.
set -euo pipefail; umask 077
root=$(git rev-parse --show-toplevel); cd "$root"; test -z "$(git status --porcelain)"
sha=$(git rev-parse HEAD); id=pro-795883864576; b=/root/autodl-tmp/chess-offline; j=$b/jobs/bc-2026-10-30m
qa=${1:?supply audited cloud QA directory}; [[ $qa =~ ^/root/autodl-tmp/chess-offline/jobs/bc-2026-10-30m/qa-[[:xdigit:]]{64}$ ]]
d=artifacts/stream-30m; file="$d/release-$sha.bundle"; git bundle create "$file" main HEAD; git bundle verify "$file"; h=$(sha256sum "$file"|cut -d' ' -f1)
autodl --no-sweep push "$id" "$file" "$j/release-$sha.bundle"
remote=$(cat <<'REMOTE'
set -euo pipefail;umask 077;cd "$j";exec 7>continuation-deploy.lock;flock -n 7
orig=3f52087bfb43b820937d58a1933a84350b32e8cd
[[ $(cat status) == BC_STREAM && $(cat release) == "$orig" && $(cat manual-1.done) == 24529 && ! -e continuation.release ]]
# Manual Python is waiting for this marker. Refuse if its original launcher lock is free or a GPU worker is active.
if flock -n controller.lock true; then echo 'no active supervisor';exit 1;fi
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; test -n "$(grep '^NATIVE_PREFLIGHT_OK ' "$qa/qa.log")"
printf '%s  release-%s.bundle\n' "$h" "$sha" | sha256sum -c -
target="release-$sha";if [[ ! -e $target ]]; then dir=$(mktemp -d ".stage-continuation-$sha.XXXXXX");git clone -q --branch main "$target.bundle" "$dir/tree";git -C "$dir/tree" remote remove origin;mv -T "$dir/tree" "$target";rmdir "$dir";fi
cd "$target";[[ $(git rev-parse HEAD) == "$sha" && -z $(git status --porcelain) ]];for f in offchess/*.py scripts/stream_bc.py;do cmp -- "$f" "$qa/$f";done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD
"$b/.venv/bin/python" - <<'PY'
from scripts import stream_bc as c
from pathlib import Path
import json,time
qa=Path(__import__('os').environ['qa']); line=next(line for line in (qa/'qa.log').read_text().splitlines() if line.startswith('NATIVE_PREFLIGHT_OK '));r=json.loads(line.partition(' ')[2]);assert r['step']==24529 and r['live_inode_unchanged'] and not r['release_published'] and r['new_cursor']==[0,0,0] and r['range']==[1536,2560] and r['rows']>0
out=c.checkpoint(c.RUN/'last.pt');first=c.BASE/'data/bc-stream-2026-10-30m/seg-000000';assert out.step==24529 and out.cursor==c.END_CURSOR and out.manifest==c.segment_file(first,1) and out.sha==c.SECOND_SHA
assert time.time()+60 < c.decimal_file(c.JOB/'started_epoch')+32*3600;c.producer()
PY
cd "$j";[[ $(cat status) == BC_STREAM && $(cat release) == "$orig" && ! -e continuation.release ]];tmp=$(mktemp .continuation.XXXXXX);printf '%s\n' "$sha" >"$tmp";ln "$tmp" continuation.release;rm "$tmp";sync -f .;printf 'armed new marker %s; original release %s unchanged\n' "$(cat continuation.release)" "$(cat release)"
REMOTE
)
autodl --no-sweep exec --timeout 80s "$id" "export b='$b' j='$j' sha='$sha' h='$h' qa='$qa'; $remote"

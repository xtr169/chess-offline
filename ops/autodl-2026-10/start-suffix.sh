#!/bin/bash
# Detached CPU producer only. No trainer invocations, signals, locks or release-file writes.
set -euo pipefail; umask 077
b=/root/autodl-tmp/chess-offline; j=$b/jobs/prepare-2026-10-30m-to-80m; cd "$j/code"
py=$b/.venv/bin/python; raw=lichess_db_standard_rated_2026-10.pgn.zst
old=$b/data/rated-2026-10-30m-v1/manifest.json; out=$b/data/extensions/2026-10-games-30000001-80000000-v1
exec 9>"$j/lock"; flock -n 9 || exit 10
[[ ! -e $j/status && ! -e $out && ! -e $j/range && ! -L $out ]] || exit 11
phase(){ printf '%s\n' "$1" >"$j/.status.$$"; mv -fT "$j/.status.$$" "$j/status"; echo "$(date -Is) $1"; }
trap 'rc=$?; if ((rc!=0)); then phase FAILED; echo "suffix job exit=$rc; no action on BC"; fi' EXIT
printf '%s\n' "$$" >"$j/pid"; phase STARTING
[[ $(git rev-parse HEAD) == "$(cat "$j/revision")" && -z $(git status --porcelain) ]]
[[ $(cat "$b/jobs/prepare-2026-10-30m/status") == DONE ]]
# Verify both the exact parent manifest and the existing full-file checksum witness; do not seek to bytes_read.
[[ $(sha256sum "$old" | cut -d' ' -f1) == d335a9df324ad4bb4d3f13c04e641db5b908b6728ae3df48ea9e8003bf1c86f2 ]]
[[ $(cat "$b/data/raw/.fetch-2026-10/verified.sha256") == "043906ebfade1bfeb7c00087590fac505370936c028525e4722e2dbd4986ae86  $raw" ]]
[[ $(stat -c %s "$b/data/raw/$raw") == 30982323881 && ! "$b/data/raw/$raw" -nt "$b/data/raw/.fetch-2026-10/verified.sha256" ]]
# May already have been rehashed while the range reader was being tested. Only proceed with a matching file stamp.
if [[ ! -e $j/source-check.json ]]; then
  if (set -C; : >"$j/source-check.started") 2>/dev/null; then
    nice -n 15 ionice -c2 -n7 "$py" ops/autodl-2026-10/suffix-verify-archive.py >>"$j/source-check.log" 2>&1
  else
    for ((i=0;i<240;i++)); do [[ ! -e $j/source-check.json ]] || break; sleep 2; done
  fi
fi
"$py" - "$b/data/raw/$raw" "$j/source-check.json" <<'PY'
import json,os,sys
from pathlib import Path
p=Path(sys.argv[1]);s=p.stat();v=json.loads(Path(sys.argv[2]).read_bytes());assert v['archive']==p.name and v['size_bytes']==s.st_size==30982323881 and v['sha256']=='043906ebfade1bfeb7c00087590fac505370936c028525e4722e2dbd4986ae86' and v['stat']==[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
PY
mkdir -p "$b/data/extensions"; [[ ! -L "$b/data/extensions" ]]
[[ $(df --output=avail -B1 "$b/data/extensions" | tail -1) -ge $((60*1024*1024*1024)) ]]
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$j/code" TZ=Asia/Shanghai
# A small, read-only baseline lets an operator prove the original trainer advanced across this launch.
tail -c 65536 "$b/runs/bc-2026-10-30m/metrics.jsonl" | grep -F '"event": "train"' | tail -1 >"$j/bc-baseline.json"
mkdir -m 700 "$j/range"; phase RUNNING
printf 'CPU only; logical input records 30000001..80000000 inclusive; git=%s; session=%s; tty=%s\n' "$(git rev-parse HEAD)" "$(ps -o sid= -p $$)" "$(ps -o tty= -p $$)"
nice -n 10 ionice -c2 -n7 "$py" -u -m offchess.prepare_range --input "$b/data/raw/$raw" --previous "$old" --out "$out" --count 50000000 --workers 16 --min-free-gib 28 --job-dir "$j/range"
"$py" - "$out" "$j/range" <<'PY'
import hashlib,json,sys
from pathlib import Path
d=Path(sys.argv[1]); p=d/'manifest.json'; m=json.loads(p.read_bytes()); counts=m['counts'];sc=m['shard_counts']
assert m['games_seen']==m['max_games']==50_000_000 and m['games_seen']==m['games_kept']+m['games_skipped']
assert m['worker_backend']=='process' and m['workers']==16 and m['positions']<=m['games_kept']*4
assert m['seed']==42 and m['per_game']==4 and m['shard_size']==4096 and m['val_fraction']==m['test_fraction']==0.1
assert m['input_range'] and (Path(sys.argv[2])/'range-boundary.json').is_file()
assert sum(sc.values())==sum(counts.values())==m['positions'] and all(counts.values())
for k,names in m['splits'].items():
    assert sum(sc[n] for n in names)==counts[k] and all((d/n).stat().st_size>0 for n in names)
print('PUBLISHED sha256='+hashlib.sha256(p.read_bytes()).hexdigest(), m['games_seen'],m['positions'],counts,flush=True)
PY
phase DONE

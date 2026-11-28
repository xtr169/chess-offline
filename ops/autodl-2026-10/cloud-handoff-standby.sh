#!/bin/bash
# Cloud-only failover for the original launcher's short wait for the initial release.
# Competes for the same exclusive lock; NEVER takes over a running trainer, or a training error.
set -euo pipefail; umask 077
b=/root/autodl-tmp/chess-offline;j=$b/jobs/bc-2026-10-30m;py=$b/.venv/bin/python
exec 8>"$j/standby.lock"; flock -n 8 || exit 0; echo $$ >"$j/standby.pid"
exec 9>"$j/controller.lock"; flock 9
[[ $(cat "$j/status") == FAILED ]] || exit 0
# Only the timeout AFTER a fully completed first segment, BEFORE entering BC_STREAM.
grep -Eq ' FIRST_DONE$' "$j/train.log" && ! grep -Eq ' BC_STREAM$' "$j/train.log" || exit 0
[[ -f "$j/handoff-audit/receipt.json" && "$j/handoff-audit/initial-bc-8175.pt" -ef "$b/runs/bc-2026-10-30m/last.pt" ]] || exit 0
state(){ printf '%s\n' "$1" >"$j/.standby-state.$$"; mv -f "$j/.standby-state.$$" "$j/status"; echo "$(date -Iseconds) $1"; }
exec >>"$j/train.log" 2>&1;trap 'rc=$?; if ((rc)); then state FAILED; echo "cloud standby rc=$rc"; fi' EXIT
state WAITING_RELEASE; deadline=$(($(cat "$j/started_epoch")+32*3600));
while ! test -s "$j/release"; do if (($(date +%s)>=deadline)); then state BC_STOPPED; exit 0; fi; sleep 4; done
(( $(date +%s)<deadline )) || { state BC_STOPPED; exit 0; };sha=$(cat "$j/release");[[ $sha =~ ^[0-9a-f]{40}$ ]];c=$j/release-$sha
[[ $(git -C "$c" rev-parse HEAD) == "$sha" && -z $(git -C "$c" status --porcelain) ]];cd "$c"
export PYTHONPATH="$c" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
state BC_STREAM;"$py" -u "$c/scripts/stream_bc.py" --base "$b" --job "$j" --first "$b/data/bc-stream-2026-10-30m/seg-000000" --run "$b/runs/bc-2026-10-30m" --hours 32;state BC_STOPPED

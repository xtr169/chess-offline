#!/usr/bin/env bash
# CPU integration check, not a chess-strength benchmark. Run in an activated venv.
set -euo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
D=${1:?usage: scripts/smoke-train.sh PREPARED_DATA NEW_RUN_DIRECTORY}
R=${2:?usage: scripts/smoke-train.sh PREPARED_DATA NEW_RUN_DIRECTORY}
P=${PYTHON:-python}
[[ -f "$D/manifest.json" ]] || { echo "Missing $D/manifest.json" >&2; exit 1; }
[[ ! -e "$R" ]] || { echo "Choose a new run directory: $R" >&2; exit 1; }
mkdir -p "$R"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
train=("$P" -m offchess.train)
common=(--data "$D" --device cpu --threads 1 --seed 7 --eval-steps 64 --log-every 4)
[[ ${TB:-0} != 1 ]] || common+=(--tensorboard)
"${train[@]}" bc "${common[@]}" --out "$R/bc" --config configs/tiny.json --steps 48 --batch-size 16
"${train[@]}" td "${common[@]}" --out "$R/td" --bc "$R/bc" --steps 16 --batch-size 16 --tau .7
"${train[@]}" awr "${common[@]}" --out "$R/awr" --bc "$R/bc" --td "$R/td" --steps 12 --batch-size 16
"${train[@]}" distill "${common[@]}" --out "$R/distill" --bc "$R/bc" --td "$R/td" --steps 8 --batch-size 8 \
    --top-k 4 --temperature .5 --child-batch-size 32
for stage in bc distill; do
    "${train[@]}" eval --data "$D" --checkpoint "$R/$stage" --device cpu --split test \
        --steps 10000 --out "$R/test-$stage"
done
"${train[@]}" infer --checkpoint "$R/distill" --device cpu --moves 'e2e4 e7e5' | tee "$R/inference.jsonl"

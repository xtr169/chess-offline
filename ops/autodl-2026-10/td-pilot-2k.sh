#!/usr/bin/env bash
# A single detached operational run; no changes to the BC release, dataset or trainer.
set -euo pipefail; umask 077
B=/root/autodl-tmp/chess-offline; P=$B/.venv/bin/python; N=td-2026-10-bc996159-pilot2k-v1
J=$B/jobs/$N; R=$B/runs/$N; C=$B/jobs/bc-auto80-v1/code; D=$B/data/bc-suffix-2026-10-50m-fixedval-v1; K=$B/runs/bc-2026-10-30m/last.pt
BC=6daecd148cc3a9ac06f68e70f8d4c1dfec36beedb219c2ee47fafaa471812ab2; DATA=04b54cc17951ebac79b5486feab63206dfdc869e9bebbcc1ca3bc0e2ae848c45
export TZ=Asia/Shanghai PYTHONPATH="$C" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
unset PYTHONOPTIMIZE
cd -- "$C"
# The deployer reserved J; this second reservation prevents accidental resubmission.
mkdir -m 700 -- "$J/once"; test ! -e "$R"; test ! -L "$R"; mkdir -m 700 -- "$R"
phase(){ printf '%s\n' "$1" >"$J/.status.$$"; mv -T "$J/.status.$$" "$J/status"; printf '%s %s\n' "$(date -Is)" "$1" | tee -a "$J/events"; }
trap 'rc=$?; if ((rc)); then phase "FAILED exit=$rc"; fi' EXIT
phase PREFLIGHT; echo "$$" >"$J/pid"
test "$(<"$B/jobs/bc-auto80-v1/status")" = SUFFIX_COMPLETE
test "$(git rev-parse HEAD)" = 433c9afcb9eb0a32b82aa008857c8a38694b526b; test -z "$(git status --porcelain)"
printf '%s  %s\n%s  %s\n' "$BC" "$K" "$DATA" "$D/manifest.json" | sha256sum -c -
# Use the unmodified held-out evaluator. Add the distribution of actual scalar predictions
# (mean alone cannot distinguish sharp symmetric predictions from a collapse to zero).
eval_fixed(){ "$P" - "$1" "$2" "$3" "$4" "$D" "$DATA" "$BC" <<'PY'
import json, sys, torch
from types import SimpleNamespace
from offchess.train import Shards, _network, _runtime, _same_data, evaluate
path, dest, stage, step, directory, data_sha, bc_sha = sys.argv[1:]
d = Shards(directory); assert d.digest == data_sha and len(d.splits['val']) == 8 and not d.splits['test']
s = torch.load(path, map_location='cpu', mmap=True, weights_only=True); _same_data(s, d)
assert (s['stage'], s['step']) == (stage, int(step))
if stage == 'td': assert s['parents']['bc']['sha256'] == bc_sha and s['parents']['bc']['step'] == 996159 and s['ema'] is not None
dev, amp = _runtime(SimpleNamespace(device='cuda:0', amp='bf16', threads=2)); net = _network(s['model_config'], s['model'], dev).eval(); del s
samples = []
hook = net.register_forward_hook(lambda model, args, out: samples.append(out['value'].detach().float().reshape(-1).cpu()))
m = evaluate(net, d, 'val', batch_size=256, steps=128, device=dev, amp=amp)
hook.remove(); v = torch.cat(samples); assert len(v) == m['positions'] == 32317 and torch.isfinite(v).all() and m['known_wdl'] > 0
m.update(stage=stage, step=int(step), dataset_sha256=d.digest, value_std_all=v.std(unbiased=False).item(), value_abs_lt_0_1_all=(v.abs()<0.1).float().mean().item())
with open(dest, 'x') as f: json.dump(m, f, allow_nan=False, sort_keys=True); f.write('\n')
print(stage, step, {k:m[k] for k in ('positions','known_wdl','ends','untrusted_ends','value_mae','end_value_mae','wdl_nll','policy_top1','policy_nll','value_std_all','value_abs_lt_0_1_all')}, flush=True)
PY
}
phase BC_BASELINE; eval_fixed "$K" "$J/baseline.json" bc 996159
phase TD_TRAINING
"$P" -u -m offchess.train td --bc "$K" --data "$D" --out "$R" --device cuda:0 --amp bf16 --threads 2 --batch-size 256 --seed 42 --lr 3e-5 --weight-decay .01 --tau .7 --ema-decay .99 --steps 2000 --log-every 25 --eval-every 500 --eval-steps 128 --save-every 500 --tensorboard >"$J/train.log" 2>&1
phase TD_FINAL_EVAL; eval_fixed "$R/last.pt" "$J/final.json" td 2000
printf '%s  %s\n' "$BC" "$K" | sha256sum -c -; sha256sum "$R/last.pt" >"$J/td.sha256"; phase DONE

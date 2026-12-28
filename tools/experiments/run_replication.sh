#!/usr/bin/env bash
# Full replication grid: {T0,T2,T3,T5} x {gpt4omini,claude_haiku45,gemini36flash}
# x {knecht_klas12b,glasgow_s50}. LLM runs first (per model in parallel),
# then per-model twins (CPU).
set -u
cd "$(dirname "$0")/../.."
set -a; . ./.env; set +a
export PYTHONHASHSEED=0
PY=.venv_linux/bin/python

for ds in knecht_klas12b glasgow_s50; do
  for arch in T0 T2 T3 T5; do
    for m in gpt4omini claude_haiku45 gemini36flash; do
      $PY tools/experiments/run_bench_arch.py --arch $arch --dataset $ds --scorer $m &
    done
    wait
    for m in gpt4omini claude_haiku45 gemini36flash; do
      $PY tools/experiments/run_bench_arch.py --arch $arch --dataset $ds --scorer twin:$m &
    done
    wait
  done
done
echo "=== replication grid complete ==="

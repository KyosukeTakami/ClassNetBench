#!/usr/bin/env bash
# Open-weight replication: headline cells (T0/T2/T3) x klas12b x seeds 0,1
# with Qwen3-32B on node2 vLLM. Independent runs launched concurrently so the
# vLLM server batches requests (single-request latency is high, throughput is
# not). Twins (CPU) run after.
set -u
cd "$(dirname "$0")/../.."
export PYTHONHASHSEED=0
PY=.venv_linux/bin/python
DS=knecht_klas12b
echo "[$(date)] launching open-weight LLM cells (concurrent for vLLM batching)"
for arch in T0 T2 T3; do
  for seed in 0 1; do
    $PY tools/experiments/run_bench_arch.py --arch $arch --dataset $DS \
        --scorer qwen3_32b --seeds $seed --max_tokens 1024 \
        > results/experiments/bench_runs/log_ow_${arch}_${DS}_s${seed}.txt 2>&1 &
  done
done
wait
echo "[$(date)] LLM cells done; fallback rates:"
for f in results/experiments/bench_runs/T*_qwen3_32b_llm_${DS}/seed*/fallback_rate.txt; do
  echo "  $(echo $f|sed 's|results/experiments/bench_runs/||'): $(cat $f)"
done
echo "[$(date)] twins (CPU):"
for arch in T0 T2 T3; do
  $PY tools/experiments/run_bench_arch.py --arch $arch --dataset $DS \
      --scorer twin:qwen3_32b --seeds 0,1 --max_tokens 1024 &
done
wait
echo "=== open-weight replication complete ==="

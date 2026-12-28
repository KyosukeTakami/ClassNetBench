#!/usr/bin/env bash
# Open-weight replication, sparse side of the regime boundary: T0/T2/T3 x
# glasgow_s50 x seeds 0,1 with Qwen3-32B (node2 vLLM). Concurrent LLM cells
# (vLLM batches), then CPU twins. Mirrors run_openweight.sh (klas12b).
set -u
cd "$(dirname "$0")/../.."
export PYTHONHASHSEED=0
PY=.venv_linux/bin/python
DS=glasgow_s50
echo "[$(date)] launching s50 open-weight LLM cells"
for arch in T0 T2 T3; do for seed in 0 1; do
  $PY tools/experiments/run_bench_arch.py --arch $arch --dataset $DS --scorer qwen3_32b \
      --seeds $seed --max_tokens 2048 > results/experiments/bench_runs/log_ow_${arch}_${DS}_s${seed}.txt 2>&1 &
done; done
wait
echo "[$(date)] LLM cells done; fallback:"
for f in results/experiments/bench_runs/T*_qwen3_32b_llm_${DS}/seed*/fallback_rate.txt; do
  echo "  $(echo $f|sed 's|results/experiments/bench_runs/||'): $(cat $f)"; done
# refresh empirical score distribution with s50 decisions included
$PY - <<'PY'
import glob, json, pandas as pd
sc=[]
for p in glob.glob("results/experiments/bench_runs/T*_qwen3_32b_llm_*/seed*/interaction_log.csv"):
    d=pd.read_csv(p); sc+=[round(float(x),3) for x in d["score"].dropna()]
json.dump(sc, open("experiments/twin_score_dist_qwen3_32b.json","w")); print("score dist n =", len(sc))
PY
echo "[$(date)] twins"
for arch in T0 T2 T3; do
  $PY tools/experiments/run_bench_arch.py --arch $arch --dataset $DS --scorer twin:qwen3_32b --seeds 0,1 --max_tokens 2048 &
done; wait
echo "=== s50 open-weight replication complete ==="

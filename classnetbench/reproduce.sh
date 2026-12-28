#!/usr/bin/env bash
# ClassNetBench one-command reproduction (CPU only; no API keys required).
# 1. fetch public data  2. targets + conditional references per dataset
# 3. twin-architecture smoke on public data  4. mechanism-recovery validation
set -eu
cd "$(dirname "$0")/.."
export PYTHONHASHSEED=0
PY=${PY:-.venv_linux/bin/python}

echo "== [1/4] fetching public datasets =="
./classnetbench/fetch.sh

echo "== [2/4] targets + conditional references =="
$PY classnetbench/run_bench.py --dataset glasgow_s50 --nrep 100
$PY classnetbench/run_bench.py --dataset knecht_klas12b --nrep 100
$PY classnetbench/run_bench.py --dataset synthetic_full --nrep 100

echo "== [3/4] twin-architecture smoke (T0 on s50) =="
$PY classnetbench/bench_sim.py --dataset glasgow_s50 --arch T0 \
    --scorer random --seeds 0,1,2
$PY classnetbench/run_bench.py --dataset glasgow_s50 --nrep 50 \
    --runs "results/experiments/bench_runs/glasgow_s50_T0_random/seed*" \
    --runs_label T0_twin

echo "== [4/4] mechanism-recovery validation (self-audit) =="
$PY tools/experiments/mechanism_recovery.py

echo "== reproduction complete =="

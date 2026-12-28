#!/usr/bin/env bash
# Run surface-form probe cells for one model, with cell-level parallelism.
# Usage: tools/experiments/run_grid.sh <model_key> [parallel=4] [N=320]
# Cells: {classroom_id,numeric,alpha2,hex8} x L{10,30,60} + {names_en,names_ja} x L{10,30}
# Skips cells whose output CSV already exists with the full N rows.
set -u
cd "$(dirname "$0")/../.."
set -a; . ./.env; set +a
export PYTHONHASHSEED=0
PY=.venv_linux/bin/python
MODEL=$1; PAR=${2:-4}; N=${3:-320}

CELLS=()
for f in classroom_id numeric alpha2 hex8; do
  for L in 10 30 60; do CELLS+=("$f $L"); done
done
for f in names_en names_ja; do
  for L in 10 30; do CELLS+=("$f $L"); done
done

run_cell () {
  local fmt=$1 L=$2
  local out="results/experiments/surface_form/decisions_${MODEL}_${fmt}_L${L}.csv"
  if [ -f "$out" ] && [ "$(($(wc -l < "$out") - 1))" -ge "$N" ]; then
    echo "[skip] $out complete"; return 0
  fi
  $PY tools/experiments/surface_form_probe.py --model "$MODEL" --format "$fmt" \
      --L "$L" --N "$N" > "results/experiments/surface_form/log_${MODEL}_${fmt}_L${L}.txt" 2>&1
  tail -1 "results/experiments/surface_form/log_${MODEL}_${fmt}_L${L}.txt"
}

mkdir -p results/experiments/surface_form
i=0
for cell in "${CELLS[@]}"; do
  run_cell $cell &
  i=$((i+1))
  if [ $((i % PAR)) -eq 0 ]; then wait; fi
done
wait
echo "=== ${MODEL}: all cells done ==="

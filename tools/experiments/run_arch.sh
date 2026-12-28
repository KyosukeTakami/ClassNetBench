#!/usr/bin/env bash
# ws2 architecture runs.
# Usage: tools/experiments/run_arch.sh <arch:T0..T5> <scorer:llm|twin|twinemp|llmperm> [seeds="0 1 2 3 4"]
#   twinemp: scale-matched twin (empirical scores for every arch; see scale_matched_twin.py)
#   llm : gpt-4o-mini with the arch's twin-calibrated params
#   twin: random-score twin. For variable-mode archs the twin is VOLUME-MATCHED:
#         per-decision counts drawn from the arch's LLM runs (must exist first);
#         scores drawn from the frozen empirical LLM score distribution.
# Outputs: results/experiments/arch_runs/{arch}_{scorer}_{class}/seed{s}/
set -u
cd "$(dirname "$0")/../.."
set -a; . ./.env; set +a
export PYTHONHASHSEED=0 PYTHONPATH=src
PY=.venv_linux/bin/python
ARCH=$1; SCORER=$2; SEEDS=${3:-"0 1 2 3 4"}
SDIST=experiments/twin_score_dist_gpt4omini.json

run_one () {
  local c=$1 seed=$2
  local outdir="results/experiments/arch_runs/${ARCH}_${SCORER}_${c}/seed${seed}"
  if [ -f "$outdir/metrics.json" ]; then echo "[skip] $outdir"; return 0; fi
  mkdir -p "$outdir"
  local best="results/experiments/arch_calib/${ARCH}_${c}/best_params.json"
  local extra=""
  if [ "$SCORER" = "llm" ]; then
    local prov="--llm.provider openai --llm.model gpt-4o-mini --llm.max_tokens 512"
  elif [ "$SCORER" = "llmperm" ]; then
    local prov="--llm.provider openai --llm.model gpt-4o-mini --llm.max_tokens 512"
    extra="--param.llm_id_permute 1"
  else
    local prov="--llm.provider random"
    local mode
    mode=$($PY -c "import json;print(json.load(open('$best')).get('choice_mode','topk'))")
    if [ "$SCORER" = "twinemp" ]; then
      # scale-matched twin: empirical scores for every architecture
      extra="--param.twin_score_dist_file $SDIST"
    fi
    if [ "$mode" = "variable" ]; then
      # volume-matched counts pooled from this arch's LLM runs for this class
      local cf="results/experiments/arch_runs/counts_${ARCH}_${c}.json"
      if [ ! -f "$cf" ]; then
        $PY - "$ARCH" "$c" "$cf" <<'EOF'
import glob, json, sys
import pandas as pd
arch, c, out = sys.argv[1:4]
counts = []
for p in glob.glob(f"results/experiments/arch_runs/{arch}_llm_{c}/seed*/decision_counts.csv"):
    counts += pd.read_csv(p)["n_chosen"].astype(int).tolist()
assert counts, f"no LLM decision counts for {arch} {c} — run llm first"
json.dump(counts, open(out, "w"))
EOF
      fi
      extra="--param.twin_counts_file $cf --param.twin_score_dist_file $SDIST"
    fi
  fi
  $PY src/simulate.py \
    --nodes "data_sna/${c}_traits.csv" --edges "data_sna/${c}_edges.csv" \
    --outdir "$outdir" --T 20 --seed "$seed" --init_graph empty \
    --use_best "$best" $prov $extra > "$outdir/run.log" 2>&1
  local rc=$?
  local fb
  fb=$($PY - "$outdir/interaction_log.csv" <<'EOF'
import sys, pandas as pd
try:
    df = pd.read_csv(sys.argv[1])
    print(f"{df['llm_fallback'].mean():.4f}")
except Exception:
    print("NA")
EOF
)
  echo "$fb" > "$outdir/fallback_rate.txt"
  echo "[done] ${ARCH} ${SCORER} ${c} seed${seed} rc=${rc} fallback=${fb}"
}

for seed in $SEEDS; do
  for c in A B C D; do
    run_one "$c" "$seed" &
  done
  wait
done
echo "=== ${ARCH} ${SCORER}: complete ==="

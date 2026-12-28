# classnetbench/bench_sim.py
"""
Run a ws2 architecture on a ClassNetBench dataset (twin or LLM scorer).

Smoke-level driver for the gate; per-dataset twin calibration plugs in later
by pointing --params at a calibrated best_params.json.

Usage:
  PYTHONHASHSEED=0 python classnetbench/bench_sim.py \
      --dataset glasgow_s50 --arch T0 --scorer random --seeds 0,1,2
"""
import argparse
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in ["classnetbench", "src", os.path.join("tools", "experiments")]:
    sys.path.insert(0, os.path.join(ROOT, p))

from datasets import load  # noqa: E402
from simulate import run_simulate  # noqa: E402
from llm_agent import LLMConfig  # noqa: E402
from arch_defs import ARCHS  # noqa: E402

DEFAULT_EDGE = {"alpha": 1.0, "p_new": 0.1, "weight_rule": "rank",
                "add_if_absent": 1, "top_k": 3, "select_threshold": 0.7,
                "quota_mu": 1.5, "quota_sigma": 0.6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--arch", default="T0")
    ap.add_argument("--scorer", default="random")  # random|openai model handled upstream
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--params", default=None, help="best_params.json (optional)")
    args = ap.parse_args()

    ds = load(args.dataset)
    params = dict(DEFAULT_EDGE)
    params.update(ARCHS[args.arch])
    if params.get("choice_mode") == "variable":
        params["twin_score_dist_file"] = os.path.join(
            ROOT, "experiments/twin_score_dist_gpt4omini.json")
    if args.params:
        with open(args.params) as f:
            params.update(json.load(f))

    for seed in [int(s) for s in args.seeds.split(",")]:
        outdir = os.path.join(ROOT, "results/experiments/bench_runs",
                              f"{args.dataset}_{args.arch}_{args.scorer}",
                              f"seed{seed}")
        os.makedirs(outdir, exist_ok=True)
        run_simulate(nodes=ds["nodes"], observed_edges=ds["edges"],
                     outdir=outdir, T=args.T, params=params, seed=seed,
                     llm_cfg=LLMConfig(provider=args.scorer, seed=seed),
                     init_graph="empty")
        e = pd.read_csv(os.path.join(outdir, "edges_sim.csv"))
        print(f"[{args.dataset} {args.arch} {args.scorer} seed{seed}] "
              f"edges={len(e)}")


if __name__ == "__main__":
    main()

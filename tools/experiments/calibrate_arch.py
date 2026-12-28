# tools/experiments/calibrate_arch.py
"""
Twin-based calibration for ws2 architectures (design §5).

Per (architecture, classroom): random search (--trials x --reps) over the
architecture's parameter space, simulating with the architecture's
RANDOM-SCORE TWIN (provider='random', neutral volume prior in variable mode)
— no API calls. Objective: SFI-6 vs the classroom targets, identical to the
CaEAI calibration objective.

Fairness by construction: every architecture is calibrated by the same
procedure on its own twin; none is tuned on LLM behavior.

Usage:
  PYTHONHASHSEED=0 python tools/experiments/calibrate_arch.py \
      --archs T0,T1,T2,T3,T4,T5 --classes A,B,C,D --trials 100 --reps 3 --nproc 8

Output: results/experiments/arch_calib/{arch}_{class}/best_params.json (+ leaderboard.csv)
"""
import argparse
import json
import os
import random
import sys
import tempfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools", "experiments"))
assert os.environ.get("PYTHONHASHSEED") == "0"

from simulate import run_simulate  # noqa: E402
from metrics import compute_basic_metrics, sfi_distance  # noqa: E402
from llm_agent import LLMConfig  # noqa: E402
from arch_defs import sample_params  # noqa: E402

T_SIM = 20


def eval_trial(task):
    arch, c, trial_idx, params, reps = task
    nodes = pd.read_csv(os.path.join(ROOT, f"data_sna/{c}_traits.csv"))
    edges = pd.read_csv(os.path.join(ROOT, f"data_sna/{c}_edges.csv"))
    with open(os.path.join(ROOT, f"targets_{c}.json")) as f:
        targets = json.load(f)
    with open(os.path.join(ROOT, "config/sfi_weights.json")) as f:
        weights = json.load(f)

    losses = []
    for rep in range(reps):
        with tempfile.TemporaryDirectory() as td:
            run_simulate(nodes=nodes, observed_edges=edges, outdir=td,
                         T=T_SIM, params=params, seed=1000 + rep,
                         llm_cfg=LLMConfig(provider="random", seed=1000 + rep),
                         init_graph="empty")
            sim_edges = pd.read_csv(os.path.join(td, "edges_sim.csv"))
            if sim_edges.empty:
                losses.append(10.0)  # degenerate config (e.g. add_if_absent=0
                continue             # from an empty graph): hard penalty
            m = compute_basic_metrics(nodes, sim_edges,
                                      log_path=os.path.join(td, "interaction_log.csv"))
            loss = sfi_distance(m, targets, weights)
            losses.append(loss if np.isfinite(loss) else 10.0)
    return {"arch": arch, "class": c, "trial": trial_idx,
            "loss": float(np.mean(losses)), **params}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", default="T0,T1,T2,T3,T4,T5")
    ap.add_argument("--classes", default="A,B,C,D")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--nproc", type=int, default=8)
    args = ap.parse_args()

    score_dist_file = os.path.join(ROOT, "experiments/twin_score_dist_gpt4omini.json")
    tasks = []
    for arch in args.archs.split(","):
        for c in args.classes.split(","):
            rng = random.Random(hash((arch, c)) % 10 ** 6)
            for t in range(args.trials):
                p = sample_params(arch, rng)
                if p.get("choice_mode") == "variable":
                    # threshold acts on score magnitudes -> twin must score on
                    # the LLM's empirical scale (see design; ws3 probe data)
                    p["twin_score_dist_file"] = score_dist_file
                tasks.append((arch, c, t, p, args.reps))

    with Pool(args.nproc) as pool:
        rows = pool.map(eval_trial, tasks)

    df = pd.DataFrame(rows)
    outroot = os.path.join(ROOT, "results/experiments/arch_calib")
    for (arch, c), sub in df.groupby(["arch", "class"]):
        d = os.path.join(outroot, f"{arch}_{c}")
        os.makedirs(d, exist_ok=True)
        sub.sort_values("loss").to_csv(os.path.join(d, "leaderboard.csv"), index=False)
        best = sub.sort_values("loss").iloc[0].drop(
            ["arch", "class", "trial", "loss"]).to_dict()
        # json-serializable types
        best = {k: (v if not isinstance(v, (np.integer, np.floating))
                    else v.item()) for k, v in best.items()
                if v is not None and v == v}
        with open(os.path.join(d, "best_params.json"), "w") as f:
            json.dump(best, f, indent=2)
        print(f"{arch} {c}: best twin SFI-6 = {sub['loss'].min():.4f}  {best}")


if __name__ == "__main__":
    main()

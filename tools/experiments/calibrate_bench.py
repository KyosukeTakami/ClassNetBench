# tools/experiments/calibrate_bench.py
"""
Twin-based architecture calibration on ClassNetBench public datasets
(replication workstream: critical cells {T0, T2, T3, T5}).

Same protocol as calibrate_arch.py (in-vivo), generalized: dataset loaders,
dataset trait_keys, focal-trait coupling component. Objective = the same
6-component weighted error (KS, density, modularity, r(focal,deg),
isolation, directed reciprocity) with the in-vivo weights.

Usage:
  PYTHONHASHSEED=0 python tools/experiments/calibrate_bench.py \
      --datasets knecht_klas12b,glasgow_s50 --archs T0,T2,T3,T5 \
      --trials 100 --reps 3 --nproc 8

Output: results/experiments/bench_calib/{arch}_{dataset}/best_params.json
        (mirrored to experiments/bench_calib/ for tracking)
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
import networkx as nx

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in ["src", "tools", "classnetbench", os.path.join("tools", "experiments")]:
    sys.path.insert(0, os.path.join(ROOT, p))
assert os.environ.get("PYTHONHASHSEED") == "0"

from simulate import run_simulate  # noqa: E402
from llm_agent import LLMConfig  # noqa: E402
from metrics import compute_directed_reciprocity  # noqa: E402
from datasets import load  # noqa: E402
from run_null_baselines import undirected_edge_set  # noqa: E402
from run_conditional_eval import graph_components  # noqa: E402
from arch_defs import sample_params  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402

T_SIM = 20
WEIGHTS = {"ks_degree": 1.0, "density": 1.0, "modularity": 1.0,
           "r_focal": 1.0, "isolation": 0.5, "reciprocity": 0.5}

_DS_CACHE = {}


def get_ds(name):
    if name not in _DS_CACHE:
        ds = load(name)
        ids = ds["nodes"]["student_id"].tolist()
        eset = undirected_edge_set(ds["edges"])
        G = nx.Graph(); G.add_nodes_from(ids); G.add_edges_from(eset)
        obs = graph_components(G, ds["nodes"], focal=ds["focal_trait"])
        pairs = set(zip(ds["edges"]["source"].astype(str),
                        ds["edges"]["target"].astype(str)))
        recip = (sum((b, a) in pairs for a, b in pairs) / len(pairs)
                 if pairs else 0.0)
        n = len(ids)
        ds["_obs"] = obs
        ds["_obs_density"] = 2 * G.number_of_edges() / (n * (n - 1))
        ds["_obs_recip"] = recip
        _DS_CACHE[name] = ds
    return _DS_CACHE[name]


def loss_for(ds, edges_df, log_path):
    ids = ds["nodes"]["student_id"].tolist()
    if edges_df.empty:
        return 10.0
    G = nx.Graph(); G.add_nodes_from(ids)
    for r in edges_df.itertuples():
        G.add_edge(r.source, r.target)
    sim = graph_components(G, ds["nodes"], focal=ds["focal_trait"])
    obs = ds["_obs"]
    n = len(ids)
    dens = 2 * G.number_of_edges() / (n * (n - 1))
    ks = ks_2samp(sim["degree_list"], obs["degree_list"]).statistic
    rec = compute_directed_reciprocity(log_path)
    loss = (WEIGHTS["ks_degree"] * ks
            + WEIGHTS["density"] * abs(dens - ds["_obs_density"])
            + WEIGHTS["modularity"] * abs(sim["modularity"] - obs["modularity"])
            + WEIGHTS["r_focal"] * abs(sim["r_E_deg"] - obs["r_E_deg"])
            + WEIGHTS["isolation"] * abs(sim["isolation"] - obs["isolation"])
            + WEIGHTS["reciprocity"] * abs(rec - ds["_obs_recip"]))
    return loss if np.isfinite(loss) else 10.0


def eval_trial(task):
    arch, dsname, trial_idx, params, reps = task
    ds = get_ds(dsname)
    params = dict(params)
    params["trait_keys"] = ds["traits"]
    if params.get("choice_mode") == "variable":
        params["twin_score_dist_file"] = os.path.join(
            ROOT, "experiments/twin_score_dist_gpt4omini.json")
    losses = []
    for rep in range(reps):
        with tempfile.TemporaryDirectory() as td:
            run_simulate(nodes=ds["nodes"], observed_edges=ds["edges"],
                         outdir=td, T=T_SIM, params=params, seed=1000 + rep,
                         llm_cfg=LLMConfig(provider="random", seed=1000 + rep),
                         init_graph="empty")
            e = pd.read_csv(os.path.join(td, "edges_sim.csv"))
            losses.append(loss_for(ds, e, os.path.join(td, "interaction_log.csv")))
    return {"arch": arch, "dataset": dsname, "trial": trial_idx,
            "loss": float(np.mean(losses)),
            **{k: v for k, v in params.items() if k != "trait_keys"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="knecht_klas12b,glasgow_s50")
    ap.add_argument("--archs", default="T0,T2,T3,T5")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--nproc", type=int, default=8)
    args = ap.parse_args()

    tasks = []
    for arch in args.archs.split(","):
        for dsname in args.datasets.split(","):
            rng = random.Random(hash((arch, dsname)) % 10 ** 6)
            for t in range(args.trials):
                tasks.append((arch, dsname, t, sample_params(arch, rng),
                              args.reps))

    with Pool(args.nproc) as pool:
        rows = pool.map(eval_trial, tasks)

    df = pd.DataFrame(rows)
    for (arch, dsname), sub in df.groupby(["arch", "dataset"]):
        for outroot in ["results/experiments/bench_calib", "experiments/bench_calib"]:
            d = os.path.join(ROOT, outroot, f"{arch}_{dsname}")
            os.makedirs(d, exist_ok=True)
            sub.sort_values("loss").to_csv(
                os.path.join(d, "leaderboard.csv"), index=False)
            best = sub.sort_values("loss").iloc[0].drop(
                ["arch", "dataset", "trial", "loss"]).to_dict()
            best = {k: (v.item() if isinstance(v, (np.integer, np.floating))
                        else v) for k, v in best.items()
                    if v is not None and v == v}
            with open(os.path.join(d, "best_params.json"), "w") as f:
                json.dump(best, f, indent=2)
        print(f"{arch} {dsname}: best twin loss = {sub['loss'].min():.4f}")


if __name__ == "__main__":
    main()

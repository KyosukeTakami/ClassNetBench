# classnetbench/run_bench.py
"""
One-command ClassNetBench evaluation on a dataset.

Computes observed targets, generates density-conditioned references
(conditional ER, degree-preserving diagnostic, trait-logit), and optionally
evaluates simulation run directories against them, component-wise.

Usage:
  PYTHONHASHSEED=0 python classnetbench/run_bench.py --dataset glasgow_s50
  ... --runs "results/experiments/bench_runs/s50_T0_twin/seed*"   (optional)

Outputs: results/experiments/bench/{dataset}/
  targets.json, reference_eval.csv (+ run_eval.csv if --runs given)
"""
import argparse
import glob as globmod
import json
import os
import sys

import numpy as np
import pandas as pd
import networkx as nx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "classnetbench"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "src"))

from datasets import load  # noqa: E402
from run_null_baselines import undirected_edge_set, sample_er, sample_config, TraitLogit  # noqa: E402
from run_conditional_eval import (graph_components, component_errors,  # noqa: E402
                                  project_topm, sample_traitlogit_m)


def directed_reciprocity(edges: pd.DataFrame) -> float:
    pairs = set(zip(edges["source"].astype(str), edges["target"].astype(str)))
    if not pairs:
        return 0.0
    return sum((b, a) in pairs for a, b in pairs) / len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--nrep", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", default=None,
                    help="glob of run dirs containing edges_sim.csv")
    ap.add_argument("--runs_label", default="sim")
    args = ap.parse_args()

    ds = load(args.dataset)
    nodes, edges, focal = ds["nodes"], ds["edges"], ds["focal_trait"]
    ids = nodes["student_id"].tolist()
    eset = undirected_edge_set(edges)
    G_obs = nx.Graph(); G_obs.add_nodes_from(ids); G_obs.add_edges_from(eset)
    m_obs = G_obs.number_of_edges()
    obs_c = graph_components(G_obs, nodes, focal=focal)

    outdir = os.path.join(ROOT, "results/experiments/bench", args.dataset)
    os.makedirs(outdir, exist_ok=True)
    targets = {"n_nodes": len(ids), "n_edges_undirected": m_obs,
               "density": 2 * m_obs / (len(ids) * (len(ids) - 1)),
               "modularity": obs_c["modularity"],
               "r_focal_degree": obs_c["r_E_deg"], "focal_trait": focal,
               "clustering": obs_c["clustering"],
               "assortativity": obs_c["assortativity"],
               "isolation": obs_c["isolation"],
               "reciprocity_directed": directed_reciprocity(edges),
               "meta": ds["meta"]}
    with open(os.path.join(outdir, "targets.json"), "w") as f:
        json.dump(targets, f, indent=2)

    # ---- conditional references ----
    rng = np.random.default_rng(args.seed)
    tl = TraitLogit(nodes, eset, traits=ds["traits"])
    rows = []
    for rep in range(args.nrep):
        for name, G in [("er", sample_er(ids, m_obs, rng)),
                        ("config", sample_config(G_obs, rng)),
                        ("traitlogit", sample_traitlogit_m(tl, m_obs, rng))]:
            cc = graph_components(G, nodes, focal=focal)
            rows.append({"model": name, "rep": rep,
                         **component_errors(cc, obs_c)})
    ref = pd.DataFrame(rows)
    ref.to_csv(os.path.join(outdir, "reference_eval.csv"), index=False)

    # ---- optional: evaluate provided simulation runs ----
    if args.runs:
        rrows = []
        for d in sorted(globmod.glob(os.path.join(ROOT, args.runs))):
            f = os.path.join(d, "edges_sim.csv")
            if not os.path.isfile(f):
                continue
            e = pd.read_csv(f)
            G = project_topm(e, m_obs, ids)
            cc = graph_components(G, nodes, focal=focal)
            rrows.append({"model": args.runs_label, "rep": os.path.basename(d),
                          "n_kept": G.number_of_edges(),
                          **component_errors(cc, obs_c)})
        pd.DataFrame(rrows).to_csv(os.path.join(outdir, "run_eval.csv"),
                                   index=False)
        print(f"evaluated {len(rrows)} runs")

    comp = ["ks_degree", "d_modularity", "d_r_E_deg", "d_clustering",
            "d_assortativity", "d_isolation"]
    print(f"[{args.dataset}] n={len(ids)} m={m_obs} "
          f"dens={targets['density']:.3f} mod={targets['modularity']:.3f} "
          f"r_focal={targets['r_focal_degree']:+.3f} "
          f"clust={targets['clustering']:.3f} "
          f"recip={targets['reciprocity_directed']:.3f}")
    print("reference pooled component errors:")
    print(ref.groupby("model")[comp].mean().round(3).to_string())


if __name__ == "__main__":
    main()

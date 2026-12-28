# tools/experiments/openweight_eval.py
"""
Open-weight replication evaluation: headline cells for a locally
served open-weight model vs. its volume-matched twin and conditional ER,
per public dataset. Same component-wise, density-conditioned machinery as
bench_arch_eval.py; run-level permutation tests (mechanism_recovery.perm_p).

Usage:
  PYTHONHASHSEED=0 python tools/experiments/openweight_eval.py --model qwen3_32b
Outputs: results/experiments/bench_replication/openweight_{model}.csv (+ stdout table)
"""
import argparse
import os
import sys

import networkx as nx
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in ["src", "tools", "classnetbench", os.path.join("tools", "experiments")]:
    sys.path.insert(0, os.path.join(ROOT, p))
assert os.environ.get("PYTHONHASHSEED") == "0"

from datasets import load  # noqa: E402
from run_null_baselines import undirected_edge_set, sample_er  # noqa: E402
from run_conditional_eval import graph_components, component_errors, project_topm  # noqa: E402
from mechanism_recovery import perm_p  # noqa: E402

# headline cell -> component the certified/silent claim is about
HEADLINE = [("T0", "d_modularity"), ("T2", "d_clustering"), ("T3", "d_modularity")]
RUNS = os.path.join(ROOT, "results/experiments/bench_runs")


def cell_errors(tag, ds, ids, m, obs, seeds):
    out = []
    for s in seeds:
        f = os.path.join(RUNS, tag, f"seed{s}", "edges_sim.csv")
        if not os.path.isfile(f):
            continue
        e = pd.read_csv(f)
        if e.empty:
            Gp = nx.Graph(); Gp.add_nodes_from(ids)
        else:
            Gp = project_topm(e, m, ids)
        out.append(component_errors(
            graph_components(Gp, ds["nodes"], focal=ds["focal_trait"]), obs))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3_32b")
    ap.add_argument("--datasets", default="knecht_klas12b,glasgow_s50")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--n_er", type=int, default=100)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    rng = np.random.default_rng(0)
    rows = []
    for dsn in args.datasets.split(","):
        ds = load(dsn)
        ids = ds["nodes"]["student_id"].tolist()
        G = nx.Graph(); G.add_nodes_from(ids)
        G.add_edges_from(undirected_edge_set(ds["edges"]))
        m = G.number_of_edges()
        obs = graph_components(G, ds["nodes"], focal=ds["focal_trait"])
        er_rng = np.random.default_rng(9)
        ers = [component_errors(graph_components(
            sample_er(ids, m, er_rng), ds["nodes"], focal=ds["focal_trait"]), obs)
            for _ in range(args.n_er)]
        for arch, comp in HEADLINE:
            llm = cell_errors(f"{arch}_{args.model}_llm_{dsn}", ds, ids, m, obs, seeds)
            tw = cell_errors(f"{arch}_{args.model}_twin_{dsn}", ds, ids, m, obs, seeds)
            if not llm or not tw:
                continue
            a = [r[comp] for r in llm]; b = [r[comp] for r in tw]; e = [r[comp] for r in ers]
            p_tw, p_er = perm_p(a, b, rng), perm_p(a, e, rng)
            better_tw, better_er = np.mean(a) < np.mean(b), np.mean(a) < np.mean(e)
            if better_tw and better_er and p_tw < .05 and p_er < .05:
                verdict = "certified"
            elif p_tw >= .05:
                # not separable from its own twin: structurally silent
                # (direction reported so an underpowered trend stays visible)
                verdict = ("silent; trend LLM<twin (underpowered)" if better_tw
                           else "silent; LLM not better than twin")
            elif better_tw:
                verdict = "beats twin but not ER"
            else:
                verdict = "reversed (significantly worse than twin)"
            rows.append(dict(dataset=dsn, arch=arch, component=comp, n_seeds=len(a),
                             llm=np.mean(a), twin=np.mean(b), er=np.mean(e),
                             p_twin=p_tw, p_er=p_er, verdict=verdict))
    df = pd.DataFrame(rows)
    outd = os.path.join(ROOT, "results/experiments/bench_replication"); os.makedirs(outd, exist_ok=True)
    df.to_csv(os.path.join(outd, f"openweight_{args.model}.csv"), index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

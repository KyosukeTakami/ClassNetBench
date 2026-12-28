# tools/experiments/density_sensitivity_bench.py
"""
Density-matched sensitivity analysis for the public-data replication cells
(same logic as density_sensitivity.py; single-site run-level permutation).

For each (arch, model, dataset): m* = min distinct-edge count over that cell's
LLM and twin runs; every run is projected to m*; ER sampled at m*.
Outputs: experiments/bench_replication/density_sens_bench.csv (tests) and
         experiments/bench_replication/density_shortfall_bench.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import networkx as nx

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in ["src", "tools", "classnetbench", os.path.join("tools", "experiments")]:
    sys.path.insert(0, os.path.join(ROOT, p))
assert os.environ.get("PYTHONHASHSEED") == "0"
from datasets import load  # noqa: E402
from run_null_baselines import undirected_edge_set, sample_er  # noqa: E402
from run_conditional_eval import graph_components, component_errors, project_topm  # noqa: E402
from mechanism_recovery import perm_p  # noqa: E402

RUNS = os.path.join(ROOT, "results", "experiments", "bench_runs")
OUT = os.path.join(ROOT, "experiments", "bench_replication")
COMPONENTS = ["ks_degree", "d_modularity", "d_r_E_deg", "d_clustering", "d_assortativity", "d_isolation"]


def distinct(e):
    return len({tuple(sorted((a, b))) for a, b in zip(e["source"], e["target"])}) if not e.empty else 0


def main():
    cells = sorted({os.path.basename(d).replace("_llm_", "|") for d in glob.glob(os.path.join(RUNS, "T*_llm_*"))})
    rng = np.random.default_rng(0)
    tests, short = [], []
    ds_cache = {}
    for cell in cells:
        arch_model, dsn = cell.split("|")
        arch, model = arch_model.split("_", 1)
        if dsn not in ds_cache:
            ds = load(dsn); ids = ds["nodes"]["student_id"].tolist()
            G = nx.Graph(); G.add_nodes_from(ids); G.add_edges_from(undirected_edge_set(ds["edges"]))
            ds_cache[dsn] = (ds, ids, G.number_of_edges(), graph_components(G, ds["nodes"], focal=ds["focal_trait"]))
        ds, ids, m_obs, obs = ds_cache[dsn]
        runs = {}
        for scorer in ["llm", "twin"]:
            for f in sorted(glob.glob(os.path.join(RUNS, f"{arch}_{model}_{scorer}_{dsn}", "seed*", "edges_sim.csv"))):
                runs[(scorer, f)] = pd.read_csv(f)
        if not any(k[0] == "twin" for k in runs) or not any(k[0] == "llm" for k in runs):
            continue
        counts = {k: distinct(e) for k, e in runs.items()}
        m_star = min(m_obs, min(counts.values()))  # never denser than observed
        for (scorer, f), n in counts.items():
            short.append({"arch": arch, "model": model, "dataset": dsn, "scorer": scorer, "n_distinct": n,
                          "m_obs": m_obs, "shortfall": max(0, m_obs - n) / m_obs, "m_star": m_star})
        err = {"llm": [], "twin": []}
        for (scorer, f), e in runs.items():
            Gp = project_topm(e, m_star, ids) if not e.empty else nx.Graph()
            if e.empty:
                Gp.add_nodes_from(ids)
            err[scorer].append(component_errors(graph_components(Gp, ds["nodes"], focal=ds["focal_trait"]), obs))
        er = [component_errors(graph_components(sample_er(ids, m_star, rng), ds["nodes"], focal=ds["focal_trait"]), obs)
              for _ in range(100)]
        for comp in COMPONENTS:
            a = [r[comp] for r in err["llm"]]; b = [r[comp] for r in err["twin"]]; e_ = [r[comp] for r in er]
            tests.append({"arch": arch, "model": model, "dataset": dsn, "component": comp, "m_star": m_star,
                          "m_obs": m_obs, "n_llm": len(a), "n_twin": len(b),
                          "llm": np.mean(a), "twin": np.mean(b), "er": np.mean(e_),
                          "p_twin": perm_p(a, b, rng), "p_er": perm_p(a, e_, rng),
                          "llm_better_twin": np.mean(a) < np.mean(b)})
        print(f"[{cell}] m*={m_star} m_obs={m_obs}", flush=True)
    T = pd.DataFrame(tests); T.to_csv(os.path.join(OUT, "density_sens_bench.csv"), index=False)
    S = pd.DataFrame(short); S.to_csv(os.path.join(OUT, "density_shortfall_bench.csv"), index=False)
    pd.set_option("display.width", 230)
    key = T[T.component.isin(["d_modularity", "d_clustering", "ks_degree"])]
    print(key.round(3).to_string(index=False))
    print("\nshortfall by arch x scorer:"); print(S.groupby(["arch", "scorer"])["shortfall"].agg(["mean", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()

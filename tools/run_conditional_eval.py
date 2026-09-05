# tools/run_conditional_eval.py
"""
Conditional structural validity evaluation (reviewer point 1).

Rationale: the unconditional comparison gives nulls the observed edge count m
while ABMs must estimate it -- an asymmetry that favors the nulls on the
density component and couples other components to the density error.
Here EVERY model is conditioned on the observed m:

  - ABM/LLM runs : the weighted simulated graph is projected onto its
                   m_obs strongest edges (ties broken deterministically by
                   (weight desc, edge key)); if a run produced fewer than
                   m_obs edges, all its edges are kept and the shortfall is
                   recorded (`n_kept`).
  - ER            : G(n, m_obs)  -- now a genuinely fair chance baseline.
  - config        : degree-preserving rewiring (diagnostic control only:
                   conditions on the full degree sequence, not a competitor).
  - traitlogit    : fitted dyadic logistic, sampled with exactly m_obs edges.

Density is exact by construction for all models, so the evaluation asks:
  "Given the correct classroom size and density, does the model produce the
   remaining structure?"

Components (all density-free), each |sim - obs|:
  ks_degree, modularity, r_extraversion_degree, isolation,
  clustering (average clustering coefficient), assortativity (degree).

Outputs:
  results/paper/conditional/conditional_eval.csv   (one row per run/rep)
  results/paper/conditional/conditional_summary.csv

Usage:
  PYTHONHASHSEED=0 python tools/run_conditional_eval.py --nrep 100 --seed 0
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import networkx as nx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from scipy.stats import ks_2samp, pearsonr  # noqa: E402
from run_null_baselines import (load_class, undirected_edge_set,  # noqa: E402
                                sample_er, sample_config, TraitLogit)

CLASSES = ["A", "B", "C", "D"]

SIM_RUNS = {
    "rule":            "sim_rule_{c}",
    "random_score":    "sim_random_score_{c}",
    "gpt4omini":       "sim_llm_{c}",
    "gpt54nano":       "sim_gpt54nano_{c}",
    "gpt54mini":       "sim_gpt54mini_{c}",
    "gpt54":           "sim_gpt54_{c}",
    "claude_haiku45":  "sim_claude_haiku45_{c}",
    "claude_sonnet5":  "sim_claude_sonnet5_{c}",
    "gemini36flash":   "sim_gemini36flash_{c}",
    "traitaware_mini": "sim_traitaware_mini_{c}",
    "idperm_mini":     "sim_idperm_mini_{c}",   # optional (ID permutation control)
    "abl_persona":     "sim_abl_persona_mini_{c}",   # no persona: self_id + bare IDs only
    "abl_climate":     "sim_abl_climate_mini_{c}",
    "abl_both":        "sim_abl_both_mini_{c}",   # ID-only: no trait info at all
}


def graph_components(G: nx.Graph, nodes: pd.DataFrame, focal: str = "BFI_E_z"):
    """Density-free structural components of an undirected graph."""
    deg = dict(G.degree())
    nodes = nodes.copy()
    nodes["deg"] = nodes["student_id"].map(deg).fillna(0)
    deg_list = nodes["deg"].to_numpy(dtype=float)

    try:
        from networkx.algorithms.community import greedy_modularity_communities
        comms = list(greedy_modularity_communities(G))
        modularity = (nx.algorithms.community.quality.modularity(G, comms)
                      if len(comms) > 1 else 0.0)
    except Exception:
        modularity = float("nan")

    iso = float((nodes["deg"] == 0).mean())

    x = nodes[focal].fillna(0.0).to_numpy(dtype=float)
    r = 0.0
    if np.nanstd(x) > 1e-12 and np.nanstd(deg_list) > 1e-12:
        try:
            r_tmp, _ = pearsonr(x, deg_list)
            if np.isfinite(r_tmp):
                r = float(r_tmp)
        except Exception:
            pass

    clust = float(nx.average_clustering(G)) if G.number_of_edges() > 0 else 0.0
    try:
        assort = float(nx.degree_assortativity_coefficient(G))
        if not np.isfinite(assort):
            assort = 0.0
    except Exception:
        assort = 0.0

    return {"degree_list": deg_list.tolist(), "modularity": modularity,
            "isolation": iso, "r_E_deg": r, "clustering": clust,
            "assortativity": assort}


def component_errors(sim_c, obs_c):
    ks = ks_2samp(sim_c["degree_list"], obs_c["degree_list"]).statistic \
        if sim_c["degree_list"] and obs_c["degree_list"] else 1.0
    return {
        "ks_degree": float(ks),
        "d_modularity": abs(sim_c["modularity"] - obs_c["modularity"]),
        "d_r_E_deg": abs(sim_c["r_E_deg"] - obs_c["r_E_deg"]),
        "d_isolation": abs(sim_c["isolation"] - obs_c["isolation"]),
        "d_clustering": abs(sim_c["clustering"] - obs_c["clustering"]),
        "d_assortativity": abs(sim_c["assortativity"] - obs_c["assortativity"]),
        "raw_modularity": sim_c["modularity"],
        "raw_r_E_deg": sim_c["r_E_deg"],
        "raw_clustering": sim_c["clustering"],
        "raw_assortativity": sim_c["assortativity"],
    }


def sample_traitlogit_m(tl, m, rng):
    """Sample exactly m dyads with inclusion probability proportional to the
    fitted p_ij (weighted sampling without replacement, Efraimidis–Spirakis
    keys). Conditions the trait-logit null on the observed edge count."""
    u = rng.random(len(tl.pairs))
    keys = np.log(np.clip(u, 1e-300, None)) / np.clip(tl.p, 1e-12, None)
    idx = np.argsort(keys)[-m:]
    G = nx.Graph()
    G.add_nodes_from(tl.ids)
    for i in idx:
        a, b = tl.pairs[i]
        G.add_edge(a, b)
    return G


def project_topm(edges: pd.DataFrame, m: int, node_ids) -> nx.Graph:
    """Density-conditioning projection: keep the m strongest edges.
    Deterministic: sort by (weight desc, source, target)."""
    e = edges.copy()
    e["weight"] = e.get("weight", 1.0)
    e = e.sort_values(["weight", "source", "target"],
                      ascending=[False, True, True]).head(m)
    G = nx.Graph()
    G.add_nodes_from(node_ids)
    for r in e.itertuples():
        G.add_edge(r.source, r.target)
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrep", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="results/paper/conditional")
    args = ap.parse_args()

    outdir = os.path.join(ROOT, args.outdir)
    os.makedirs(outdir, exist_ok=True)
    rows = []

    for c in CLASSES:
        nodes, edges_obs = load_class(c)
        ids = nodes["student_id"].tolist()
        eset = undirected_edge_set(edges_obs)
        G_obs = nx.Graph()
        G_obs.add_nodes_from(ids)
        G_obs.add_edges_from(eset)
        m_obs = G_obs.number_of_edges()
        obs_c = graph_components(G_obs, nodes)

        # ---- ABM/LLM runs, projected to m_obs ----
        for model, pat in SIM_RUNS.items():
            d = os.path.join(ROOT, "results/paper", pat.format(c=c))
            if not os.path.isdir(d):
                continue
            for sd in sorted(os.listdir(d)):
                f = os.path.join(d, sd, "edges_sim.csv")
                if not os.path.isfile(f):
                    continue
                e = pd.read_csv(f)
                G = project_topm(e, m_obs, ids)
                cc = graph_components(G, nodes)
                rows.append({"model": model, "class": c, "rep": sd,
                             "n_kept": G.number_of_edges(), "m_obs": m_obs,
                             **component_errors(cc, obs_c)})

        # ---- nulls, conditioned on m_obs ----
        rng = np.random.default_rng(args.seed + ord(c))
        tl = TraitLogit(nodes, eset)
        for rep in range(args.nrep):
            for name, G in [
                ("er", sample_er(ids, m_obs, rng)),
                ("config", sample_config(G_obs, rng)),
                ("traitlogit", sample_traitlogit_m(tl, m_obs, rng)),
            ]:
                cc = graph_components(G, nodes)
                rows.append({"model": name, "class": c, "rep": rep,
                             "n_kept": G.number_of_edges(), "m_obs": m_obs,
                             **component_errors(cc, obs_c)})
        print(f"[class {c}] done (m_obs={m_obs})")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "conditional_eval.csv"), index=False)

    comp_cols = ["ks_degree", "d_modularity", "d_r_E_deg", "d_isolation",
                 "d_clustering", "d_assortativity"]
    summary = (df.groupby(["model", "class"])[comp_cols].mean().reset_index())
    summary.to_csv(os.path.join(outdir, "conditional_summary.csv"), index=False)

    pooled = df.groupby("model")[comp_cols].mean().round(3)
    print(pooled.to_string())


if __name__ == "__main__":
    main()

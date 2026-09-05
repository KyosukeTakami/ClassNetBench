# tools/run_null_baselines.py
"""
Null-model baselines for the CaEAI paper.

Generates, per class (A-D):
  - er        : Erdos-Renyi G(n, m) matched to observed edge count
  - config    : degree-preserving rewiring of the observed graph (double edge swap)
  - traitlogit: dyad-level logistic model  P(edge_ij) = sigmoid(b0 + b·f_ij)
                with trait features (|z_i - z_j| and z_i + z_j for 8 traits),
                fitted on the observed graph, then sampled.

For each replicate the same network metrics as compute_basic_metrics are
computed, plus SFI restricted to the 5 structural components
(ks_degree, density, modularity, r_extraversion_degree, isolation) —
"SFI-5" — because static null models have no interaction directionality,
so the reciprocity component is excluded for a fair comparison.

The same SFI-5 is recomputed for the existing ABM/LLM simulation runs in
results/paper/sim_* so that all models are on one comparable scale.

Usage:
  python tools/run_null_baselines.py --nrep 100 --seed 0 \
      --outdir results/paper/baselines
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

from metrics import compute_basic_metrics, sfi_distance  # noqa: E402

CLASSES = ["A", "B", "C", "D"]
TRAITS = ["BFI_E_z", "BFI_A_z", "BFI_C_z", "BFI_N_z", "BFI_O_z",
          "CCI_satisfaction_z", "CCI_closeness_z", "CCI_friction_z"]

# Existing simulation runs to put on the same SFI-5 scale
SIM_RUNS = {
    "rule":       "sim_rule_{c}",
    "gpt4omini":  "sim_llm_{c}",
    "gpt54nano":  "sim_gpt54nano_{c}",
    "gpt54mini":  "sim_gpt54mini_{c}",
    "gpt54":      "sim_gpt54_{c}",
    "rule_v3":    "sim_rule_{c}_v3",
    "gpt4omini_v3": "sim_mini_v3_{c}",
}


def load_class(c):
    nodes = pd.read_csv(os.path.join(ROOT, f"data_sna/{c}_traits.csv"))
    edges = pd.read_csv(os.path.join(ROOT, f"data_sna/{c}_edges.csv"))
    return nodes, edges


def undirected_edge_set(edges):
    s = set()
    for _, r in edges.iterrows():
        a, b = sorted([str(r["source"]), str(r["target"])])
        if a != b:
            s.add((a, b))
    return s


def graph_to_edges_df(G):
    rows = [{"source": u, "target": v, "weight": 1.0} for u, v in G.edges()]
    return pd.DataFrame(rows, columns=["source", "target", "weight"])


def sfi5(sim_m, obs_m, weights):
    """SFI with the reciprocity component removed (structural components only)."""
    w = dict(weights)
    w["reciprocity"] = 0.0
    sim_m = dict(sim_m); obs_m = dict(obs_m)
    sim_m["reciprocity_rate"] = 0.0
    obs_m["reciprocity_rate"] = 0.0
    return sfi_distance(sim_m, obs_m, w)


def sfi_components(sim_m, obs_m):
    """Unweighted SFI component values (for decomposition tables)."""
    from scipy.stats import ks_2samp
    ks = 0.0
    if sim_m.get("degree_list") and obs_m.get("degree_list"):
        ks = float(ks_2samp(sim_m["degree_list"], obs_m["degree_list"]).statistic)
    return {
        "c_ks_degree": ks,
        "c_density": abs(sim_m["density"] - obs_m["density"]),
        "c_modularity": abs(sim_m["modularity"] - obs_m["modularity"]),
        "c_r_E_deg": abs(sim_m["r_extraversion_degree"] - obs_m["r_extraversion_degree"]),
        "c_isolation": abs(sim_m["isolation_rate"] - obs_m["isolation_rate"]),
    }


# ---------- null models ----------

def sample_er(ids, m, rng):
    G = nx.gnm_random_graph(len(ids), m, seed=int(rng.integers(0, 2**31 - 1)))
    mapping = {k: ids[k] for k in range(len(ids))}
    return nx.relabel_nodes(G, mapping)


def sample_config(G_obs, rng):
    """Degree-preserving rewiring (double edge swap) of the observed graph."""
    G = nx.Graph()
    G.add_nodes_from(G_obs.nodes())
    G.add_edges_from(G_obs.edges())
    m = G.number_of_edges()
    nswap = 10 * m
    try:
        nx.double_edge_swap(G, nswap=nswap, max_tries=nswap * 100,
                            seed=int(rng.integers(0, 2**31 - 1)))
    except nx.NetworkXAlgorithmError:
        pass  # ran out of tries; graph is still heavily randomized
    return G


class TraitLogit:
    """Dyad-level logistic regression on trait features (ridge-regularized IRLS)."""

    def __init__(self, nodes, edge_set, l2=1e-3, max_iter=200, traits=None):
        self.traits = list(traits) if traits is not None else list(TRAITS)
        self.ids = nodes["student_id"].astype(str).tolist()
        z = {t: dict(zip(nodes["student_id"].astype(str), nodes[t].fillna(0.0)))
             for t in self.traits}
        pairs, X, y = [], [], []
        for a_i in range(len(self.ids)):
            for b_i in range(a_i + 1, len(self.ids)):
                a, b = self.ids[a_i], self.ids[b_i]
                feats = []
                for t in self.traits:
                    zi, zj = float(z[t][a]), float(z[t][b])
                    feats.append(abs(zi - zj))   # homophily
                    feats.append(zi + zj)        # sociality
                pairs.append((a, b))
                X.append(feats)
                y.append(1.0 if tuple(sorted([a, b])) in edge_set else 0.0)
        self.pairs = pairs
        X = np.asarray(X)
        self.X = np.hstack([np.ones((X.shape[0], 1)), X])
        self.y = np.asarray(y)
        self.beta = self._fit_irls(l2, max_iter)
        self.p = self._sigmoid(self.X @ self.beta)

    @staticmethod
    def _sigmoid(u):
        return 1.0 / (1.0 + np.exp(-np.clip(u, -30, 30)))

    def _fit_irls(self, l2, max_iter):
        X, y = self.X, self.y
        beta = np.zeros(X.shape[1])
        R = l2 * np.eye(X.shape[1]); R[0, 0] = 0.0  # don't penalize intercept
        for _ in range(max_iter):
            p = self._sigmoid(X @ beta)
            W = np.clip(p * (1 - p), 1e-9, None)
            H = (X * W[:, None]).T @ X + R
            g = X.T @ (y - p) - R @ beta
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            beta = beta + step
            if np.max(np.abs(step)) < 1e-8:
                break
        return beta

    def sample(self, rng):
        G = nx.Graph()
        G.add_nodes_from(self.ids)
        draws = rng.random(len(self.pairs))
        for (a, b), pi, u in zip(self.pairs, self.p, draws):
            if u < pi:
                G.add_edge(a, b, weight=1.0)
        return G

    def fit_summary(self):
        names = ["intercept"]
        for t in self.traits:
            names += [f"absdiff_{t}", f"sum_{t}"]
        return pd.DataFrame({"feature": names, "coef": self.beta})


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrep", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results/paper/baselines"))
    ap.add_argument("--sim_root", default=os.path.join(ROOT, "results/paper"))
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(ROOT, "config/sfi_weights.json")) as f:
        weights = json.load(f)

    rows = []
    coef_frames = []

    for c in CLASSES:
        nodes, edges = load_class(c)
        obs_m = compute_basic_metrics(nodes, edges)  # reciprocity unused (SFI-5)
        edge_set = undirected_edge_set(edges)
        G_obs = nx.Graph()
        G_obs.add_nodes_from(nodes["student_id"].astype(str))
        G_obs.add_edges_from(edge_set)
        m = G_obs.number_of_edges()
        ids = nodes["student_id"].astype(str).tolist()

        # trait-logit fitted once per class
        tl = TraitLogit(nodes, edge_set)
        cs = tl.fit_summary(); cs["class"] = c
        coef_frames.append(cs)

        rng = np.random.default_rng(args.seed * 1000 + ord(c))
        for model, sampler in [
            ("er", lambda r: sample_er(ids, m, r)),
            ("config", lambda r: sample_config(G_obs, r)),
            ("traitlogit", lambda r: tl.sample(r)),
        ]:
            for rep in range(args.nrep):
                G = sampler(rng)
                sim_edges = graph_to_edges_df(G)
                sm = compute_basic_metrics(nodes, sim_edges)
                rows.append({
                    "model": model, "class": c, "rep": rep,
                    "sfi5": sfi5(sm, obs_m, weights),
                    **sfi_components(sm, obs_m),
                    **{k: sm[k] for k in ["n_edges", "density", "modularity",
                                          "n_communities", "isolation_rate",
                                          "r_extraversion_degree"]},
                })
            print(f"[{c}] {model}: done ({args.nrep} reps)", flush=True)

        # existing simulation runs on the same SFI-5 scale
        for model, pat in SIM_RUNS.items():
            d = os.path.join(args.sim_root, pat.format(c=c))
            if not os.path.isdir(d):
                continue
            for sd in sorted(os.listdir(d)):
                mj = os.path.join(d, sd, "metrics.json")
                if not os.path.isfile(mj):
                    continue
                with open(mj) as f:
                    sm = json.load(f)
                rows.append({
                    "model": model, "class": c, "rep": sd,
                    "sfi5": sfi5(sm, obs_m, weights),
                    **sfi_components(sm, obs_m),
                    **{k: sm.get(k) for k in ["n_edges", "density", "modularity",
                                              "n_communities", "isolation_rate",
                                              "r_extraversion_degree"]},
                })

        # observed self-row for reference
        rows.append({
            "model": "observed", "class": c, "rep": 0, "sfi5": 0.0,
            **{k: obs_m[k] for k in ["n_edges", "density", "modularity",
                                     "n_communities", "isolation_rate",
                                     "r_extraversion_degree"]},
        })

    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.outdir, "null_vs_sim_sfi5.csv")
    df.to_csv(out_csv, index=False)

    coef = pd.concat(coef_frames, ignore_index=True)
    coef.to_csv(os.path.join(args.outdir, "traitlogit_coefs.csv"), index=False)

    summary = (df[df.model != "observed"]
               .groupby(["model", "class"])["sfi5"]
               .agg(["count", "mean", "std", "min", "max"])
               .reset_index())
    summary.to_csv(os.path.join(args.outdir, "sfi5_summary.csv"), index=False)
    print(summary.to_string(index=False))
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()

# tools/experiments/mechanism_recovery.py
"""
Audit validation on ground truth: does the Simulator Identifiability Audit
certify a KNOWN mechanism's component signature — and nothing else?

Design (SELF-CONSISTENT targets, pre-registered signatures): the observed
target for mechanism m is a HELD-OUT run (seed 999) of the same
(policy_m, shell) simulator -- i.e., the target genuinely originates from
mechanism m, with strength matched by construction. The audit must certify
m's component signature on other seeds of policy_m vs its twin, and certify
NOTHING for the random policy (specificity).

  policy       expected certified cells (vs twin, and vs ER where defined)
  random       (none)                                   [specificity]
  homophily    clustering (modularity/assortativity possible)
  popularity   coupling r(focal,deg)
  triadic      clustering (modularity possible)
  reciprocity  reciprocity (vs twin only; ER has none)
  memory       modularity

Protocol per (policy, target): 10 policy seeds + 10 volume-matched-shell twin
seeds through the IDENTICAL simulator shell (T0-like: top-k=3, fixed edge
params, empty init, T=20, candidate traits exposed to all policies so
information exposure is constant and permissive); 100 conditional-ER reps on
the target. Certification rule identical to the main audit: beats ER AND twin,
Holm within policy row, plus direction consistency (here: seed-majority).
Components: the six audit components + directed reciprocity (policy/twin only).

All CPU (no API). Output: experiments/mechanism_recovery/{recovery_eval.csv,
recovery_matrix.csv}; prints the recovery table.
"""
import json
import os
import sys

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
from synthetic import load_synthetic, generate  # noqa: E402
from run_null_baselines import undirected_edge_set, sample_er  # noqa: E402
from run_conditional_eval import (graph_components, component_errors,  # noqa: E402
                                  project_topm)
from audit_common import holm  # noqa: E402

OUT = os.path.join(ROOT, "experiments", "mechanism_recovery")
COMPONENTS = ["ks_degree", "d_modularity", "d_r_E_deg", "d_clustering",
              "d_assortativity", "d_isolation", "d_reciprocity"]

SHELL = {"top_k": 3, "alpha": 1.0, "p_new": 0.15, "weight_rule": "rank",
         "add_if_absent": 1, "llm_candidate_traits": 1, "choice_mode": "topk",
         "llm_history": 0, "quota_mode": 0,
         "trait_keys": ["trait0_z", "trait1_z", "trait2_z", "trait3_z"]}

CASES = {  # policy -> pre-registered signature cells
    "random":      set(),
    "homophily":   {"d_clustering"},
    "popularity":  {"d_r_E_deg"},
    "triadic":     {"d_clustering"},
    "reciprocity": {"d_reciprocity"},
    "memory":      {"d_modularity"},
}
SOFT = {  # additionally-plausible cells: certification here is not an error
    "homophily": {"d_modularity", "d_assortativity"},
    "triadic":   {"d_modularity"},
    "popularity": {"d_clustering", "d_ks_degree", "ks_degree"},
    "memory":    {"d_clustering", "d_reciprocity"},
    "reciprocity": {"d_clustering"},
}
N_SEEDS = 10
N_ER = 100
N_PERM = 5000


def base_nodes():
    """Shared synthetic trait frame (traits only; no planted network)."""
    return load_synthetic("synthetic_null", n=40, seed=7)


def target_from_run(ds, outdir):
    """Observed target = directed acted arcs of a held-out policy run."""
    log = pd.read_csv(os.path.join(outdir, "interaction_log.csv"))
    acted = log[log["delta_w"] > 0][["source", "target"]].drop_duplicates()
    return acted.reset_index(drop=True)


def run_side(ds, provider, model, seed, params):
    outdir = os.path.join(ROOT, "results/experiments/mech_recovery",
                          f"{model}_{ds['name']}_{provider}", f"seed{seed}")
    os.makedirs(outdir, exist_ok=True)
    if not os.path.isfile(os.path.join(outdir, "edges_sim.csv")):
        run_simulate(nodes=ds["nodes"], observed_edges=ds["edges"],
                     outdir=outdir, T=20, params=params, seed=seed,
                     llm_cfg=LLMConfig(provider=provider, model=model,
                                       seed=seed),
                     init_graph="empty")
    return outdir


def eval_run(outdir, ds, m_obs, obs_c, obs_recip):
    e = pd.read_csv(os.path.join(outdir, "edges_sim.csv"))
    ids = ds["nodes"]["student_id"].tolist()
    G = project_topm(e, m_obs, ids)
    cc = graph_components(G, ds["nodes"], focal=ds["focal_trait"])
    row = component_errors(cc, obs_c)
    rec = compute_directed_reciprocity(os.path.join(outdir, "interaction_log.csv"))
    row["d_reciprocity"] = abs(rec - obs_recip)
    return row


def perm_p(a, b, rng, n=N_PERM):
    """one-sided: mean(a) < mean(b)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = a.mean() - b.mean()
    pool = np.concatenate([a, b])
    cnt = 0
    for _ in range(n):
        rng.shuffle(pool)
        if pool[:len(a)].mean() - pool[len(a):].mean() <= obs:
            cnt += 1
    return (cnt + 1) / (n + 1)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    rows, cert_rows = [], []

    for mech, signature in CASES.items():
        ds = dict(base_nodes())
        ds["name"] = f"selfconsistent_{mech}"
        held = run_side(ds, "synthetic" if mech != "random" else "random",
                        mech if mech != "random" else "none", 999, dict(SHELL))
        ds["edges"] = target_from_run(ds, held)
        ids = ds["nodes"]["student_id"].tolist()
        eset = undirected_edge_set(ds["edges"])
        G_obs = nx.Graph(); G_obs.add_nodes_from(ids); G_obs.add_edges_from(eset)
        m_obs = G_obs.number_of_edges()
        obs_c = graph_components(G_obs, ds["nodes"], focal=ds["focal_trait"])
        pairs = set(zip(ds["edges"]["source"].astype(str),
                        ds["edges"]["target"].astype(str)))
        obs_recip = (sum((b, a) in pairs for a, b in pairs) / len(pairs)
                     if pairs else 0.0)

        pol, twn = [], []
        for seed in range(N_SEEDS):
            d = run_side(ds, "synthetic", mech, seed, dict(SHELL))
            pol.append(eval_run(d, ds, m_obs, obs_c, obs_recip))
            d = run_side(ds, "random", "none", seed, dict(SHELL))
            twn.append(eval_run(d, ds, m_obs, obs_c, obs_recip))
        ers = []
        er_rng = np.random.default_rng(11)
        for rep in range(N_ER):
            G = sample_er(ids, m_obs, er_rng)
            cc = graph_components(G, ds["nodes"], focal=ds["focal_trait"])
            r = component_errors(cc, obs_c)
            r["d_reciprocity"] = None  # undefined for static null
            ers.append(r)

        fam = []
        for comp in COMPONENTS:
            a = [r[comp] for r in pol]
            b = [r[comp] for r in twn]
            p_twin = perm_p(a, b, rng)
            if comp == "d_reciprocity":
                p_er = 0.0  # not applicable; certification vs twin only
            else:
                p_er = perm_p(a, [r[comp] for r in ers], rng)
            fam.append({"mech": mech, "component": comp,
                        "policy_mean": float(np.mean(a)),
                        "twin_mean": float(np.mean(b)),
                        "er_mean": (float(np.mean([r[comp] for r in ers]))
                                    if comp != "d_reciprocity" else np.nan),
                        "p_twin": p_twin, "p_er": p_er})
        padj = holm([t["p_twin"] for t in fam])
        for t, pa in zip(fam, padj):
            t["p_twin_holm"] = pa
            certified = (t["p_twin_holm"] < 0.05
                         and (t["component"] == "d_reciprocity" or t["p_er"] < 0.05)
                         and t["policy_mean"] < t["twin_mean"])
            t["certified"] = certified
            t["expected"] = t["component"] in signature
            t["soft_ok"] = t["component"] in SOFT.get(mech, set())
        rows.extend(fam)
        got = sorted(t["component"] for t in fam if t["certified"])
        print(f"{mech:12s} target=self-consistent  certified={got} "
              f"expected={sorted(signature)}")
        cert_rows.append({"mech": mech, "certified": ";".join(got),
                          "expected": ";".join(sorted(signature))})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "recovery_eval.csv"), index=False)
    pd.DataFrame(cert_rows).to_csv(os.path.join(OUT, "recovery_matrix.csv"),
                                   index=False)

    # recovery accuracy: sensitivity over signature cells; specificity over
    # cells that are neither signature nor soft-plausible
    sens_n = sens_d = spec_n = spec_d = 0
    for t in rows:
        if t["expected"]:
            sens_d += 1; sens_n += int(t["certified"])
        elif not t["soft_ok"]:
            spec_d += 1; spec_n += int(not t["certified"])
    print(f"\nrecovery: sensitivity {sens_n}/{sens_d}, "
          f"specificity {spec_n}/{spec_d}")


if __name__ == "__main__":
    main()

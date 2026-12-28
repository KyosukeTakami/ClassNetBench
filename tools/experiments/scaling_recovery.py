# tools/experiments/scaling_recovery.py
"""
Network-size scaling of the audit (reviewer request): does mechanism
recovery hold as network size grows beyond classroom scale?

Self-consistent recovery protocol (as in mechanism_recovery.py) at
n in {25, 50, 100, 250, 500} for mechanisms {random, homophily, popularity,
memory}. Signature cells: homophily -> clustering; popularity -> coupling;
memory -> reciprocity (its oracle fingerprint, per the main recovery suite);
random -> nothing (specificity at every scale).

Seeds: 10+10 for n<=100; 5+5 for n>=250. ER replicates: 100 (n<=100),
50 (n>=250). All CPU.

Output: experiments/mechanism_recovery/scaling_{eval,matrix}.csv
"""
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
from synthetic import load_synthetic  # noqa: E402
from run_null_baselines import undirected_edge_set, sample_er  # noqa: E402
from run_conditional_eval import graph_components  # noqa: E402
from mechanism_recovery import (SHELL, target_from_run, eval_run,  # noqa: E402
                                perm_p, COMPONENTS)
from audit_common import holm  # noqa: E402

OUT = os.path.join(ROOT, "experiments", "mechanism_recovery")
SIZES = [25, 50, 100, 250, 500]
MECHS = {"random": set(), "homophily": {"d_clustering"},
         "popularity": {"d_r_E_deg"}, "memory": {"d_reciprocity"}}


def run_side(ds, provider, model, seed, params, n):
    outdir = os.path.join(ROOT, "results/experiments/mech_scaling",
                          f"n{n}_{model}_{provider}", f"seed{seed}")
    os.makedirs(outdir, exist_ok=True)
    if not os.path.isfile(os.path.join(outdir, "edges_sim.csv")):
        run_simulate(nodes=ds["nodes"], observed_edges=ds["edges"],
                     outdir=outdir, T=20, params=params, seed=seed,
                     llm_cfg=LLMConfig(provider=provider, model=model,
                                       seed=seed),
                     init_graph="empty")
    return outdir


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    rows, cells = [], []
    for n in SIZES:
        n_seeds = 10 if n <= 100 else 5
        n_er = 100 if n <= 100 else 50
        base = load_synthetic("synthetic_null", n=n, seed=7)
        for mech, signature in MECHS.items():
            ds = dict(base)
            ds["name"] = f"scal_{mech}_n{n}"
            prov = "synthetic" if mech != "random" else "random"
            model = mech if mech != "random" else "none"
            held = run_side(ds, prov, model, 999, dict(SHELL), n)
            ds["edges"] = target_from_run(ds, held)
            ids = ds["nodes"]["student_id"].tolist()
            eset = undirected_edge_set(ds["edges"])
            G_obs = nx.Graph(); G_obs.add_nodes_from(ids)
            G_obs.add_edges_from(eset)
            m_obs = G_obs.number_of_edges()
            obs_c = graph_components(G_obs, ds["nodes"],
                                     focal=ds["focal_trait"])
            pairs = set(zip(ds["edges"]["source"].astype(str),
                            ds["edges"]["target"].astype(str)))
            obs_recip = (sum((b, a) in pairs for a, b in pairs) / len(pairs)
                         if pairs else 0.0)

            pol, twn = [], []
            for seed in range(n_seeds):
                d = run_side(ds, "synthetic", mech, seed, dict(SHELL), n)
                pol.append(eval_run(d, ds, m_obs, obs_c, obs_recip))
                d = run_side(ds, "random", f"none_{mech}", seed, dict(SHELL), n)
                twn.append(eval_run(d, ds, m_obs, obs_c, obs_recip))
            ers = []
            er_rng = np.random.default_rng(11)
            for _ in range(n_er):
                cc = graph_components(sample_er(ids, m_obs, er_rng),
                                      ds["nodes"], focal=ds["focal_trait"])
                from run_conditional_eval import component_errors
                r = component_errors(cc, obs_c)
                r["d_reciprocity"] = None
                ers.append(r)

            fam = []
            for comp in COMPONENTS:
                a = [r[comp] for r in pol]; b = [r[comp] for r in twn]
                p_twin = perm_p(a, b, rng)
                p_er = 0.0 if comp == "d_reciprocity" else \
                    perm_p(a, [r[comp] for r in ers], rng)
                fam.append({"n": n, "mech": mech, "component": comp,
                            "policy_mean": float(np.mean(a)),
                            "twin_mean": float(np.mean(b)),
                            "p_twin": p_twin, "p_er": p_er})
            padj = holm([t["p_twin"] for t in fam])
            certified = []
            for t, pa in zip(fam, padj):
                t["p_twin_holm"] = pa
                t["certified"] = (pa < 0.05 and t["p_er"] < 0.05
                                  and t["policy_mean"] < t["twin_mean"]) \
                    if t["component"] != "d_reciprocity" else \
                    (pa < 0.05 and t["policy_mean"] < t["twin_mean"])
                if t["certified"]:
                    certified.append(t["component"])
            rows.extend(fam)
            sig_ok = (not signature) if mech == "random" else \
                signature <= set(certified)
            spec_ok = (len(certified) == 0) if mech == "random" else True
            cells.append({"n": n, "mech": mech,
                          "certified": ";".join(sorted(certified)),
                          "signature_recovered": bool(sig_ok and
                                                      (mech != "random")),
                          "random_clean": spec_ok if mech == "random" else None})
            print(f"n={n:4d} {mech:11s} certified={sorted(certified)} "
                  f"sig={'OK' if sig_ok else 'MISS'}", flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "scaling_eval.csv"), index=False)
    pd.DataFrame(cells).to_csv(os.path.join(OUT, "scaling_matrix.csv"), index=False)
    print("done")


if __name__ == "__main__":
    main()

# tools/experiments/mechanism_confusion.py
"""
Cross-mechanism confusion matrix for the audit (no new simulation: policy and
twin runs are target-independent under init_graph=empty; only evaluation
changes with the target).

For every (policy m, target m') pair: certify components of policy-m runs vs
the twin runs, both evaluated against target m' (same rule as the recovery
suite; Holm within each (m, m') family). Report the number of certified
components per pair. Discrimination claim: diagonal >> off-diagonal, and
off-diagonal pairs do not get certified on the target mechanism's signature.

Output: experiments/mechanism_recovery/confusion_matrix.csv (+ signature-hit matrix)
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

from run_null_baselines import undirected_edge_set  # noqa: E402
from run_conditional_eval import graph_components  # noqa: E402
from mechanism_recovery import (base_nodes, target_from_run, eval_run,  # noqa: E402
                                perm_p, CASES, COMPONENTS, N_SEEDS)
from audit_common import holm  # noqa: E402

RUNROOT = os.path.join(ROOT, "results/experiments/mech_recovery")
OUT = os.path.join(ROOT, "experiments", "mechanism_recovery")


def run_dir(mech, seed, provider):
    model = mech if provider == "synthetic" else "none"
    return os.path.join(RUNROOT, f"{model}_selfconsistent_{mech}_{provider}",
                        f"seed{seed}")


def main():
    ds0 = base_nodes()
    ids = ds0["nodes"]["student_id"].tolist()
    mechs = list(CASES)

    # targets (held-out seed-999 runs)
    targets = {}
    for m in mechs:
        prov = "synthetic" if m != "random" else "random"
        held = run_dir(m, 999, prov)
        edges = target_from_run(ds0, held)
        eset = undirected_edge_set(edges)
        G = nx.Graph(); G.add_nodes_from(ids); G.add_edges_from(eset)
        pairs = set(zip(edges["source"].astype(str), edges["target"].astype(str)))
        targets[m] = {
            "m_obs": G.number_of_edges(),
            "obs_c": graph_components(G, ds0["nodes"], focal=ds0["focal_trait"]),
            "recip": (sum((b, a) in pairs for a, b in pairs) / len(pairs)
                      if pairs else 0.0)}

    # evaluate every policy's runs (and the shared twin runs) vs every target.
    # twin runs live under each mechanism's dir but are identical processes;
    # use the twin runs stored alongside each POLICY (same seeds) — evaluate
    # per (policy, target) with that policy's twin set for volume matching.
    rng = np.random.default_rng(0)
    n_cert = pd.DataFrame(0, index=mechs, columns=mechs)
    sig_hit = pd.DataFrame("", index=mechs, columns=mechs)
    rows = []
    for m in mechs:                       # policy
        prov = "synthetic" if m != "random" else "random"
        for m2 in mechs:                  # target
            t = targets[m2]
            pol = [eval_run(run_dir(m, s, prov), ds0, t["m_obs"], t["obs_c"],
                            t["recip"]) for s in range(N_SEEDS)]
            twn = [eval_run(run_dir(m, s, "random"), ds0, t["m_obs"],
                            t["obs_c"], t["recip"]) for s in range(N_SEEDS)]
            fam = []
            for comp in COMPONENTS:
                a = [r[comp] for r in pol]; b = [r[comp] for r in twn]
                fam.append({"policy": m, "target": m2, "component": comp,
                            "policy_mean": float(np.mean(a)),
                            "twin_mean": float(np.mean(b)),
                            "p_twin": perm_p(a, b, rng)})
            padj = holm([x["p_twin"] for x in fam])
            certified = []
            for x, pa in zip(fam, padj):
                x["p_holm"] = pa
                x["certified"] = (pa < 0.05
                                  and x["policy_mean"] < x["twin_mean"])
                if x["certified"]:
                    certified.append(x["component"])
            rows.extend(fam)
            n_cert.loc[m, m2] = len(certified)
            sig = CASES[m2]
            sig_hit.loc[m, m2] = "Y" if sig and sig <= set(certified) else \
                                 ("-" if not sig else "n")
        print(f"policy {m}: certified counts by target = "
              f"{n_cert.loc[m].to_dict()}")

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "confusion_eval.csv"), index=False)
    n_cert.to_csv(os.path.join(OUT, "confusion_matrix.csv"))
    sig_hit.to_csv(os.path.join(OUT, "confusion_signature_hits.csv"))
    print("\nN certified components (rows=policy, cols=target):")
    print(n_cert.to_string())
    print("\ntarget-signature hit (Y = policy certifies target's signature):")
    print(sig_hit.to_string())


if __name__ == "__main__":
    main()

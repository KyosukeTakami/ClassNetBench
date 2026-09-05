# tools/icml/arch_eval.py
"""
ws2: density-conditioned component evaluation + identifiability matrix for the
architecture grid (reuses the CaEAI conditional machinery).

Inputs : results/icml/arch_runs/{arch}_{scorer}_{class}/seed{s}/edges_sim.csv
         (scorer in {llm, twin}) + conditional ER replicates (fresh, 100/class)
Outputs: icml/arch_eval/arch_conditional_eval.csv     (per-run components)
         icml/arch_eval/identifiability_matrix.csv    (arch x component)
         icml/arch_eval/arch_tests.csv                (all tests)

Matrix cell coding per (arch, component):
  ">"  beats conditional ER AND its own volume-matched random twin
       (one-sided stratified permutation, Holm within family, p<.05,
       direction consistent in >=3/4 classrooms)
  "~"  beats exactly one of the two
  "0"  beats neither
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import networkx as nx

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tools", "icml"))

from run_conditional_eval import (graph_components, component_errors,  # noqa: E402
                                  project_topm)
from run_null_baselines import load_class, undirected_edge_set, sample_er  # noqa: E402
from audit_common import strat_perm_test, cliffs_delta_by_class, holm  # noqa: E402

CLASSES = ["A", "B", "C", "D"]
ARCHS = ["T0", "T1", "T2", "T3", "T4", "T5"]
COMPONENTS = ["ks_degree", "d_modularity", "d_r_E_deg", "d_clustering",
              "d_assortativity", "d_isolation"]
OUTDIR = os.path.join(ROOT, "icml", "arch_eval")


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    rows = []
    for c in CLASSES:
        nodes, edges_obs = load_class(c)
        ids = nodes["student_id"].tolist()
        G_obs = nx.Graph(); G_obs.add_nodes_from(ids)
        G_obs.add_edges_from(undirected_edge_set(edges_obs))
        m_obs = G_obs.number_of_edges()
        obs_c = graph_components(G_obs, nodes)

        for arch in ARCHS:
            for scorer in ["llm", "twin", "llmperm"]:
                d = os.path.join(ROOT, "results/icml/arch_runs",
                                 f"{arch}_{scorer}_{c}")
                if not os.path.isdir(d):
                    continue
                for sd in sorted(os.listdir(d)):
                    f = os.path.join(d, sd, "edges_sim.csv")
                    if not os.path.isfile(f):
                        continue
                    e = pd.read_csv(f)
                    if e.empty:
                        G = nx.Graph()
                        G.add_nodes_from(ids)
                    else:
                        G = project_topm(e, m_obs, ids)
                    cc = graph_components(G, nodes)
                    rows.append({"model": f"{arch}_{scorer}", "arch": arch,
                                 "scorer": scorer, "class": c, "rep": sd,
                                 "n_kept": G.number_of_edges(), "m_obs": m_obs,
                                 **component_errors(cc, obs_c)})
        # fresh conditional ER
        rng = np.random.default_rng(2026 + ord(c))
        for rep in range(100):
            G = sample_er(ids, m_obs, rng)
            cc = graph_components(G, nodes)
            rows.append({"model": "er", "arch": "er", "scorer": "-",
                         "class": c, "rep": rep, "n_kept": m_obs,
                         "m_obs": m_obs, **component_errors(cc, obs_c)})
        print(f"[class {c}] done")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTDIR, "arch_conditional_eval.csv"), index=False)

    # ---- tests + matrix ----
    rng = np.random.default_rng(0)

    def sub(m):
        return df[df["model"] == m]

    def consistency(da, db, col):
        n_b, n_t = 0, 0
        for c in CLASSES:
            xa, xb = (da[da["class"] == c][col], db[db["class"] == c][col])
            if len(xa) and len(xb):
                n_t += 1
                n_b += int(xa.mean() < xb.mean())
        return n_b, n_t

    tests, matrix = [], {}
    for comp in COMPONENTS:
        fam = []
        for arch in ARCHS:
            for ref, refname in [("er", "er"), (f"{arch}_twin", "twin")]:
                da, db = sub(f"{arch}_llm"), sub(ref)
                if da.empty or db.empty:
                    continue
                diff, p = strat_perm_test(da, db, comp, rng, alternative="less")
                nb, nt = consistency(da, db, comp)
                fam.append({"component": comp, "arch": arch, "vs": refname,
                            "diff_pooled": diff, "p_perm": p,
                            "cliffs_delta": cliffs_delta_by_class(da, db, comp),
                            "consistency": f"{nb}/{nt}", "n_better": nb,
                            "n_total": nt})
        padj = holm([t["p_perm"] for t in fam])
        for t, pa in zip(fam, padj):
            t["p_holm"] = pa
        tests.extend(fam)
        for arch in ARCHS:
            wins = 0
            for t in fam:
                if t["arch"] == arch and t["p_holm"] < 0.05 \
                        and t["n_better"] >= 3 and t["diff_pooled"] < 0:
                    wins += 1
            matrix[(arch, comp)] = {2: ">", 1: "~", 0: "0"}[wins]

    # attribution check: for '>' cells, does the gain survive ID permutation?
    # two-sided llm vs llmperm per component (family-wise Holm)
    perm_tests = []
    for comp in COMPONENTS:
        fam = []
        for arch in ARCHS:
            da, db = sub(f"{arch}_llm"), sub(f"{arch}_llmperm")
            if da.empty or db.empty:
                continue
            diff, p = strat_perm_test(da, db, comp, rng, alternative="two-sided")
            nb, nt = consistency(da, db, comp)
            fam.append({"component": comp, "arch": arch, "vs": "llmperm",
                        "diff_pooled": diff, "p_perm": p,
                        "cliffs_delta": cliffs_delta_by_class(da, db, comp),
                        "consistency": f"{nb}/{nt}"})
        padj = holm([t["p_perm"] for t in fam])
        for t, pa in zip(fam, padj):
            t["p_holm"] = pa
        perm_tests.extend(fam)
    if perm_tests:
        pd.DataFrame(perm_tests).to_csv(
            os.path.join(OUTDIR, "arch_perm_attribution.csv"), index=False)
        pt = pd.DataFrame(perm_tests)
        key = pt[pt["component"].isin(["d_modularity", "d_clustering"])]
        print("\nATTRIBUTION (llm vs ID-permuted llm, two-sided):")
        print(key.to_string(index=False,
                            float_format=lambda x: f"{x:.4f}"))

    pd.DataFrame(tests).to_csv(os.path.join(OUTDIR, "arch_tests.csv"), index=False)
    mat = pd.DataFrame(
        {comp: {arch: matrix.get((arch, comp), "?") for arch in ARCHS}
         for comp in COMPONENTS})
    mat.to_csv(os.path.join(OUTDIR, "identifiability_matrix.csv"))
    print("\nIDENTIFIABILITY MATRIX  ('>' beats ER+twin, '~' one, '0' neither):")
    print(mat.to_string())

    # descriptives for the paper table
    desc = (df.groupby(["model", "class"])[COMPONENTS].mean()
            .groupby("model").mean().round(3))
    desc.to_csv(os.path.join(OUTDIR, "arch_descriptives.csv"))
    print("\npooled component errors:")
    print(desc.to_string())


if __name__ == "__main__":
    main()

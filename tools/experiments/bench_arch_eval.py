# tools/experiments/bench_arch_eval.py
"""
Evaluate the replication grid: {T0,T2,T3,T5} x {gpt4omini, claude_haiku45,
gemini36flash} x {knecht_klas12b, glasgow_s50}.

Per (dataset, model, arch): density-conditioned component errors for LLM runs,
their per-model volume-matched twins, and conditional ER (100 reps/dataset).
Single-site statistics: run-level one-sided permutation (LLM better), Holm
within each (dataset, model) family. Replication summary: for each critical
cell (T3 modularity; T2/T5 clustering), the number of (model x dataset)
replicates certified (beats ER AND twin).

Output: experiments/bench_replication/{replication_eval.csv, replication_tests.csv,
        replication_summary.csv}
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

from datasets import load  # noqa: E402
from run_null_baselines import undirected_edge_set, sample_er  # noqa: E402
from run_conditional_eval import (graph_components, component_errors,  # noqa: E402
                                  project_topm)
from audit_common import holm  # noqa: E402
from mechanism_recovery import perm_p  # noqa: E402

ARCHS = ["T0", "T2", "T3", "T5"]
MODELS = ["gpt4omini", "claude_haiku45", "gemini36flash"]
DATASETS = ["knecht_klas12b", "glasgow_s50"]
COMPONENTS = ["ks_degree", "d_modularity", "d_r_E_deg", "d_clustering",
              "d_assortativity", "d_isolation"]
CRITICAL = {("T3", "d_modularity"), ("T2", "d_clustering"),
            ("T5", "d_clustering")}
RUNROOT = os.path.join(ROOT, "results/experiments/bench_runs")
OUT = os.path.join(ROOT, "experiments", "bench_replication")


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    rows, tests = [], []

    for dsname in DATASETS:
        ds = load(dsname)
        ids = ds["nodes"]["student_id"].tolist()
        eset = undirected_edge_set(ds["edges"])
        G_obs = nx.Graph(); G_obs.add_nodes_from(ids); G_obs.add_edges_from(eset)
        m_obs = G_obs.number_of_edges()
        obs_c = graph_components(G_obs, ds["nodes"], focal=ds["focal_trait"])

        er_rows = []
        er_rng = np.random.default_rng(5)
        for rep in range(100):
            cc = graph_components(sample_er(ids, m_obs, er_rng), ds["nodes"],
                                  focal=ds["focal_trait"])
            er_rows.append(component_errors(cc, obs_c))
        for r in er_rows:
            rows.append({"dataset": dsname, "model": "er", "arch": "er",
                         "scorer": "-", "rep": -1, **r})

        def load_runs(tag):
            out = []
            d = os.path.join(RUNROOT, tag)
            if not os.path.isdir(d):
                return out
            for sd in sorted(os.listdir(d)):
                f = os.path.join(d, sd, "edges_sim.csv")
                if os.path.isfile(f):
                    e = pd.read_csv(f)
                    G = project_topm(e, m_obs, ids) if not e.empty else nx.Graph()
                    if e.empty:
                        G.add_nodes_from(ids)
                    cc = graph_components(G, ds["nodes"], focal=ds["focal_trait"])
                    out.append(component_errors(cc, obs_c))
            return out

        for model in MODELS:
            fam = []
            for arch in ARCHS:
                llm = load_runs(f"{arch}_{model}_llm_{dsname}")
                twn = load_runs(f"{arch}_{model}_twin_{dsname}")
                if not llm or not twn:
                    continue
                for r in llm:
                    rows.append({"dataset": dsname, "model": model,
                                 "arch": arch, "scorer": "llm", **r})
                for r in twn:
                    rows.append({"dataset": dsname, "model": model,
                                 "arch": arch, "scorer": "twin", **r})
                for comp in COMPONENTS:
                    a = [r[comp] for r in llm]
                    fam.append({
                        "dataset": dsname, "model": model, "arch": arch,
                        "component": comp,
                        "llm_mean": float(np.mean(a)),
                        "twin_mean": float(np.mean([r[comp] for r in twn])),
                        "er_mean": float(np.mean([r[comp] for r in er_rows])),
                        "p_twin": perm_p(a, [r[comp] for r in twn], rng),
                        "p_er": perm_p(a, [r[comp] for r in er_rows], rng)})
            padj = holm([t["p_twin"] for t in fam])
            for t, pa in zip(fam, padj):
                t["p_twin_holm"] = pa
                t["certified"] = (pa < 0.05 and t["p_er"] < 0.05
                                  and t["llm_mean"] < t["twin_mean"]
                                  and t["llm_mean"] < t["er_mean"])
            tests.extend(fam)
        print(f"[{dsname}] done")

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "replication_eval.csv"),
                              index=False)
    tdf = pd.DataFrame(tests)
    tdf.to_csv(os.path.join(OUT, "replication_tests.csv"), index=False)

    # ---- pooled site-stratified tests (primary, mirrors in-vivo protocol):
    # per (model, arch, component): stratify by dataset, permute within site
    print("\nPOOLED SITE-STRATIFIED TESTS (2 datasets as strata):")
    eval_df = pd.DataFrame(rows)
    pooled_tests = []
    for model in MODELS:
        fam = []
        for arch in ARCHS:
            for comp in COMPONENTS:
                stats_obs, diffs = None, []
                per_site = {}
                ok = True
                for dsn in DATASETS:
                    a = eval_df[(eval_df.dataset == dsn) & (eval_df.model == model)
                                & (eval_df.arch == arch) & (eval_df.scorer == "llm")][comp].to_numpy()
                    b = eval_df[(eval_df.dataset == dsn) & (eval_df.model == model)
                                & (eval_df.arch == arch) & (eval_df.scorer == "twin")][comp].to_numpy()
                    if len(a) == 0 or len(b) == 0:
                        ok = False; break
                    per_site[dsn] = (a, b)
                if not ok:
                    continue
                obs = np.mean([per_site[d][0].mean() - per_site[d][1].mean()
                               for d in per_site])
                cnt = 0
                NP = 10000
                for _ in range(NP):
                    tot = 0.0
                    for d in per_site:
                        a, b = per_site[d]
                        pool = np.concatenate([a, b])
                        rng.shuffle(pool)
                        tot += pool[:len(a)].mean() - pool[len(a):].mean()
                    if tot / len(per_site) <= obs:
                        cnt += 1
                p = (cnt + 1) / (NP + 1)
                fam.append({"model": model, "arch": arch, "component": comp,
                            "pooled_diff": float(obs), "p_pooled": p})
        padj = holm([t["p_pooled"] for t in fam])
        for t, pa in zip(fam, padj):
            t["p_holm"] = pa
        pooled_tests.extend(fam)
    pdf = pd.DataFrame(pooled_tests)
    pdf.to_csv(os.path.join(OUT, "replication_pooled_tests.csv"), index=False)
    key = pdf[pdf.apply(lambda r: (r["arch"], r["component"]) in CRITICAL, axis=1)]
    print(key.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nCRITICAL-CELL REPLICATION (certified = beats ER and twin):")
    summ = []
    for arch, comp in sorted(CRITICAL):
        sub = tdf[(tdf["arch"] == arch) & (tdf["component"] == comp)]
        n_cert = int(sub["certified"].sum())
        n_dir = int((sub["llm_mean"] < sub["twin_mean"]).sum())
        summ.append({"cell": f"{arch}:{comp}", "certified": n_cert,
                     "direction_consistent": n_dir, "n_replicates": len(sub)})
        print(f"  {arch} {comp}: certified {n_cert}/{len(sub)}, "
              f"direction {n_dir}/{len(sub)}")
        print(sub[["dataset", "model", "llm_mean", "twin_mean", "er_mean",
                   "p_twin_holm", "p_er", "certified"]]
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    # T0 silence check
    t0 = tdf[(tdf["arch"] == "T0")]
    print(f"\nT0 silence: {int(t0['certified'].sum())} certified cells "
          f"across {len(t0)} tests (expected ~0)")
    pd.DataFrame(summ).to_csv(os.path.join(OUT, "replication_summary.csv"),
                              index=False)


if __name__ == "__main__":
    main()

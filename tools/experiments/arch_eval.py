# tools/experiments/arch_eval.py
"""
Density-conditioned component evaluation + the three-stage attribution matrix
for the in-vivo architecture grid.

Inputs : results/experiments/arch_runs/{arch}_{scorer}_{class}/seed{s}/edges_sim.csv
         (scorer in {llm, twin, llmperm}) + conditional ER replicates (100/class)
Outputs (experiments/arch_eval/):
  arch_conditional_eval.csv   per-run component errors
  arch_tests.csv              one-sided fidelity tests (LLM better than ER / twin)
  arch_detectability.csv      two-sided LLM-vs-twin tests + bootstrap CI + TOST
  arch_perm_attribution.csv   LLM vs label-permuted LLM (two-sided)
  identifiability_matrix.csv  legacy '>' '~' '0' coding (fidelity-improving)
  attribution_matrix.csv      three-stage coding (see below)
  arch_descriptives.csv       pooled component errors

Three-stage coding per (architecture, component), following the separation of
policy DETECTABILITY (does the policy change the structure at all?), FIDELITY
EFFECT (does the change move the structure toward or away from the observed
network?), and SOCIAL ATTRIBUTION (does an improvement survive label
permutation?):

  "0"   no detected policy effect: two-sided LLM-vs-twin stratified permutation
        test, Holm within component family, p >= .05.  Sub-flag:
          "0="  equivalent to the twin at the machinery-relative margin: the
                90% site-stratified bootstrap CI of the pooled LLM-twin
                difference lies within +/- Delta_mach, Delta_mach = 0.5 x
                |pooled ER error - pooled twin error| (half of what the
                machinery alone contributes over chance). A stricter margin,
                Delta_sd = 0.5 x pooled within-site twin SD, is reported
                alongside (column equivalent_sd) but is rarely attainable
                at n = 20 runs/arm;
          "0?"  not detected and not equivalent at Delta_mach — undetermined
                at the present power.
  "+"   detected effect, fidelity-IMPROVING vs the twin (one-sided Holm p<.05,
        direction consistent in >=3/4 sites); "++" if it also beats
        conditional ER (the legacy 'identifiable' cell).
  "-"   detected effect, fidelity-DEGRADING vs the twin (two-sided Holm p<.05,
        LLM worse in >=3/4 sites).
  "A"   detected improvement that does NOT survive label permutation
        (presentation-artifact driven).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import networkx as nx

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tools", "experiments"))

from run_conditional_eval import (graph_components, component_errors,  # noqa: E402
                                  project_topm)
from run_null_baselines import load_class, undirected_edge_set, sample_er  # noqa: E402
from audit_common import strat_perm_test, cliffs_delta_by_class, holm  # noqa: E402

CLASSES = ["A", "B", "C", "D"]
ARCHS = ["T0", "T1", "T2", "T3", "T4", "T5"]
COMPONENTS = ["ks_degree", "d_modularity", "d_r_E_deg", "d_clustering",
              "d_assortativity", "d_isolation"]
OUTDIR = os.path.join(ROOT, "experiments", "arch_eval")
EQUIV_SD_MULT = 0.5      # equivalence margin: 0.5 x pooled within-site twin SD
N_BOOT = 5000


def pooled_mean(d, col):
    return d.groupby("class")[col].mean().mean()


def strat_boot_ci(da, db, col, rng, n=N_BOOT, level=0.90):
    """Site-stratified bootstrap CI of pooled(LLM) - pooled(twin)."""
    per = {c: (da[da["class"] == c][col].to_numpy(), db[db["class"] == c][col].to_numpy())
           for c in CLASSES}
    per = {c: v for c, v in per.items() if len(v[0]) and len(v[1])}
    diffs = np.empty(n)
    for i in range(n):
        ma, mb = [], []
        for xa, xb in per.values():
            ma.append(rng.choice(xa, len(xa)).mean()); mb.append(rng.choice(xb, len(xb)).mean())
        diffs[i] = np.mean(ma) - np.mean(mb)
    a = (1 - level) / 2
    return float(np.quantile(diffs, a)), float(np.quantile(diffs, 1 - a))


def twin_sd(db, col):
    """Pooled within-site SD of the twin's run-level errors."""
    v = [db[db["class"] == c][col].var(ddof=1) for c in CLASSES if (db["class"] == c).sum() > 1]
    return float(np.sqrt(np.mean(v))) if v else np.nan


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
                d = os.path.join(ROOT, "results/experiments/arch_runs", f"{arch}_{scorer}_{c}")
                if not os.path.isdir(d):
                    continue
                for sd in sorted(os.listdir(d)):
                    f = os.path.join(d, sd, "edges_sim.csv")
                    if not os.path.isfile(f):
                        continue
                    e = pd.read_csv(f)
                    if e.empty:
                        G = nx.Graph(); G.add_nodes_from(ids)
                    else:
                        G = project_topm(e, m_obs, ids)
                    cc = graph_components(G, nodes)
                    rows.append({"model": f"{arch}_{scorer}", "arch": arch, "scorer": scorer,
                                 "class": c, "rep": sd, "n_kept": G.number_of_edges(),
                                 "m_obs": m_obs, **component_errors(cc, obs_c)})
        rng = np.random.default_rng(2026 + ord(c))
        for rep in range(100):
            G = sample_er(ids, m_obs, rng)
            cc = graph_components(G, nodes)
            rows.append({"model": "er", "arch": "er", "scorer": "-", "class": c, "rep": rep,
                         "n_kept": m_obs, "m_obs": m_obs, **component_errors(cc, obs_c)})
        print(f"[class {c}] done")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTDIR, "arch_conditional_eval.csv"), index=False)
    rng = np.random.default_rng(0)

    def sub(m):
        return df[df["model"] == m]

    def consistency(da, db, col, better=True):
        n_b, n_t = 0, 0
        for c in CLASSES:
            xa, xb = da[da["class"] == c][col], db[db["class"] == c][col]
            if len(xa) and len(xb):
                n_t += 1
                n_b += int(xa.mean() < xb.mean()) if better else int(xa.mean() > xb.mean())
        return n_b, n_t

    # ---------- stage 2 (legacy): one-sided fidelity-improvement tests ----------
    tests, legacy = [], {}
    improve_twin, improve_er = {}, {}
    for comp in COMPONENTS:
        fam = []
        for arch in ARCHS:
            for ref, refname in [("er", "er"), (f"{arch}_twin", "twin")]:
                da, db = sub(f"{arch}_llm"), sub(ref)
                if da.empty or db.empty:
                    continue
                diff, p = strat_perm_test(da, db, comp, rng, alternative="less")
                nb, nt = consistency(da, db, comp)
                fam.append({"component": comp, "arch": arch, "vs": refname, "diff_pooled": diff,
                            "p_perm": p, "cliffs_delta": cliffs_delta_by_class(da, db, comp),
                            "consistency": f"{nb}/{nt}", "n_better": nb, "n_total": nt})
        for t, pa in zip(fam, holm([t["p_perm"] for t in fam])):
            t["p_holm"] = pa
        tests.extend(fam)
        for arch in ARCHS:
            w = {t["vs"]: (t["p_holm"] < .05 and t["n_better"] >= 3 and t["diff_pooled"] < 0)
                 for t in fam if t["arch"] == arch}
            improve_twin[(arch, comp)] = w.get("twin", False)
            improve_er[(arch, comp)] = w.get("er", False)
            legacy[(arch, comp)] = {2: ">", 1: "~", 0: "0"}[int(w.get("twin", False)) + int(w.get("er", False))]

    # ---------- stage 1: two-sided detectability + equivalence ----------
    det_rows, detect, degrade, equiv = [], {}, {}, {}
    for comp in COMPONENTS:
        fam = []
        for arch in ARCHS:
            da, db = sub(f"{arch}_llm"), sub(f"{arch}_twin")
            if da.empty or db.empty:
                continue
            diff, p2 = strat_perm_test(da, db, comp, rng, alternative="two-sided")
            lo, hi = strat_boot_ci(da, db, comp, rng)
            sd = twin_sd(db, comp); delta_sd = EQUIV_SD_MULT * sd
            gap = abs(pooled_mean(sub("er"), comp) - pooled_mean(db, comp)); delta_m = 0.5 * gap
            nb, nt = consistency(da, db, comp, better=True)
            nw, _ = consistency(da, db, comp, better=False)
            fam.append({"component": comp, "arch": arch, "diff_pooled": diff, "p_two_sided": p2,
                        "ci90_lo": lo, "ci90_hi": hi, "twin_sd": sd,
                        "equiv_margin_sd": delta_sd, "equivalent_sd": bool(lo > -delta_sd and hi < delta_sd),
                        "machinery_gap_er_twin": gap, "equiv_margin_mach": delta_m,
                        "equivalent": bool(lo > -delta_m and hi < delta_m),
                        "n_better": nb, "n_worse": nw, "n_total": nt,
                        "cliffs_delta": cliffs_delta_by_class(da, db, comp)})
        for t, pa in zip(fam, holm([t["p_two_sided"] for t in fam])):
            t["p_holm"] = pa
            detect[(t["arch"], t["component"])] = t["p_holm"] < .05
            degrade[(t["arch"], t["component"])] = (t["p_holm"] < .05 and t["diff_pooled"] > 0
                                                    and t["n_worse"] >= 3)
            equiv[(t["arch"], t["component"])] = t["equivalent"]
        det_rows.extend(fam)
    pd.DataFrame(det_rows).to_csv(os.path.join(OUTDIR, "arch_detectability.csv"), index=False)

    # ---------- stage 3: attribution (LLM vs label-permuted LLM) ----------
    perm_tests, survives = [], {}
    for comp in COMPONENTS:
        fam = []
        for arch in ARCHS:
            da, db = sub(f"{arch}_llm"), sub(f"{arch}_llmperm")
            if da.empty or db.empty:
                continue
            diff, p = strat_perm_test(da, db, comp, rng, alternative="two-sided")
            nb, nt = consistency(da, db, comp)
            fam.append({"component": comp, "arch": arch, "vs": "llmperm", "diff_pooled": diff,
                        "p_perm": p, "cliffs_delta": cliffs_delta_by_class(da, db, comp),
                        "consistency": f"{nb}/{nt}"})
        for t, pa in zip(fam, holm([t["p_perm"] for t in fam])):
            t["p_holm"] = pa
            # gain survives permutation if permuted policy is NOT significantly worse
            survives[(t["arch"], t["component"])] = not (t["p_holm"] < .05 and t["diff_pooled"] < 0)
        perm_tests.extend(fam)
    if perm_tests:
        pd.DataFrame(perm_tests).to_csv(os.path.join(OUTDIR, "arch_perm_attribution.csv"), index=False)

    # ---------- three-stage coding ----------
    code = {}
    for arch in ARCHS:
        for comp in COMPONENTS:
            k = (arch, comp)
            if k not in detect:
                code[k] = "?"; continue
            if improve_twin[k]:
                sym = "++" if improve_er[k] else "+"
                if k in survives and not survives[k]:
                    sym = "A"
            elif degrade[k]:
                sym = "-"
            elif detect[k]:
                sym = "+" if False else "±"      # detected, no consistent direction
            else:
                sym = "0=" if equiv[k] else "0?"
            code[k] = sym

    pd.DataFrame(tests).to_csv(os.path.join(OUTDIR, "arch_tests.csv"), index=False)
    mat = pd.DataFrame({comp: {a: legacy.get((a, comp), "?") for a in ARCHS} for comp in COMPONENTS})
    mat.to_csv(os.path.join(OUTDIR, "identifiability_matrix.csv"))
    amat = pd.DataFrame({comp: {a: code.get((a, comp), "?") for a in ARCHS} for comp in COMPONENTS})
    amat.to_csv(os.path.join(OUTDIR, "attribution_matrix.csv"))
    print("\nATTRIBUTION MATRIX  (0= equivalent | 0? undetermined | + improving | ++ improving & beats ER | - degrading | A artifact-driven):")
    print(amat.to_string())
    print("\nLEGACY MATRIX ('>' beats ER+twin, '~' one, '0' neither):")
    print(mat.to_string())

    desc = (df.groupby(["model", "class"])[COMPONENTS].mean().groupby("model").mean().round(3))
    desc.to_csv(os.path.join(OUTDIR, "arch_descriptives.csv"))
    print("\npooled component errors:"); print(desc.to_string())


if __name__ == "__main__":
    main()

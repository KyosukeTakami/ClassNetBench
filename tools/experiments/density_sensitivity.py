# tools/experiments/density_sensitivity.py
"""
PRIMARY density-matched evaluation of the in-vivo grid (three-stage matrix
at a common edge count), plus the edge-shortfall disclosure.

Why: the top-m projection conditions on observed density only when a run has
>= m_obs distinct edges. LLM policies concentrate their choices, so LLM runs
often fall short while their twins do not, and an LLM-vs-twin contrast at the
m_obs projection is partly a contrast at unequal density.

Common edge count. For each (architecture, site):
    m* = min( m_obs , min over the cell's LLM and TWIN runs of the distinct-edge count )
(the label-permuted arm is projected to the same m* but does not enter the
minimum). Every arm — LLM, twin, permuted LLM — is projected to its m*
strongest edges; conditional ER is sampled at m*; the OBSERVED network is
unchanged (component errors are still distances to the observed statistics).

Stage 1 (policy effect on component error): two-sided site-stratified
permutation test LLM vs twin, Holm within component family; 90% site-
stratified bootstrap CI of the pooled difference; equivalence margins
PRIMARY Delta_site = 0.5 x between-site SD of the OBSERVED component (the scale at
which real classrooms differ; undefined for degree KS, which has no observed
statistic -> no equivalence claim), with Delta_mach (half the ER-twin machinery
gap, degenerate at matched density) and Delta_sd (0.5 twin SD) reported alongside.  A raw-statistic check (two-sided
test on the signed component VALUE, not the error) is reported alongside.
Stage 2 (direction): improving (one-sided Holm p<.05 vs twin, >=3/4 sites;
'++' also vs ER(m*)) or degrading (two-sided Holm p<.05, worse in >=3/4).
Stage 3 (label-permutation robustness): for improving cells, does the
permuted policy itself beat the twin at m* (one-sided, Holm; 90% CI)?

Outputs (experiments/arch_eval/):
  density_sens_eval.csv, density_sens_tests.csv, density_shortfall.csv,
  density_mstar.csv, density_attribution_matrix.csv, density_attribution_flags.csv,
  density_raw_tests.csv, t3_pre_post.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import networkx as nx

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools")); sys.path.insert(0, os.path.join(ROOT, "tools", "experiments"))
from run_conditional_eval import graph_components, component_errors, project_topm  # noqa: E402
from run_null_baselines import load_class, undirected_edge_set, sample_er  # noqa: E402
from audit_common import strat_perm_test, cliffs_delta_by_class, holm  # noqa: E402

CLASSES = ["A", "B", "C", "D"]
ARCHS = ["T0", "T1", "T2", "T3", "T4", "T5"]
COMPONENTS = ["ks_degree", "d_modularity", "d_r_E_deg", "d_clustering", "d_assortativity", "d_isolation"]
OUT = os.path.join(ROOT, "experiments", "arch_eval")
RUNS = os.path.join(ROOT, "results", "experiments", "arch_runs")
N_BOOT = 5000


def distinct_edges(e):
    return len({tuple(sorted((a, b))) for a, b in zip(e["source"], e["target"])}) if not e.empty else 0


def pooled(d, col):
    return d.groupby("class")[col].mean().mean()


def boot_ci(da, db, col, rng, n=N_BOOT, level=0.90):
    per = [(da[da["class"] == c][col].to_numpy(), db[db["class"] == c][col].to_numpy()) for c in CLASSES]
    per = [(a, b) for a, b in per if len(a) and len(b)]
    d = np.empty(n)
    for i in range(n):
        d[i] = np.mean([rng.choice(a, len(a)).mean() for a, _ in per]) - np.mean([rng.choice(b, len(b)).mean() for _, b in per])
    q = (1 - level) / 2
    return float(np.quantile(d, q)), float(np.quantile(d, 1 - q))


def twin_sd(db, col):
    v = [db[db["class"] == c][col].var(ddof=1) for c in CLASSES if (db["class"] == c).sum() > 1]
    return float(np.sqrt(np.mean(v))) if v else np.nan


def main():
    rows, short, mstar_rows, obs_vals = [], [], [], []
    for c in CLASSES:
        nodes, edges_obs = load_class(c); ids = nodes["student_id"].tolist()
        G_obs = nx.Graph(); G_obs.add_nodes_from(ids); G_obs.add_edges_from(undirected_edge_set(edges_obs))
        m_obs = G_obs.number_of_edges(); obs_c = graph_components(G_obs, nodes)
        obs_vals.append({k: v for k, v in obs_c.items() if k != 'degree_list'})
        for arch in ARCHS:
            runs = {}
            for scorer in ["llm", "twin", "llmperm"]:
                d = os.path.join(RUNS, f"{arch}_{scorer}_{c}")
                if not os.path.isdir(d):
                    continue
                for sd in sorted(os.listdir(d)):
                    f = os.path.join(d, sd, "edges_sim.csv")
                    if os.path.isfile(f):
                        runs[(scorer, sd)] = pd.read_csv(f)
            if not any(k[0] == "llm" for k in runs) or not any(k[0] == "twin" for k in runs):
                continue
            counts = {k: distinct_edges(e) for k, e in runs.items()}
            m_star = min(m_obs, min(v for k, v in counts.items() if k[0] in ("llm", "twin")))
            mstar_rows.append({"arch": arch, "class": c, "m_obs": m_obs, "m_star": m_star,
                               "min_llm": min(v for k, v in counts.items() if k[0] == "llm"),
                               "min_twin": min(v for k, v in counts.items() if k[0] == "twin")})
            for (scorer, sd), n in counts.items():
                short.append({"arch": arch, "class": c, "scorer": scorer, "rep": sd, "n_distinct": n,
                              "m_obs": m_obs, "shortfall": max(0, m_obs - n) / m_obs, "m_star": m_star})
            for (scorer, sd), e in runs.items():
                G = project_topm(e, m_star, ids) if not e.empty else nx.Graph()
                if e.empty:
                    G.add_nodes_from(ids)
                cc = graph_components(G, nodes)
                rows.append({"model": f"{arch}_{scorer}", "arch": arch, "scorer": scorer, "class": c, "rep": sd,
                             "m_star": m_star, **component_errors(cc, obs_c), **{f"raw_{k}": v for k, v in cc.items() if k != "degree_list" and f"raw_{k}" not in component_errors(cc, obs_c)}})
            rng = np.random.default_rng(7 + ord(c))
            for rep in range(100):
                cc = graph_components(sample_er(ids, m_star, rng), nodes)
                rows.append({"model": f"er_{arch}", "arch": arch, "scorer": "er", "class": c, "rep": rep,
                             "m_star": m_star, **component_errors(cc, obs_c), **{f"raw_{k}": v for k, v in cc.items() if k != "degree_list" and f"raw_{k}" not in component_errors(cc, obs_c)}})
        print(f"[class {c}] done", flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "density_sens_eval.csv"), index=False)
    pd.DataFrame(short).to_csv(os.path.join(OUT, "density_shortfall.csv"), index=False)
    pd.DataFrame(mstar_rows).to_csv(os.path.join(OUT, "density_mstar.csv"), index=False)

    rng = np.random.default_rng(0)
    sub = lambda m: df[df.model == m]  # noqa: E731
    obs_sd = pd.DataFrame(obs_vals).std(ddof=1)
    site_margin = {'ks_degree': np.nan, 'd_modularity': 0.5 * obs_sd['modularity'], 'd_r_E_deg': 0.5 * obs_sd['r_E_deg'],
                   'd_clustering': 0.5 * obs_sd['clustering'], 'd_assortativity': 0.5 * obs_sd['assortativity'],
                   'd_isolation': 0.5 * obs_sd['isolation']}
    raw_of = {"ks_degree": None, "d_modularity": "raw_modularity", "d_r_E_deg": "raw_r_E_deg",
              "d_clustering": "raw_clustering", "d_assortativity": "raw_assortativity", "d_isolation": "raw_isolation"}
    raw_of = {k: (v if v in df.columns else None) for k, v in raw_of.items()}

    def cons(da, db, col, better=True):
        n = 0
        for c in CLASSES:
            xa, xb = da[da["class"] == c][col], db[db["class"] == c][col]
            if len(xa) and len(xb):
                n += int(xa.mean() < xb.mean()) if better else int(xa.mean() > xb.mean())
        return n

    tests, raw_tests, code, flags = [], [], {}, {}
    for comp in COMPONENTS:
        fam = []
        for arch in ARCHS:
            da, db, de = sub(f"{arch}_llm"), sub(f"{arch}_twin"), sub(f"er_{arch}")
            dp = sub(f"{arch}_llmperm")
            if da.empty or db.empty:
                continue
            d2, p2 = strat_perm_test(da, db, comp, rng, alternative="two-sided")
            d1, p1 = strat_perm_test(da, db, comp, rng, alternative="less")
            de1, pe1 = strat_perm_test(da, de, comp, rng, alternative="less")
            lo, hi = boot_ci(da, db, comp, rng)
            gap = abs(pooled(de, comp) - pooled(db, comp)); dm = 0.5 * gap; dsd = 0.5 * twin_sd(db, comp)
            row = {"component": comp, "arch": arch, "m_star_mean": da["m_star"].mean(),
                   "llm": pooled(da, comp), "twin": pooled(db, comp), "er": pooled(de, comp),
                   "llm_minus_twin": d2, "ci90_lo": lo, "ci90_hi": hi, "p_two_sided": p2, "p_less_twin": p1,
                   "llm_minus_er": de1, "p_less_er": pe1, "n_better": cons(da, db, comp), "n_worse": cons(da, db, comp, False),
                   "cliffs_delta": cliffs_delta_by_class(da, db, comp),
                   "equiv_margin_site": site_margin[comp],
                   "equivalent_site": bool(not np.isnan(site_margin[comp]) and lo > -site_margin[comp] and hi < site_margin[comp]),
                   "equiv_margin_mach": dm, "equivalent_mach": bool(lo > -dm and hi < dm),
                   "equiv_margin_sd": dsd, "equivalent_sd": bool(lo > -dsd and hi < dsd)}
            if not dp.empty:
                dpt, ppt = strat_perm_test(dp, db, comp, rng, alternative="less")
                plo, phi = boot_ci(dp, db, comp, rng)
                row.update({"perm_minus_twin": dpt, "p_perm_less_twin": ppt, "perm_ci90_lo": plo, "perm_ci90_hi": phi,
                            "perm_n_better": cons(dp, db, comp)})
            fam.append(row)
            rc = raw_of[comp]
            if rc:
                rd, rp = strat_perm_test(da, db, rc, rng, alternative="two-sided")
                raw_tests.append({"component": comp, "arch": arch, "raw_stat": rc, "llm_minus_twin_raw": rd, "p_two_sided_raw": rp})
        for t, pa in zip(fam, holm([t["p_two_sided"] for t in fam])):
            t["p_holm_two_sided"] = pa
        for t, pa in zip(fam, holm([t["p_less_twin"] for t in fam])):
            t["p_holm_less_twin"] = pa
        for t, pa in zip(fam, holm([t["p_less_er"] for t in fam])):
            t["p_holm_less_er"] = pa
        pf = [t for t in fam if "p_perm_less_twin" in t]
        for t, pa in zip(pf, holm([t["p_perm_less_twin"] for t in pf])):
            t["p_holm_perm_less_twin"] = pa
        for t in fam:
            k = (t["arch"], comp)
            imp = t["p_holm_less_twin"] < .05 and t["n_better"] >= 3 and t["llm_minus_twin"] < 0
            imp_er = t["p_holm_less_er"] < .05 and t["llm_minus_er"] < 0
            deg = t["p_holm_two_sided"] < .05 and t["llm_minus_twin"] > 0 and t["n_worse"] >= 3
            det = t["p_holm_two_sided"] < .05
            if imp:
                sym = "++" if imp_er else "+"
                if "p_holm_perm_less_twin" in t:
                    ok = t["p_holm_perm_less_twin"] < .05 and t["perm_n_better"] >= 3
                    flags[k] = "perm-robust" if ok else "label-\ndependent"
                    if not ok:
                        sym = "A"
            elif deg:
                sym = "-"
            elif det:
                sym = "±"
            else:
                sym = "0=" if t["equivalent_site"] else "0?"
            code[k] = sym
        tests.extend(fam)
    T = pd.DataFrame(tests); T.to_csv(os.path.join(OUT, "density_sens_tests.csv"), index=False)
    pd.DataFrame(raw_tests).to_csv(os.path.join(OUT, "density_raw_tests.csv"), index=False)
    M = pd.DataFrame({comp: {a: code.get((a, comp), "?") for a in ARCHS} for comp in COMPONENTS})
    M.to_csv(os.path.join(OUT, "density_attribution_matrix.csv"))
    pd.DataFrame([{"arch": a, "component": c, "flag": f} for (a, c), f in flags.items()]).to_csv(
        os.path.join(OUT, "density_attribution_flags.csv"), index=False)
    # legacy name kept for the appendix table
    M.map(lambda x: {"0=": "0", "0?": "0"}.get(x, x)).to_csv(os.path.join(OUT, "density_sens_matrix.csv"))

    # T3 modularity pre/post density matching (in-vivo), from arch_detectability.csv
    try:
        pre = pd.read_csv(os.path.join(OUT, "arch_detectability.csv"))
        pre = pre[(pre.arch == "T3") & (pre.component == "d_modularity")].iloc[0]
        post = T[(T.arch == "T3") & (T.component == "d_modularity")].iloc[0]
        pd.DataFrame([{"analysis": "observed-density projection (m_obs)", "llm_minus_twin": pre["diff_pooled"],
                       "ci90_lo": pre["ci90_lo"], "ci90_hi": pre["ci90_hi"], "p_two_sided_holm": pre["p_holm"]},
                      {"analysis": "matched edge count (m*)", "llm_minus_twin": post["llm_minus_twin"],
                       "ci90_lo": post["ci90_lo"], "ci90_hi": post["ci90_hi"], "p_two_sided_holm": post["p_holm_two_sided"]}]
                     ).to_csv(os.path.join(OUT, "t3_pre_post.csv"), index=False)
    except Exception as ex:  # noqa: BLE001
        print("t3_pre_post skipped:", ex)

    pd.set_option("display.width", 230)
    print("\nDENSITY-MATCHED THREE-STAGE MATRIX:"); print(M.to_string())
    print("\nflags:", flags)
    print("\nm* per arch x class:"); print(pd.DataFrame(mstar_rows).pivot(index="arch", columns="class", values="m_star").to_string())
    print("\nraw-statistic two-sided tests (LLM vs twin):")
    print(pd.DataFrame(raw_tests).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

# tools/experiments/scale_matched_twin.py
"""
Scale-matched twin check for the fixed-volume architectures (T0, T3, T5).

Background. The volume-matched random twin draws i.i.d. Uniform(0,1) scores
when the architecture fixes the selection volume (top-k or quota); the
empirical LLM score sample is used only where a score threshold binds
(T1, T2, T4). Under the calibrated 'rank' weight rule the score magnitude
never enters the edge dynamics, but under the 'score' and 'rank*score' rules
it enters as the per-selection weight increment, so the twin's increments
(top order statistics of 30 uniforms) and the LLM's (its own discrete scale)
differ in dispersion. This script re-runs every fixed-volume twin cell with
scores drawn i.i.d. from the audited model's empirical score sample instead
(the *scale-matched twin*, scorer tag 'twinemp'), everything else unchanged,
and re-tests LLM vs twin at matched edge counts.

Runs (skipped if present):
  in-vivo : results/experiments/arch_runs/{T0,T3,T5}_twinemp_{A..D}/seed{0..4}
  public  : results/experiments/bench_runs/{T0,T3,T5}_{model}_twinemp_{dataset}/seed{s}
Outputs:
  experiments/arch_eval/scale_matched_twin_tests.csv          (in-vivo, per arch x component)
  experiments/bench_replication/scale_matched_twin_bench.csv  (public, per arch x model x dataset x component)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import networkx as nx

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in ["src", "tools", "classnetbench", os.path.join("tools", "experiments")]:
    sys.path.insert(0, os.path.join(ROOT, p))
assert os.environ.get("PYTHONHASHSEED") == "0", "run with PYTHONHASHSEED=0"

from simulate import run_simulate  # noqa: E402
from llm_agent import LLMConfig  # noqa: E402
from datasets import load  # noqa: E402
from run_null_baselines import load_class, undirected_edge_set  # noqa: E402
from run_conditional_eval import graph_components, component_errors, project_topm  # noqa: E402
from audit_common import strat_perm_test, holm  # noqa: E402

FIXED = ["T0", "T3", "T5"]
CLASSES = ["A", "B", "C", "D"]
COMPONENTS = ["ks_degree", "d_modularity", "d_r_E_deg", "d_clustering", "d_assortativity", "d_isolation"]
SEEDS_INVIVO = [0, 1, 2, 3, 4]
PUBLIC = {"gpt4omini": [0, 1, 2, 3, 4], "claude_haiku45": [0, 1, 2, 3, 4],
          "gemini36flash": [0, 1, 2, 3, 4], "qwen3_32b": [0, 1]}
DATASETS = ["knecht_klas12b", "glasgow_s50"]
ARCH_RUNS = os.path.join(ROOT, "results", "experiments", "arch_runs")
BENCH_RUNS = os.path.join(ROOT, "results", "experiments", "bench_runs")
N_PERM = 10_000


def distinct(e):
    return len({tuple(sorted((a, b))) for a, b in zip(e["source"], e["target"])}) if not e.empty else 0


def score_dist_file(model):
    return os.path.join(ROOT, "experiments", f"twin_score_dist_{model}.json")


def run_twin(nodes, edges, outdir, params, seed):
    if os.path.isfile(os.path.join(outdir, "edges_sim.csv")):
        return
    os.makedirs(outdir, exist_ok=True)
    cfg = LLMConfig(provider="random", model="none", temperature=0.0, seed=seed)
    run_simulate(nodes=nodes, observed_edges=edges, outdir=outdir, T=20,
                 params=dict(params), seed=seed, llm_cfg=cfg, init_graph="empty")


def perm_two_sided(a, b, rng, n=N_PERM):
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = a.mean() - b.mean()
    pool = np.concatenate([a, b]); cnt = 0
    for _ in range(n):
        rng.shuffle(pool)
        if abs(pool[:len(a)].mean() - pool[len(a):].mean()) >= abs(obs) - 1e-12:
            cnt += 1
    return float(obs), (cnt + 1) / (n + 1)


# ------------------------------------------------------------------ in-vivo
def invivo():
    rows = []
    for c in CLASSES:
        nodes, edges = load_class(c); ids = nodes["student_id"].tolist()
        G_obs = nx.Graph(); G_obs.add_nodes_from(ids); G_obs.add_edges_from(undirected_edge_set(edges))
        m_obs = G_obs.number_of_edges(); obs_c = graph_components(G_obs, nodes)
        for arch in FIXED:
            with open(os.path.join(ROOT, "results/experiments/arch_calib", f"{arch}_{c}", "best_params.json")) as f:
                params = json.load(f)
            assert params.get("choice_mode", "topk") == "topk"
            params["twin_score_dist_file"] = score_dist_file("gpt4omini")
            for s in SEEDS_INVIVO:
                run_twin(nodes, edges, os.path.join(ARCH_RUNS, f"{arch}_twinemp_{c}", f"seed{s}"), params, s)
            runs = {}
            for scorer in ["llm", "twin", "twinemp"]:
                for f in sorted(glob.glob(os.path.join(ARCH_RUNS, f"{arch}_{scorer}_{c}", "seed*", "edges_sim.csv"))):
                    runs[(scorer, os.path.basename(os.path.dirname(f)))] = pd.read_csv(f)
            counts = {k: distinct(e) for k, e in runs.items()}
            m_star_orig = min(m_obs, min(v for k, v in counts.items() if k[0] in ("llm", "twin")))
            m_star_emp = min(m_obs, min(v for k, v in counts.items() if k[0] in ("llm", "twinemp")))
            for (scorer, sd), e in runs.items():
                for tag, m in (("orig", m_star_orig), ("emp", m_star_emp)):
                    G = project_topm(e, m, ids) if not e.empty else nx.Graph()
                    if e.empty:
                        G.add_nodes_from(ids)
                    cc = graph_components(G, nodes)
                    rows.append({"arch": arch, "class": c, "scorer": scorer, "rep": sd, "mstar_of": tag,
                                 "m_star": m, "weight_rule": params.get("weight_rule"),
                                 **component_errors(cc, obs_c)})
        print(f"[in-vivo {c}] done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "experiments", "arch_eval", "scale_matched_twin_eval.csv"), index=False)

    orig = pd.read_csv(os.path.join(ROOT, "experiments", "arch_eval", "density_sens_tests.csv"))
    rng = np.random.default_rng(11)
    tests = []
    for comp in COMPONENTS:
        fam = []
        for arch in FIXED:
            d = df[(df.arch == arch) & (df.mstar_of == "emp")]
            da, de, dt = d[d.scorer == "llm"], d[d.scorer == "twinemp"], d[d.scorer == "twin"]
            diff, p2 = strat_perm_test(da, de, comp, rng, alternative="two-sided")
            _, p_less = strat_perm_test(da, de, comp, rng, alternative="less")
            tdiff, tp = strat_perm_test(dt, de, comp, rng, alternative="two-sided")
            o = orig[(orig.arch == arch) & (orig.component == comp)].iloc[0]
            rules = df[(df.arch == arch)].groupby("class")["weight_rule"].first().to_dict()
            fam.append({"component": comp, "arch": arch,
                        "weight_rules": "/".join(rules[c] for c in CLASSES),
                        "n_score_rule_cells": sum(r != "rank" for r in rules.values()),
                        "m_star_mean_emp": da["m_star"].mean(),
                        "llm": da.groupby("class")[comp].mean().mean(),
                        "twin_uniform": dt.groupby("class")[comp].mean().mean(),
                        "twin_scale_matched": de.groupby("class")[comp].mean().mean(),
                        "llm_minus_twinemp": diff, "p_two_sided": p2, "p_less": p_less,
                        "uniform_minus_scalematched_twin": tdiff, "p_twins_differ": tp,
                        "orig_llm_minus_twin": o["llm_minus_twin"], "orig_p_holm_two_sided": o["p_holm_two_sided"],
                        "orig_p_holm_less_twin": o["p_holm_less_twin"]})
        for t, pa in zip(fam, holm([t["p_two_sided"] for t in fam])):
            t["p_holm_two_sided"] = pa
        for t, pa in zip(fam, holm([t["p_less"] for t in fam])):
            t["p_holm_less"] = pa
        for t, pa in zip(fam, holm([t["p_twins_differ"] for t in fam])):
            t["p_holm_twins_differ"] = pa
        tests.extend(fam)
    T = pd.DataFrame(tests)
    T["detected_orig"] = T["orig_p_holm_two_sided"] < .05
    T["detected_scale_matched"] = T["p_holm_two_sided"] < .05
    T["verdict_changed"] = T["detected_orig"] != T["detected_scale_matched"]
    T.to_csv(os.path.join(ROOT, "experiments", "arch_eval", "scale_matched_twin_tests.csv"), index=False)
    return T


# ------------------------------------------------------------------ public
def public():
    rows = []
    for dsname in DATASETS:
        ds = load(dsname); nodes = ds["nodes"]; ids = nodes["student_id"].tolist()
        G_obs = nx.Graph(); G_obs.add_nodes_from(ids); G_obs.add_edges_from(undirected_edge_set(ds["edges"]))
        m_obs = G_obs.number_of_edges(); obs_c = graph_components(G_obs, nodes, focal=ds["focal_trait"])
        for arch in FIXED:
            with open(os.path.join(ROOT, "results/experiments/bench_calib", f"{arch}_{dsname}", "best_params.json")) as f:
                base = json.load(f)
            base["trait_keys"] = ds["traits"]
            for model, seeds in PUBLIC.items():
                if not os.path.isdir(os.path.join(BENCH_RUNS, f"{arch}_{model}_llm_{dsname}")):
                    continue
                params = dict(base); params["twin_score_dist_file"] = score_dist_file(model)
                for s in seeds:
                    run_twin(nodes, ds["edges"], os.path.join(BENCH_RUNS, f"{arch}_{model}_twinemp_{dsname}", f"seed{s}"), params, s)
                runs = {}
                for scorer in ["llm", "twin", "twinemp"]:
                    for f in sorted(glob.glob(os.path.join(BENCH_RUNS, f"{arch}_{model}_{scorer}_{dsname}", "seed*", "edges_sim.csv"))):
                        runs[(scorer, os.path.basename(os.path.dirname(f)))] = pd.read_csv(f)
                counts = {k: distinct(e) for k, e in runs.items()}
                m_star = min(m_obs, min(v for k, v in counts.items() if k[0] in ("llm", "twinemp")))
                for (scorer, sd), e in runs.items():
                    for tag, m in (("mobs", m_obs), ("mstar", m_star)):
                        G = project_topm(e, m, ids) if not e.empty else nx.Graph()
                        if e.empty:
                            G.add_nodes_from(ids)
                        cc = graph_components(G, nodes, focal=ds["focal_trait"])
                        rows.append({"dataset": dsname, "arch": arch, "model": model, "scorer": scorer, "rep": sd,
                                     "projection": tag, "m": m, "weight_rule": base.get("weight_rule"),
                                     **component_errors(cc, obs_c)})
        print(f"[public {dsname}] done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "experiments", "bench_replication", "scale_matched_twin_bench_eval.csv"), index=False)
    rng = np.random.default_rng(12)
    tests = []
    for (dsname, arch, model), d0 in df.groupby(["dataset", "arch", "model"]):
        for proj in ["mobs", "mstar"]:
            d = d0[d0.projection == proj]
            fam = []
            for comp in COMPONENTS:
                a = d[d.scorer == "llm"][comp].to_numpy()
                t = d[d.scorer == "twin"][comp].to_numpy()
                e = d[d.scorer == "twinemp"][comp].to_numpy()
                diff_e, p_e = perm_two_sided(a, e, rng)
                diff_t, p_t = perm_two_sided(a, t, rng)
                dtt, p_tt = perm_two_sided(t, e, rng)
                fam.append({"dataset": dsname, "arch": arch, "model": model, "projection": proj, "component": comp,
                            "weight_rule": d["weight_rule"].iloc[0], "n_llm": len(a), "n_twin": len(t), "n_twinemp": len(e),
                            "llm": a.mean(), "twin_uniform": t.mean(), "twin_scale_matched": e.mean(),
                            "llm_minus_twin": diff_t, "p_llm_vs_twin": p_t,
                            "llm_minus_twinemp": diff_e, "p_llm_vs_twinemp": p_e,
                            "uniform_minus_scalematched_twin": dtt, "p_twins_differ": p_tt})
            for t_, pa in zip(fam, holm([x["p_llm_vs_twin"] for x in fam])):
                t_["p_holm_llm_vs_twin"] = pa
            for t_, pa in zip(fam, holm([x["p_llm_vs_twinemp"] for x in fam])):
                t_["p_holm_llm_vs_twinemp"] = pa
            tests.extend(fam)
    T = pd.DataFrame(tests)
    T["sign_agrees"] = np.sign(T["llm_minus_twin"]) == np.sign(T["llm_minus_twinemp"])
    T["detected_orig"] = T["p_holm_llm_vs_twin"] < .05
    T["detected_scale_matched"] = T["p_holm_llm_vs_twinemp"] < .05
    T["verdict_changed"] = T["detected_orig"] != T["detected_scale_matched"]
    T.to_csv(os.path.join(ROOT, "experiments", "bench_replication", "scale_matched_twin_bench.csv"), index=False)
    return T


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    Ti = invivo()
    print("\nIN-VIVO (matched edge counts; LLM vs scale-matched twin), Holm within component family over T0/T3/T5:")
    print(Ti[["component", "arch", "weight_rules", "llm", "twin_uniform", "twin_scale_matched", "llm_minus_twinemp",
              "p_holm_two_sided", "orig_llm_minus_twin", "orig_p_holm_two_sided", "uniform_minus_scalematched_twin",
              "p_holm_twins_differ", "verdict_changed"]].round(4).to_string(index=False))
    Tp = public()
    print("\nPUBLIC: verdict changes (Holm within cell):", int(Tp["verdict_changed"].sum()), "of", len(Tp),
          "| sign disagreements:", int((~Tp["sign_agrees"]).sum()),
          "| twins differ (raw p<.05):", int((Tp["p_twins_differ"] < .05).sum()))
    print(Tp[Tp["verdict_changed"] | (Tp["p_twins_differ"] < .05)][
        ["dataset", "arch", "model", "projection", "component", "weight_rule", "llm", "twin_uniform", "twin_scale_matched",
         "p_holm_llm_vs_twin", "p_holm_llm_vs_twinemp", "p_twins_differ"]].round(4).to_string(index=False))

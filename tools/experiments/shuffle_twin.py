# tools/experiments/shuffle_twin.py
"""
Decision-level identity-shuffle twin (a stronger architecture-matched null).

For every logged LLM decision we keep the decision's own score vector, its
selection count, and its candidate pool, and only permute WHICH pool members
receive those scores (a uniform random re-assignment within the decision).
Edge dynamics are then replayed with the architecture's calibrated parameters.
Unlike the i.i.d. twin, this preserves per-agent, per-round, per-decision score
distributions and volumes exactly; what it destroys is only the mapping from
scores to identities.  Valid for architectures whose decisions do not depend on
the evolving graph (T0, T1, T2, T5); memory architectures (T3, T4) are excluded
because their logged decisions are conditional on the graph the LLM produced.

Inputs : results/experiments/arch_runs/{arch}_llm_{class}/seed{s}/interaction_log.csv
         experiments/arch_calib/{arch}_{class}.json
Outputs: experiments/arch_eval/shuffle_twin_eval.csv   (per-run component errors)
         experiments/arch_eval/shuffle_twin_tests.csv  (LLM vs shuffle-twin, per component)
Requires PYTHONHASHSEED=0 (pool replay uses hash()).
"""
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import networkx as nx

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in ["src", "tools", os.path.join("tools", "experiments")]:
    sys.path.insert(0, os.path.join(ROOT, p))
assert os.environ.get("PYTHONHASHSEED") == "0"

from run_conditional_eval import graph_components, component_errors, project_topm  # noqa: E402
from run_null_baselines import load_class, undirected_edge_set  # noqa: E402
import replay_recalibrate as _rr  # noqa: E402
from replay_recalibrate import load_log, replay  # noqa: E402


def _rw_from_json(spec, top_k):
    """simulate.py semantics: None/'' -> 1/(i+1); else csv floats padded with last."""
    if spec is None or (isinstance(spec, str) and spec.strip().lower() in ("none", "")):
        return [1.0 / (i + 1) for i in range(top_k)]
    ws = [float(x) for x in str(spec).split(",") if x.strip()]
    if len(ws) < top_k:
        ws += [ws[-1]] * (top_k - len(ws))
    return ws[:top_k]


_rr.rw_list = _rw_from_json   # replay() looks rw_list up in its module namespace
from id_preference_analysis import replay_pools  # noqa: E402
from audit_common import strat_perm_test, cliffs_delta_by_class, holm  # noqa: E402

CLASSES = ["A", "B", "C", "D"]
ARCHS = ["T0", "T1", "T2", "T5"]          # graph-independent decisions only
SEEDS = [0, 1, 2, 3, 4]
COMPONENTS = ["ks_degree", "d_modularity", "d_r_E_deg", "d_clustering",
              "d_assortativity", "d_isolation"]
OUT = os.path.join(ROOT, "experiments", "arch_eval")


def shuffle_log(log, pools, rng):
    """Re-assign each decision's logged (rank, score) slots to random distinct
    pool members. Returns a new log dict with permuted 'dst'."""
    t, src, dst, rank = log["t"], log["src"], log["dst"], log["rank"]
    new_dst = dst.copy()
    # group rows by decision (t, src) preserving order
    idx = {}
    for i in range(len(t)):
        idx.setdefault((int(t[i]), str(src[i])), []).append(i)
    for (tt, s), rows in idx.items():
        pool = pools[(tt, s)]
        k = len(rows)
        pick = rng.sample(pool, k) if k <= len(pool) else pool[:]  # k always <= pool
        for r_i, j in zip(rows, pick):
            new_dst[r_i] = j
    out = dict(log); out["dst"] = np.array(new_dst, dtype=object)
    return out


def W_to_graph(W, ids, m_obs):
    if not W:
        G = nx.Graph(); G.add_nodes_from(ids); return G
    e = pd.DataFrame([{"source": a, "target": b, "weight": w} for (a, b), w in W.items()])
    return project_topm(e, m_obs, ids)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for c in CLASSES:
        nodes, edges_obs = load_class(c)
        ids = nodes["student_id"].tolist()
        G_obs = nx.Graph(); G_obs.add_nodes_from(ids)
        G_obs.add_edges_from(undirected_edge_set(edges_obs))
        m_obs = G_obs.number_of_edges()
        obs_c = graph_components(G_obs, nodes)
        for arch in ARCHS:
            with open(os.path.join(ROOT, "experiments", "arch_calib", f"{arch}_{c}.json")) as f:
                cfg = json.load(f)
            cfg.setdefault("rank_weights", None)
            for s in SEEDS:
                lp = os.path.join(ROOT, "results/experiments/arch_runs", f"{arch}_llm_{c}", f"seed{s}",
                                  "interaction_log.csv")
                if not os.path.isfile(lp):
                    continue
                log = load_log(lp, s)
                log["top_k"] = int(max(log["rank"]))   # per-decision k varies (T5 quota); keep every logged row
                pools = replay_pools(ids, s)
                # (i) replay of the LLM's own log (checks replay fidelity)
                W_llm, _ = replay(log, cfg, ids)
                cc = graph_components(W_to_graph(W_llm, ids, m_obs), nodes)
                rows.append({"model": f"{arch}_llm_replay", "arch": arch, "scorer": "llm_replay",
                             "class": c, "rep": f"seed{s}", **component_errors(cc, obs_c)})
                # (ii) identity-shuffled twin (3 shuffles per LLM run; averaged per run before testing)
                for r in range(3):
                    rng = random.Random(10_000 * s + 100 * r + ord(c))
                    W_sh, _ = replay(shuffle_log(log, pools, rng), cfg, ids)
                    cc = graph_components(W_to_graph(W_sh, ids, m_obs), nodes)
                    rows.append({"model": f"{arch}_shuffle", "arch": arch, "scorer": "shuffle",
                                 "class": c, "rep": f"seed{s}_r{r}", **component_errors(cc, obs_c)})
        print(f"[class {c}] done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "shuffle_twin_eval.csv"), index=False)

    # replay fidelity vs the original evaluation of the same runs
    orig = pd.read_csv(os.path.join(OUT, "arch_conditional_eval.csv"))
    fid = []
    for arch in ARCHS:
        a = orig[orig.model == f"{arch}_llm"].groupby("class")[COMPONENTS].mean()
        b = df[df.model == f"{arch}_llm_replay"].groupby("class")[COMPONENTS].mean()
        fid.append({"arch": arch, "max_abs_dev_pooled": float((a - b).abs().max().max())})
    print("replay fidelity (max |pooled-error deviation| vs original eval):", fid)

    # tests: LLM (original eval) vs shuffle twin; two-sided detectability + one-sided improvement.
    # The 3 shuffles of one LLM run are NOT independent replicates: aggregate them to
    # one value per original run (mean over shuffles) so both arms have n = 5 runs/site.
    df["run"] = df["rep"].str.replace(r"_r\d+$", "", regex=True)
    agg = (df[df.scorer == "shuffle"].groupby(["model", "arch", "scorer", "class", "run"])[COMPONENTS]
           .mean().reset_index().rename(columns={"run": "rep"}))
    agg.to_csv(os.path.join(OUT, "shuffle_twin_eval_by_run.csv"), index=False)
    # PAIRED inference: each shuffle-average is built from the logs of ONE LLM run, so
    # (LLM run, its shuffle-average) form a pair. We test the per-run paired difference
    # d = err(LLM) - mean_shuffles err(shuffle) with a site-stratified sign-flip
    # permutation test (10,000 flips) on the pooled mean of per-site mean differences;
    # Holm within component family. Unpaired stratified tests are kept for reference.
    rng = np.random.default_rng(0)
    N_FLIP = 10_000
    llm = orig[orig.scorer == "llm"].copy(); llm["run"] = llm["rep"]
    agg2 = agg.rename(columns={"rep": "run"})
    tests = []
    for comp in COMPONENTS:
        fam2 = []
        for arch in ARCHS:
            a = llm[llm.arch == arch][["class", "run", comp]].rename(columns={comp: "llm"})
            b = agg2[agg2.arch == arch][["class", "run", comp]].rename(columns={comp: "sh"})
            m = a.merge(b, on=["class", "run"])
            if m.empty:
                continue
            m["d"] = m["llm"] - m["sh"]
            site_means = m.groupby("class")["d"].mean()
            obs = float(site_means.mean())
            # sign-flip within site, pooled statistic = mean of site means
            per_site = [g["d"].to_numpy() for _, g in m.groupby("class")]
            stats = np.empty(N_FLIP)
            for i in range(N_FLIP):
                stats[i] = np.mean([np.mean(x * rng.choice([-1, 1], size=len(x))) for x in per_site])
            p2 = (np.sum(np.abs(stats) >= abs(obs)) + 1) / (N_FLIP + 1)
            p_less = (np.sum(stats <= obs) + 1) / (N_FLIP + 1)
            # unpaired stratified test for reference
            da = orig[orig.model == f"{arch}_llm"]; db = agg[agg.model == f"{arch}_shuffle"]
            d2u, p2u = strat_perm_test(da, db, comp, rng, alternative="two-sided")
            fam2.append({"component": comp, "arch": arch, "n_pairs": len(m),
                         "paired_diff_pooled": obs, "p_two_sided_paired": p2, "p_less_paired": p_less,
                         "n_sites_llm_better": int((site_means < 0).sum()),
                         "llm_mean": float(m.groupby("class")["llm"].mean().mean()),
                         "shuffle_mean": float(m.groupby("class")["sh"].mean().mean()),
                         "p_two_sided_unpaired": p2u})
        for t, pa in zip(fam2, holm([t["p_two_sided_paired"] for t in fam2])):
            t["p_holm_two_sided_paired"] = pa
        for t, pa in zip(fam2, holm([t["p_less_paired"] for t in fam2])):
            t["p_holm_less_paired"] = pa
        tests.extend(fam2)
    T = pd.DataFrame(tests)
    T.to_csv(os.path.join(OUT, "shuffle_twin_tests.csv"), index=False)
    pd.set_option("display.width", 220)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

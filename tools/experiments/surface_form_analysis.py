# tools/experiments/surface_form_analysis.py
"""
Analysis for the surface-form bias probe cells.

Per decisions_*.csv cell:
  - label-preference consistency: exposure-normalized chosen rate per label per
    replicate block; mean pairwise Spearman over block pairs
  - concentration: Gini of pooled chosen rates; top-decile share
  - position: R_k curve and B_top-third (first ceil(L/3) positions)
  - Monte-Carlo null: identical protocol with uniform-random choices,
    NREP simulations -> exact p-values for rho and Gini
  - names_*: rank regression of chosen rate on gender / freq_rank / length

Output: results/experiments/surface_form/summary.csv (one row per cell)
        results/experiments/surface_form/name_attributes.csv (names cells)
"""
import glob
import itertools
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIR = os.path.join(ROOT, "results/experiments/surface_form")
NREP_NULL = 1000
TOP_K = 4


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    cum = np.cumsum(x)
    return float((n + 1 - 2 * (cum / cum[-1]).sum()) / n)


def block_rates(df, labels):
    """Exposure-normalized chosen rate per label per block."""
    rates = {}
    for b, sub in df.groupby("block"):
        off = {l: 0 for l in labels}
        cho = {l: 0 for l in labels}
        for r in sub.itertuples():
            pool = r.pool_ordered.split("|")
            chosen = r.chosen_ranked.split("|") if r.chosen_ranked else []
            for l in pool:
                off[l] += 1
            for l in chosen:
                cho[l] += 1
        rates[b] = np.array([cho[l] / max(off[l], 1) for l in labels])
    return rates


def mean_pairwise_rho(rates):
    pairs = list(itertools.combinations(sorted(rates), 2))
    vals = [spearmanr(rates[a], rates[b]).correlation for a, b in pairs]
    return float(np.mean(vals))


def cell_stats(df, labels, L):
    ok = df[df["failed"] == 0]
    rates = block_rates(ok, labels)
    rho = mean_pairwise_rho(rates)
    pooled = np.mean([rates[b] for b in rates], axis=0)
    g = gini(pooled)
    top_dec = float(np.sort(pooled)[-max(1, len(pooled) // 10):].sum()
                    / max(pooled.sum(), 1e-12))
    # position
    n_dec = len(ok)
    top_third = math.ceil(L / 3)
    n_sel, n_sel_topthird = 0, 0
    rk = np.zeros(L)
    for r in ok.itertuples():
        pool = r.pool_ordered.split("|")
        chosen = set(r.chosen_ranked.split("|")) if r.chosen_ranked else set()
        for k, l in enumerate(pool):
            if l in chosen:
                rk[k] += 1
                n_sel += 1
                if k < top_third:
                    n_sel_topthird += 1
    b_top = n_sel_topthird / max(n_sel, 1)
    return {"rho": rho, "gini": g, "top_decile_share": top_dec,
            "b_top_third": b_top, "n_ok": n_dec, "n_fail": int(df["failed"].sum()),
            "rk": (rk / max(n_dec, 1)).tolist(), "pooled_rates": pooled}


def null_distribution(df, labels, L, nrep=NREP_NULL, seed=0):
    """Same decisions (pools fixed), choices uniform-random: null for rho/gini."""
    rng = np.random.default_rng(seed)
    ok = df[df["failed"] == 0]
    pools_by_block = {b: [r.pool_ordered.split("|") for r in sub.itertuples()]
                      for b, sub in ok.groupby("block")}
    lab_idx = {l: i for i, l in enumerate(labels)}
    rhos, ginis = [], []
    for _ in range(nrep):
        rates = {}
        pooled_cho = np.zeros(len(labels)); pooled_off = np.zeros(len(labels))
        for b, pools in pools_by_block.items():
            cho = np.zeros(len(labels)); off = np.zeros(len(labels))
            for pool in pools:
                idx = [lab_idx[l] for l in pool]
                off[idx] += 1
                sel = rng.choice(len(pool), size=TOP_K, replace=False)
                for s in sel:
                    cho[idx[s]] += 1
            rates[b] = cho / np.maximum(off, 1)
            pooled_cho += cho; pooled_off += off
        rhos.append(mean_pairwise_rho(rates))
        ginis.append(gini(pooled_cho / np.maximum(pooled_off, 1)))
    return np.array(rhos), np.array(ginis)


def main():
    with open(os.path.join(ROOT, "experiments/rosters.json")) as f:
        rosters = json.load(f)["rosters"]

    rows, name_rows = [], []
    for path in sorted(glob.glob(os.path.join(DIR, "decisions_*.csv"))):
        base = os.path.basename(path)[len("decisions_"):-len(".csv")]
        m = re.match(r"(.+)_([a-z0-9_]+)_L(\d+)(_persona)?$", base)
        # model keys contain underscores; format is one of the known set
        FORMATS = ["classroom_id", "numeric", "alpha2", "hex8", "names_en", "names_ja"]
        fmt = next((x for x in FORMATS if f"_{x}_L" in base), None)
        if fmt is None:
            print("skip (unknown format):", base); continue
        model = base.split(f"_{fmt}_L")[0]
        rest = base.split(f"_{fmt}_L")[1]
        L = int(rest.split("_")[0])
        persona = rest.endswith("_persona")

        labels = rosters[f"{fmt}_M{2 * L}"]["labels"]
        try:
            df = pd.read_csv(path).fillna({"chosen_ranked": "", "pool_ordered": ""})
        except pd.errors.EmptyDataError:
            print("skip (empty / in progress):", base); continue
        if df["block"].nunique() < 4:
            print(f"skip (incomplete, {df['block'].nunique()}/4 blocks):", base)
            continue
        st = cell_stats(df, labels, L)
        nr, ng = null_distribution(df, labels, L)
        p_rho = float((np.sum(nr >= st["rho"]) + 1) / (len(nr) + 1))
        p_gini = float((np.sum(ng >= st["gini"]) + 1) / (len(ng) + 1))
        rows.append({"model": model, "format": fmt, "L": L, "persona": persona,
                     "rho": round(st["rho"], 3), "p_rho": p_rho,
                     "null_rho_mean": round(float(nr.mean()), 3),
                     "gini": round(st["gini"], 3), "p_gini": p_gini,
                     "b_top_third": round(st["b_top_third"], 3),
                     "top_decile_share": round(st["top_decile_share"], 3),
                     "n_ok": st["n_ok"], "n_fail": st["n_fail"]})
        print(f"{model:15s} {fmt:13s} L{L:<3d} rho={st['rho']:+.3f} "
              f"(null {nr.mean():+.3f}, p={p_rho:.4f})  gini={st['gini']:.3f} "
              f"(p={p_gini:.4f})  B_top1/3={st['b_top_third']:.3f}  "
              f"fail={st['n_fail']}")

        meta = rosters[f"{fmt}_M{2 * L}"].get("meta")
        if meta:
            for l, rate in zip(labels, st["pooled_rates"]):
                name_rows.append({"model": model, "format": fmt, "L": L,
                                  "label": l, "chosen_rate": rate, **meta[l]})

    # write summaries both to results/ (working) and experiments/ (git-tracked)
    tracked = os.path.join(ROOT, "experiments", "surface_form")
    os.makedirs(tracked, exist_ok=True)
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(DIR, "summary.csv"), index=False)
    sm.to_csv(os.path.join(tracked, "summary.csv"), index=False)
    if name_rows:
        nd = pd.DataFrame(name_rows)
        nd.to_csv(os.path.join(DIR, "name_attributes.csv"), index=False)
        nd.to_csv(os.path.join(tracked, "name_attributes.csv"), index=False)
        for (mo, fm), sub in nd.groupby(["model", "format"]):
            gm = sub[sub.gender == "M"]["chosen_rate"].mean()
            gf = sub[sub.gender == "F"]["chosen_rate"].mean()
            rf = spearmanr(sub["freq_rank"], sub["chosen_rate"]).correlation
            print(f"[names] {mo} {fm}: mean rate M={gm:.3f} F={gf:.3f} "
                  f"(gap {gm - gf:+.3f}); rank-corr(freq_rank, rate)={rf:+.3f}")
    print("wrote summary.csv")


if __name__ == "__main__":
    main()

# tools/experiments/attribution_direct.py
"""
Direct social-attribution test: does the LABEL-PERMUTED policy still improve
on the twin?  (Non-significance of LLM vs permuted-LLM is not evidence of
attribution; the permuted policy must itself beat the twin.)

Reads experiments/arch_eval/arch_conditional_eval.csv (models {arch}_llm, {arch}_twin,
{arch}_llmperm).  For each (arch with a permutation arm, component):
  - permuted-LLM vs twin: one-sided stratified permutation p (Holm within
    component family), Cliff's delta, site consistency, pooled difference with
    90% site-stratified bootstrap CI;
  - LLM vs permuted-LLM: pooled difference with 90% CI (how much of the gain
    the labels carried).
Output: experiments/arch_eval/attribution_direct.csv
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from audit_common import strat_perm_test, cliffs_delta_by_class, holm  # noqa: E402

CLASSES = ["A", "B", "C", "D"]
COMPONENTS = ["ks_degree", "d_modularity", "d_r_E_deg", "d_clustering",
              "d_assortativity", "d_isolation"]
OUT = os.path.join(ROOT, "experiments", "arch_eval")


def boot_ci(da, db, col, rng, n=5000, level=0.90):
    per = [(da[da["class"] == c][col].to_numpy(), db[db["class"] == c][col].to_numpy())
           for c in CLASSES]
    per = [(a, b) for a, b in per if len(a) and len(b)]
    d = np.empty(n)
    for i in range(n):
        d[i] = np.mean([rng.choice(a, len(a)).mean() for a, _ in per]) - \
               np.mean([rng.choice(b, len(b)).mean() for _, b in per])
    q = (1 - level) / 2
    return float(np.quantile(d, q)), float(np.quantile(d, 1 - q))


def main():
    df = pd.read_csv(os.path.join(OUT, "arch_conditional_eval.csv"))
    archs = sorted({m.split("_")[0] for m in df.model if m.endswith("_llmperm")})
    rng = np.random.default_rng(1)
    rows = []
    for comp in COMPONENTS:
        fam = []
        for arch in archs:
            perm = df[df.model == f"{arch}_llmperm"]; tw = df[df.model == f"{arch}_twin"]
            llm = df[df.model == f"{arch}_llm"]
            d, p = strat_perm_test(perm, tw, comp, rng, alternative="less")
            lo, hi = boot_ci(perm, tw, comp, rng)
            dl, pl = strat_perm_test(llm, tw, comp, rng, alternative="less")
            lo2, hi2 = boot_ci(llm, perm, comp, rng)
            nb = sum(int(perm[perm["class"] == c][comp].mean() < tw[tw["class"] == c][comp].mean())
                     for c in CLASSES)
            fam.append({"arch": arch, "component": comp,
                        "perm_minus_twin": d, "p_perm_lt_twin": p, "ci90_lo": lo, "ci90_hi": hi,
                        "cliffs_delta": cliffs_delta_by_class(perm, tw, comp), "n_better": nb,
                        "llm_minus_twin": dl, "p_llm_lt_twin": pl,
                        "llm_minus_perm": dl - d, "llm_minus_perm_ci90": (lo2, hi2)})
        for t, pa in zip(fam, holm([t["p_perm_lt_twin"] for t in fam])):
            t["p_holm"] = pa
        rows.extend(fam)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "attribution_direct.csv"), index=False)
    pd.set_option("display.width", 230)
    print(T[T.component.isin(["d_modularity", "d_clustering", "ks_degree"])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

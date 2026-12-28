# tools/experiments/two_space_t2t5.py
"""
Two-space popularity analysis for the label-permuted arms of the improving
architectures (T2, T5) — does the improvement follow PEOPLE or LABELS?

For each permuted run (seed s) we reconstruct the displayed-label bijection
(simulate.py: random.Random(seed + 424242).shuffle over sorted ids) and count,
per student, how often they were chosen (interaction_log 'target', which is
logged in REAL-id space). Cross-seed Spearman consistency of chosen counts is
computed (i) in real-student space and (ii) after mapping each student to the
label they DISPLAYED in that run. If the T2/T5 improvement is carried by the
persons' traits (convergent popularity of trait-attractive alters), popularity
should be consistent across seeds in real space and not in label space; the
converse indicates a label mechanism. We also report the Spearman correlation
between per-student chosen counts and the trait profile the policy converges
on (extraversion z), per seed.

Outputs: experiments/arch_eval/two_space_t2t5.csv (+ stdout)
"""
import itertools
import os
import random
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from run_null_baselines import load_class  # noqa: E402

CLASSES = ["A", "B", "C", "D"]
ARCHS = ["T2", "T5", "T3"]
RUNS = os.path.join(ROOT, "results", "experiments", "arch_runs")


def perm_map(ids, seed):
    all_ids = sorted(ids); shuf = all_ids.copy()
    random.Random(seed + 424242).shuffle(shuf)
    return dict(zip(all_ids, shuf))


def mean_pair_rho(vecs):
    keys = sorted(vecs)
    cors = [spearmanr(vecs[a], vecs[b]).correlation for a, b in itertools.combinations(keys, 2)]
    return float(np.mean(cors)), len(cors)


def main():
    rows = []
    for arch in ARCHS:
        for c in CLASSES:
            nodes, _ = load_class(c); ids = nodes["student_id"].astype(str).tolist()
            ez = dict(zip(nodes["student_id"].astype(str), nodes["BFI_E_z"].astype(float)))
            for scorer in ["llmperm", "llm"]:
                d = os.path.join(RUNS, f"{arch}_{scorer}_{c}")
                if not os.path.isdir(d):
                    continue
                real, disp, r_trait = {}, {}, []
                for sd in sorted(os.listdir(d)):
                    f = os.path.join(d, sd, "interaction_log.csv")
                    if not os.path.isfile(f):
                        continue
                    seed = int(sd.replace("seed", "")); log = pd.read_csv(f)
                    cnt = log["target"].astype(str).value_counts()
                    real_vec = np.array([cnt.get(i, 0) for i in ids], dtype=float)
                    real[seed] = real_vec
                    r_trait.append(spearmanr(real_vec, [ez[i] for i in ids]).correlation)
                    if scorer == "llmperm":
                        pm = perm_map(ids, seed)            # real -> displayed label
                        # popularity indexed by displayed label: label L's count = count of the student who wore L
                        inv = {v: k for k, v in pm.items()}
                        disp[seed] = np.array([cnt.get(inv[lab], 0) for lab in ids], dtype=float)
                if len(real) < 2:
                    continue
                rho_real, npair = mean_pair_rho(real)
                rho_disp = mean_pair_rho(disp)[0] if disp else np.nan
                rows.append({"arch": arch, "scorer": scorer, "class": c, "n_seeds": len(real),
                             "rho_real_student": rho_real, "rho_displayed_label": rho_disp,
                             "rho_pop_vs_extraversion_mean": float(np.mean(r_trait))})
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(ROOT, "experiments", "arch_eval", "two_space_t2t5.csv"), index=False)
    pd.set_option("display.width", 200)
    print(T.round(3).to_string(index=False))
    print("\npooled over classes:")
    print(T.groupby(["arch", "scorer"])[["rho_real_student", "rho_displayed_label", "rho_pop_vs_extraversion_mean"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()

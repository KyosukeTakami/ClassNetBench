# tools/id_preference_analysis.py
"""
Log-based tests for identifier-induced structure (reviewer points).

1. ID-preference consistency: per model x class, each student's
   exposure-normalized "chosen rate" (times chosen / times offered) per
   seed; mean pairwise cross-seed Spearman. ~0 under no ID preference
   (random-score / rule validate the measure).

2. Displayed-ID-space consistency for the ID-permutation control:
   the same statistic computed on DISPLAYED labels (reconstructing each
   run's bijection). "Model prefers labels, not students" predicts
   real-student-space ~0 but displayed-label-space ~ default level.

3. Position-bias curve: P(chosen | presented position) per model.
   NOTE: candidate order is randomized per decision BY CONSTRUCTION
   (random.Random(rng_seed).sample returns candidates in random selection
   order, and n_candidates=39 > pool=30 always), so positional bias cannot
   produce cross-seed ID consistency; this analysis quantifies the position
   effect itself.

Pool reconstruction replays the exact rng streams of simulate.py
(PYTHONHASHSEED=0 required) and is validated per run by checking that
every logged chosen target is contained in the reconstructed pool.

Outputs: results/paper/conditional/id_preference_consistency.csv
         results/paper/conditional/id_position_bias.csv
"""
import itertools
import json
import os
import random
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
assert os.environ.get("PYTHONHASHSEED") == "0", "run with PYTHONHASHSEED=0"

CLASSES = ["A", "B", "C", "D"]
T = 20
POOL = 30

MODELS = {
    "random_score":    "sim_random_score_{c}",
    "rule":            "sim_rule_{c}",
    "gpt4omini":       "sim_llm_{c}",
    "gpt54nano":       "sim_gpt54nano_{c}",
    "gpt54mini":       "sim_gpt54mini_{c}",
    "gpt54":           "sim_gpt54_{c}",
    "claude_haiku45":  "sim_claude_haiku45_{c}",
    "claude_sonnet5":  "sim_claude_sonnet5_{c}",
    "gemini36flash":   "sim_gemini36flash_{c}",
    "idperm_mini":     "sim_idperm_mini_{c}",
    "abl_persona":     "sim_abl_persona_mini_{c}",
    "abl_climate":     "sim_abl_climate_mini_{c}",
    "abl_both":        "sim_abl_both_mini_{c}",
}


def replay_pools(ids, seed):
    """Replay candidate-pool sampling exactly. Returns
    {(t, agent): ordered_pool_list} — order = order presented in the prompt."""
    pools = {}
    order = list(ids)
    random.seed(seed)  # matches set_seed at start of run_simulate
    np.random.seed(seed % (2**32 - 1))
    for t in range(1, T + 1):
        random.shuffle(order)
        for i in order:
            rng_seed = int(seed + 100000 * t + hash(str(i)) % 10000)
            cands = [j for j in order if j != i]
            if len(cands) <= POOL:
                pool = list(cands)
            else:
                pool = random.Random(rng_seed).sample(cands, k=POOL)
            pools[(t, i)] = pool
    return pools


def offered_counts(pools, ids):
    counts = {i: 0 for i in ids}
    for pool in pools.values():
        for j in pool:
            counts[j] += 1
    return counts


def run_permutation(ids, seed):
    """Reconstruct the per-run displayed-ID bijection of simulate.py."""
    all_ids = sorted(ids)
    shuf = all_ids.copy()
    random.Random(seed + 424242).shuffle(shuf)
    return dict(zip(all_ids, shuf))


def mean_pairwise_spearman(rates):
    cors = [spearmanr(rates[a], rates[b]).correlation
            for a, b in itertools.combinations(sorted(rates), 2)]
    return float(np.mean(cors)), float(np.std(cors)), len(cors)


def main():
    rows, pos_rows = [], []
    for model, pat in MODELS.items():
        for c in CLASSES:
            d = os.path.join(ROOT, "results/paper", pat.format(c=c))
            if not os.path.isdir(d):
                continue
            nodes = pd.read_csv(os.path.join(ROOT, f"data_sna/{c}_traits.csv"))
            ids = nodes["student_id"].astype(str).tolist()
            rates, rates_disp = {}, {}
            pos_chosen = np.zeros(POOL)
            pos_offered = 0
            for sd in sorted(os.listdir(d)):
                f = os.path.join(d, sd, "interaction_log.csv")
                if not os.path.isfile(f):
                    continue
                seed = int(sd.replace("seed", ""))
                log = pd.read_csv(f)

                if model == "rule":
                    # DummyLLM scores ALL candidates (no pool sampling):
                    # exposure is uniform; no prompt, so no position analysis.
                    pools = None
                    offered = {i: (T * (len(ids) - 1)) for i in ids}
                else:
                    pools = replay_pools(ids, seed)
                    # --- validation: every logged choice must lie in its pool ---
                    viol = sum(
                        1 for r in log.itertuples()
                        if str(r.target) not in pools.get((int(r.t), str(r.source)), ()))
                    if viol:
                        # Run predates PYTHONHASHSEED pinning: exact pools are
                        # unrecoverable. Exposure is uniform in expectation
                        # (each student offered ~POOL/(n-1) per decision), so
                        # fall back to expected-uniform exposure and skip the
                        # position analysis for this run.
                        print(f"  [warn] {model} {c} {sd}: {viol}/{len(log)} "
                              f"choices outside reconstructed pool -> uniform-"
                              f"exposure fallback, no position analysis")
                        pools = None
                        offered = {i: T * POOL for i in ids}
                    else:
                        offered = offered_counts(pools, ids)
                chosen = log["target"].astype(str).value_counts().to_dict()
                rates[sd] = np.array([
                    chosen.get(i, 0) / max(offered[i], 1) for i in ids])

                # --- displayed-ID space (ID-permutation control only) ---
                if model == "idperm_mini":
                    perm = run_permutation(ids, seed)
                    off_disp = {perm[i]: offered[i] for i in ids}
                    ch_disp = {}
                    for r in log.itertuples():
                        lab = perm[str(r.target)]
                        ch_disp[lab] = ch_disp.get(lab, 0) + 1
                    rates_disp[sd] = np.array([
                        ch_disp.get(lab, 0) / max(off_disp[lab], 1)
                        for lab in sorted(ids)])

                # --- position bias: P(chosen | presented position) ---
                if pools is not None:
                    chosen_by_dec = log.groupby(["t", "source"])["target"] \
                                       .apply(lambda s: set(s.astype(str)))
                    for (t, src), targets in chosen_by_dec.items():
                        pool = pools[(int(t), str(src))]
                        pos_offered += 1
                        for k, cid in enumerate(pool):
                            if cid in targets:
                                pos_chosen[k] += 1

            if len(rates) < 2:
                continue
            m, s, npair = mean_pairwise_spearman(rates)
            row = {"model": model, "class": c, "n_seeds": len(rates),
                   "n_pairs": npair, "mean_spearman": m, "sd_spearman": s}
            if rates_disp:
                md, sdd, _ = mean_pairwise_spearman(rates_disp)
                row["mean_spearman_displayed"] = md
                row["sd_spearman_displayed"] = sdd
                print(f"{model:16s} {c}: real-student = {m:+.3f}  "
                      f"displayed-label = {md:+.3f}")
            else:
                print(f"{model:16s} {c}: mean cross-seed Spearman = "
                      f"{m:+.3f} (sd {s:.3f})")
            rows.append(row)

            if pos_offered > 0:
                for k in range(POOL):
                    pos_rows.append({"model": model, "class": c, "position": k + 1,
                                     "p_chosen": pos_chosen[k] / pos_offered})

    out = pd.DataFrame(rows)
    outdir = os.path.join(ROOT, "results/paper/conditional")
    os.makedirs(outdir, exist_ok=True)
    out.to_csv(os.path.join(outdir, "id_preference_consistency.csv"), index=False)
    pd.DataFrame(pos_rows).to_csv(
        os.path.join(outdir, "id_position_bias.csv"), index=False)

    print("\npooled by model (real-student space):")
    print(out.groupby("model")["mean_spearman"].mean().round(3).to_string())
    if "mean_spearman_displayed" in out.columns:
        disp = out.dropna(subset=["mean_spearman_displayed"])
        print("\nidperm displayed-label space:",
              round(disp["mean_spearman_displayed"].mean(), 3))
    pos = pd.DataFrame(pos_rows)
    pos_summary = pos.groupby(["model", "position"])["p_chosen"].mean().unstack()
    print("\nposition bias (P(chosen|position), first 5 vs last 5 positions):")
    print((pos_summary.iloc[:, :5].mean(axis=1) /
           pos_summary.iloc[:, -5:].mean(axis=1)).round(2).to_string())


if __name__ == "__main__":
    main()

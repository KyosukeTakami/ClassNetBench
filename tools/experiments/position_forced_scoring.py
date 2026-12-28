# tools/experiments/position_forced_scoring.py
"""
Positional bias under FORCED FULL SCORING (control condition for the
surface-form probe).

In the main probe the model returns scores for up to top_k = 4 of L
candidates, so positional bias is measured on which candidates it chooses to
score (B_top10: share of selections presented in positions 1-10 of 30). A
natural objection is that this conflates position with truncation: a model
that reads the whole list but stops writing after four entries would look
position-biased. The --score_all probe condition removes truncation: the
prompt requires exactly one score per candidate (top_k = L = 30). This script
asks whether the scores themselves still depend on presentation position.

Per model (classroom_id, L = 30, N = 320):
  n_returned_full   share of decisions returning all 30 scores
  rho_pos_score     Spearman between presented position and the score, pooled
                    over decisions (negative = earlier positions score higher)
  monotone_share    share of decisions whose scores are non-increasing in
                    presentation order (the model 'scored the list top-down')
  top1_pos1         share of decisions whose highest score sits at position 1
  b_top10_top4      share of the four highest-scored candidates (ties broken
                    by the model's own output order) presented in positions
                    1-10 (expectation 0.333; comparable to B_top10 of the
                    truncated protocol, reported alongside)
  mean_score_by_pos mean score at each presented position (CSV)

Outputs: experiments/surface_form/position_forced_scoring.csv,
         experiments/surface_form/position_forced_scoring_by_pos.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNS = os.path.join(ROOT, "results", "experiments", "surface_form")
OUT = os.path.join(ROOT, "experiments", "surface_form")
MODELS = ["gpt4omini", "gpt54nano", "claude_haiku45", "claude_sonnet5", "gemini36flash"]
L = 30


def main():
    rows, bypos = [], []
    summ = pd.read_csv(os.path.join(OUT, "summary.csv"))
    for m in MODELS:
        f = os.path.join(RUNS, f"decisions_{m}_classroom_id_L{L}_all.csv")
        if not os.path.isfile(f):
            print("missing", f); continue
        d = pd.read_csv(f)
        d = d[d.failed == 0]
        pos_all, sc_all, mono, top1, b10 = [], [], [], [], []
        pos_scores = {p: [] for p in range(1, L + 1)}
        for r in d.itertuples():
            pool = r.pool_ordered.split("|")
            ids = r.chosen_ranked.split("|") if isinstance(r.chosen_ranked, str) else []
            sc = [float(x) for x in str(r.scores).split("|")] if isinstance(r.scores, str) else []
            score_of = dict(zip(ids, sc))
            pos_of = {cid: i + 1 for i, cid in enumerate(pool)}
            seq = [score_of.get(cid, np.nan) for cid in pool]  # score in presentation order
            for p, v in enumerate(seq, 1):
                if not np.isnan(v):
                    pos_all.append(p); sc_all.append(v); pos_scores[p].append(v)
            valid = [v for v in seq if not np.isnan(v)]
            if len(valid) >= 2:
                mono.append(all(a >= b for a, b in zip(valid, valid[1:])))
            if ids:
                top1.append(pos_of.get(ids[0], 0) == 1)
                top4 = ids[:4]
                b10.append(np.mean([pos_of.get(c, L) <= 10 for c in top4]))
        rho, p = spearmanr(pos_all, sc_all)
        trunc = summ[(summ.model == m) & (summ["format"] == "classroom_id") & (summ.L == L) & (~summ.persona)]
        bcol = [c for c in summ.columns if c.startswith("b_top")]
        rows.append({"model": m, "n_decisions": len(d), "n_failed": int((pd.read_csv(f).failed == 1).sum()),
                     "n_returned_full": float((d.n_returned == L).mean()) if "n_returned" in d else np.nan,
                     "mean_n_returned": float(d.n_returned.mean()) if "n_returned" in d else np.nan,
                     "rho_pos_score": float(rho), "p_rho": float(p),
                     "monotone_share": float(np.mean(mono)) if mono else np.nan,
                     "top1_pos1": float(np.mean(top1)) if top1 else np.nan,
                     "b_top10_top4_forced": float(np.mean(b10)) if b10 else np.nan,
                     "b_top10_truncated": float(trunc[bcol[0]].iloc[0]) if len(trunc) and bcol else np.nan,
                     "mean_score_pos1": float(np.mean(pos_scores[1])), "mean_score_pos30": float(np.mean(pos_scores[L]))})
        for pp in range(1, L + 1):
            bypos.append({"model": m, "position": pp, "mean_score": float(np.mean(pos_scores[pp])) if pos_scores[pp] else np.nan,
                          "n": len(pos_scores[pp])})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "position_forced_scoring.csv"), index=False)
    pd.DataFrame(bypos).to_csv(os.path.join(OUT, "position_forced_scoring_by_pos.csv"), index=False)
    pd.set_option("display.width", 220)
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

# tools/replay_recalibrate.py
"""
Replay-based per-model recalibration of edge-update parameters.

Key observation: the LLM payload contains only the agent's traits and the
candidate list -- never the graph state or the edge-update parameters
(llm_include_params=False). Hence the logged (t, source, target, rank, score)
choice sequence of any completed run is INVARIANT to the post-decision
edge-update parameters {alpha, weight_rule, rank_weights, p_new,
add_if_absent}, and those parameters can be re-searched by replaying the log
-- no new API calls.

IMPORTANT: top_k is NOT searchable by replay. The prompt embeds top_k, so the
LLM's returned scores are conditioned on it: LLM(prompt, k=2) is not the
truncation of LLM(prompt, k=4). top_k is therefore held fixed at the logged
per-class value (read from the interaction log).

This fixes a design mismatch: all LLM runs so far reused edge parameters
calibrated with the Dummy scorer (v2). Here every model gets its own
edge-parameter calibration:
  - calibration: logs of seeds 0,1 (mean SFI over both)
  - evaluation : logs of seeds 2,3,4 (replayed under the best config and
                 written out as sim_{label}_recal_{c}/seed{s}/)

Requires PYTHONHASHSEED=0 (the per-agent rng_seed uses hash()).

Usage:
  PYTHONHASHSEED=0 python tools/replay_recalibrate.py [--models a,b,...]
"""
import argparse
import json
import os
import random
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from metrics import compute_basic_metrics, sfi_distance  # noqa: E402

assert os.environ.get("PYTHONHASHSEED") == "0", "run with PYTHONHASHSEED=0"

CLASSES = ["A", "B", "C", "D"]
CALIB_SEEDS = [0, 1]
EVAL_SEEDS = [2, 3, 4]
N_CONFIGS = 300

MODELS = {
    "gpt4omini":      "sim_llm_{c}",
    "gpt54nano":      "sim_gpt54nano_{c}",
    "gpt54mini":      "sim_gpt54mini_{c}",
    "gpt54":          "sim_gpt54_{c}",
    "claude_haiku45": "sim_claude_haiku45_{c}",
    "claude_sonnet5": "sim_claude_sonnet5_{c}",
    "gemini36flash":  "sim_gemini36flash_{c}",
    "traitaware_mini": "sim_traitaware_mini_{c}",
    "rule":           "sim_rule_{c}",
}

RANK_WEIGHT_CHOICES = [
    [1.0, 0.7, 0.5, 0.3, 0.2],
    [1.0, 0.5, 0.25, 0.2, 0.1],
    [1.0, 0.8, 0.6, 0.4, 0.2],
    None,  # 1/(i+1)
]


def sample_configs(n, seed=0):
    rng = np.random.default_rng(seed)
    cfgs = []
    for _ in range(n):
        cfgs.append({
            # top_k is intentionally absent: it is fixed at the logged value
            # per class (the prompt embeds top_k, so replay cannot vary it).
            "alpha": float(np.round(rng.uniform(0.2, 3.0), 3)),
            "weight_rule": ["rank", "score", "rank_score"][int(rng.integers(0, 3))],
            "rank_weights": int(rng.integers(0, len(RANK_WEIGHT_CHOICES))),
            "p_new": float(np.round(rng.uniform(0.05, 1.0), 3)),
            "add_if_absent": int(rng.integers(0, 2)),
        })
    return cfgs


def rw_list(idx, top_k):
    ws = RANK_WEIGHT_CHOICES[idx]
    if ws is None:
        return [1.0 / (i + 1) for i in range(top_k)]
    ws = list(ws)
    if len(ws) < top_k:
        ws += [ws[-1]] * (top_k - len(ws))
    return ws[:top_k]


def load_log(path, seed):
    df = pd.read_csv(path)
    # replay needs original row order; keep chosen columns as plain lists
    return {
        "t": df["t"].astype(int).to_numpy(),
        "src": df["source"].astype(str).to_numpy(),
        "dst": df["target"].astype(str).to_numpy(),
        "rank": df["rank"].astype(int).to_numpy(),
        "score": df["score"].astype(float).to_numpy(),
        "top_k": int(df["top_k"].iloc[0]),  # prompt-embedded; fixed in replay
        "seed": seed,
    }


def replay(log, cfg, node_ids):
    """Replay a logged run under new edge-update params.
    Returns (edges dict {(a,b): w}, directed action set for reciprocity).
    top_k comes from the log (prompt-embedded), never from the search config."""
    top_k = log["top_k"]
    alpha = cfg["alpha"]
    rule = cfg["weight_rule"]
    rws = rw_list(cfg["rank_weights"], top_k)
    p_new = cfg["p_new"]
    add_if_absent = bool(cfg["add_if_absent"])
    seed = log["seed"]

    W = {}
    acted = set()
    t_arr, s_arr, d_arr, r_arr, sc_arr = (log["t"], log["src"], log["dst"],
                                          log["rank"], log["score"])
    for i in range(len(t_arr)):
        rank = r_arr[i]
        if rank > top_k:
            continue
        t = t_arr[i]; src = s_arr[i]; dst = d_arr[i]; s = sc_arr[i]
        a_r = rws[rank - 1]
        if rule == "rank":
            delta = alpha * a_r
        elif rule == "score":
            delta = alpha * s
        else:
            delta = alpha * a_r * s
        key = (src, dst) if src < dst else (dst, src)
        is_new = key not in W
        if is_new and add_if_absent:
            rng_seed = int(seed + 100000 * t + hash(str(src)) % 10000)
            rnd = random.Random(rng_seed + 17 * rank)
            if rnd.random() > p_new:
                continue  # skipped new edge, delta_w = 0
        # matches simulate.py: delta_w logged >0 even when add_if_absent=0
        # silently drops the update for absent edges
        acted.add((src, dst))
        if is_new:
            if add_if_absent:
                W[key] = delta
        else:
            W[key] += delta
    return W, acted


def score_replay(W, acted, nodes, targets, weights):
    edges = pd.DataFrame(
        [{"source": a, "target": b, "weight": w} for (a, b), w in W.items()],
        columns=["source", "target", "weight"])
    if edges.empty:
        return float("inf"), None
    sim_m = compute_basic_metrics(nodes, edges)
    # Option-B reciprocity from replayed directed actions
    mutual = sum(1 for (i, j) in acted if (j, i) in acted)
    sim_m["reciprocity_rate"] = mutual / len(acted) if acted else 0.0
    return sfi_distance(sim_m, targets, weights), (sim_m, edges)


def process_model_class(task):
    model, c, cfgs, weights = task
    pat = MODELS[model]
    d = os.path.join(ROOT, "results/paper", pat.format(c=c))
    with open(os.path.join(ROOT, f"targets_{c}.json")) as f:
        targets = json.load(f)
    nodes = pd.read_csv(os.path.join(ROOT, f"data_sna/{c}_traits.csv"))

    logs_cal = []
    for s in CALIB_SEEDS:
        p = os.path.join(d, f"seed{s}", "interaction_log.csv")
        if not os.path.isfile(p):
            return None
        logs_cal.append(load_log(p, s))

    best_cfg, best_loss = None, float("inf")
    for cfg in cfgs:
        losses = []
        for log in logs_cal:
            W, acted = replay(log, cfg, None)
            loss, _ = score_replay(W, acted, nodes, targets, weights)
            losses.append(loss)
        m = float(np.mean(losses))
        if m < best_loss:
            best_loss, best_cfg = m, cfg

    # evaluate on held-out seeds and write out runs
    rows = []
    for s in EVAL_SEEDS:
        p = os.path.join(d, f"seed{s}", "interaction_log.csv")
        if not os.path.isfile(p):
            continue
        log = load_log(p, s)
        W, acted = replay(log, best_cfg, None)
        loss, payload = score_replay(W, acted, nodes, targets, weights)
        if payload is None:
            continue
        sim_m, edges = payload
        outdir = os.path.join(ROOT, "results/paper",
                              f"sim_{model}_recal_{c}", f"seed{s}")
        os.makedirs(outdir, exist_ok=True)
        edges.to_csv(os.path.join(outdir, "edges_sim.csv"), index=False)
        pd.DataFrame([{"source": i, "target": j, "delta_w": 1.0}
                      for (i, j) in sorted(acted)]).to_csv(
            os.path.join(outdir, "interaction_log.csv"), index=False)
        with open(os.path.join(outdir, "metrics.json"), "w") as f:
            json.dump(sim_m, f, indent=2)
        rows.append({"model": model, "class": c, "seed": s, "sfi6": loss})

    return {"model": model, "class": c,
            "best_cfg": {**best_cfg, "top_k_fixed": logs_cal[0]["top_k"]},
            "calib_loss": best_loss, "eval": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--nproc", type=int, default=8)
    args = ap.parse_args()

    with open(os.path.join(ROOT, "config/sfi_weights.json")) as f:
        weights = json.load(f)
    cfgs = sample_configs(N_CONFIGS, seed=0)

    models = [m for m in args.models.split(",") if m in MODELS]
    tasks = [(m, c, cfgs, weights) for m in models for c in CLASSES]
    with Pool(args.nproc) as pool:
        results = pool.map(process_model_class, tasks)

    results = [r for r in results if r]
    best_rows, eval_rows = [], []
    for r in results:
        best_rows.append({"model": r["model"], "class": r["class"],
                          "calib_loss": r["calib_loss"], **r["best_cfg"]})
        eval_rows += r["eval"]

    outdir = os.path.join(ROOT, "results/paper/recalibration")
    os.makedirs(outdir, exist_ok=True)

    def merge_write(df_new, path):
        """Merge new rows into an existing CSV, replacing rows for re-run models."""
        if os.path.exists(path) and not df_new.empty:
            old = pd.read_csv(path)
            old = old[~old["model"].isin(df_new["model"].unique())]
            df_new = pd.concat([old, df_new], ignore_index=True)
        df_new = df_new.sort_values(["model", "class"] +
                                    (["seed"] if "seed" in df_new.columns else []))
        df_new.to_csv(path, index=False)
        return df_new

    merge_write(pd.DataFrame(best_rows), os.path.join(outdir, "recal_best_params.csv"))
    ev = merge_write(pd.DataFrame(eval_rows), os.path.join(outdir, "recal_eval.csv"))
    if not ev.empty:
        summary = (ev.groupby(["model", "class"])["sfi6"]
                   .agg(["count", "mean", "std"]).reset_index())
        pooled = summary.groupby("model")["mean"].mean().sort_values()
        summary.to_csv(os.path.join(outdir, "recal_summary.csv"), index=False)
        print(summary.to_string(index=False))
        print("\npooled SFI-6 (recalibrated, eval seeds 2-4):")
        print(pooled.to_string())


if __name__ == "__main__":
    main()

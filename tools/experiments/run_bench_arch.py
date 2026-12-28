# tools/experiments/run_bench_arch.py
"""
Replication runs: critical architecture cells on public datasets.

Usage:
  PYTHONHASHSEED=0 python tools/experiments/run_bench_arch.py \
      --arch T3 --dataset glasgow_s50 --scorer gpt4omini --seeds 0,1,2,3,4
  ... --scorer twin:gpt4omini     (volume-matched random twin for that model)
  ... --scorer twinemp:gpt4omini  (scale-matched twin: empirical scores for every arch)

Outputs: results/experiments/bench_runs/{arch}_{model}_{llm|twin}_{dataset}/seed{s}/
Fallback rates logged per run; uses bench_calib best params + dataset
trait_keys; twin volume matching (variable archs) pools the LLM runs'
decision counts; twin scores drawn from the model's empirical distribution.
"""
import argparse
import glob
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in ["src", "classnetbench", os.path.join("tools", "experiments")]:
    sys.path.insert(0, os.path.join(ROOT, p))
assert os.environ.get("PYTHONHASHSEED") == "0"

from simulate import run_simulate  # noqa: E402
from llm_agent import LLMConfig  # noqa: E402
from datasets import load  # noqa: E402

MODELS = {
    "gpt4omini":      ("openai", "gpt-4o-mini"),
    "claude_haiku45": ("anthropic", "claude-haiku-4-5-20251001"),
    "gemini36flash":  ("gemini", "gemini-3.6-flash"),
    # open-weight, DGX Spark LAN (vLLM/ollama; OpenAI-compatible)
    "qwen3_32b":      ("local", "Qwen/Qwen3-VL-32B-Instruct"),  # node2 vLLM :8010
    "gptoss_20b":     ("local", "gpt-oss:20b"),                 # node1 ollama :11434
}
LOCAL_BASE = {"qwen3_32b": "http://127.0.0.1:8010/v1",
              "gptoss_20b": "http://127.0.0.1:11434/v1"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--scorer", required=True)  # model_key | twin:model_key
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--max_tokens", type=int, default=512)
    args = ap.parse_args()

    ds = load(args.dataset)
    best_f = os.path.join(ROOT, "results/experiments/bench_calib",
                          f"{args.arch}_{args.dataset}", "best_params.json")
    with open(best_f) as f:
        params = json.load(f)
    params["trait_keys"] = ds["traits"]

    # scorer: model_key | twin:model_key | twinemp:model_key
    #   twin    = volume-matched random twin as reported in the paper (Uniform(0,1)
    #             scores for fixed-volume archs; empirical scores + logged counts
    #             where a score threshold binds)
    #   twinemp = scale-matched twin: empirical scores for every architecture
    #             (recommended when the calibrated weight rule is score-based;
    #             tools/experiments/scale_matched_twin.py reports the check)
    is_twin = args.scorer.startswith(("twin:", "twinemp:"))
    scale_matched = args.scorer.startswith("twinemp:")
    mkey = args.scorer.split(":", 1)[1] if is_twin else args.scorer
    if mkey not in MODELS:
        raise SystemExit(f"unknown model {mkey}")

    kind = "llm" if not is_twin else ("twinemp" if scale_matched else "twin")
    tag = f"{args.arch}_{mkey}_{kind}_{args.dataset}"
    if is_twin:
        provider, model = "random", "none"
        if scale_matched:
            params["twin_score_dist_file"] = os.path.join(
                ROOT, f"experiments/twin_score_dist_{mkey}.json")
        if params.get("choice_mode") == "variable":
            # volume matching from this cell's LLM runs
            cf = os.path.join(ROOT, "results/experiments/bench_runs",
                              f"counts_{args.arch}_{mkey}_{args.dataset}.json")
            if not os.path.isfile(cf):
                counts = []
                for p in glob.glob(os.path.join(
                        ROOT, "results/experiments/bench_runs",
                        f"{args.arch}_{mkey}_llm_{args.dataset}",
                        "seed*/decision_counts.csv")):
                    counts += pd.read_csv(p)["n_chosen"].astype(int).tolist()
                assert counts, f"no LLM counts for {tag} — run llm first"
                json.dump(counts, open(cf, "w"))
            params["twin_counts_file"] = cf
            params["twin_score_dist_file"] = os.path.join(
                ROOT, f"experiments/twin_score_dist_{mkey}.json")
    else:
        provider, model = MODELS[mkey]

    for seed in [int(s) for s in args.seeds.split(",")]:
        outdir = os.path.join(ROOT, "results/experiments/bench_runs", tag,
                              f"seed{seed}")
        if os.path.isfile(os.path.join(outdir, "edges_sim.csv")):
            print(f"[skip] {tag} seed{seed}")
            continue
        os.makedirs(outdir, exist_ok=True)
        cfg = LLMConfig(provider=provider, model=model, temperature=0.0,
                        max_tokens=args.max_tokens, seed=seed,
                        base_url=LOCAL_BASE.get(mkey))
        run_simulate(nodes=ds["nodes"], observed_edges=ds["edges"],
                     outdir=outdir, T=20, params=dict(params), seed=seed,
                     llm_cfg=cfg, init_graph="empty")
        log = pd.read_csv(os.path.join(outdir, "interaction_log.csv"))
        fb = float(log["llm_fallback"].mean()) if len(log) else 0.0
        with open(os.path.join(outdir, "fallback_rate.txt"), "w") as f:
            f.write(f"{fb:.4f}")
        print(f"[done] {tag} seed{seed} fallback={fb:.4f}", flush=True)


if __name__ == "__main__":
    main()

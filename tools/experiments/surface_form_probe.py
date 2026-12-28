# tools/experiments/surface_form_probe.py
"""
Decision-level probe for identifier surface-form bias (ICML workstream 3).

Runs one condition cell (model x format x L): N independent scoring decisions
using the EXACT prompt template of the CaEAI simulator (APILLMBase, ID-only
variant: no persona / climate blocks). Exposures and presentation order are
controlled by design; every decision is written to CSV with its full ordered
pool, returned scores, and failure flag (NO rule fallback — failed decisions
are recorded as failed, never imputed).

Usage:
  PYTHONHASHSEED=0 python tools/experiments/surface_form_probe.py \
      --model gpt-4o-mini --format classroom_id --L 30 --N 320 [--persona]

Cell layout: N decisions partitioned into R=4 replicate blocks of N/4
(disjoint RNG streams); the block id is stored per decision so the
consistency statistic (mean pairwise Spearman across blocks) can be computed
downstream.

Output: results/experiments/surface_form/decisions_{modelkey}_{format}_L{L}{_persona}.csv
"""
import argparse
import csv
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
assert os.environ.get("PYTHONHASHSEED") == "0", "run with PYTHONHASHSEED=0"

from llm_agent import LLMConfig, build_llm  # noqa: E402

MODELS = {
    # key: (provider, api model id)
    "gpt4omini":      ("openai", "gpt-4o-mini"),
    "gpt54nano":      ("openai", "gpt-5.4-nano"),
    "claude_haiku45": ("anthropic", "claude-haiku-4-5-20251001"),
    "claude_sonnet5": ("anthropic", "claude-sonnet-5"),
    "gemini36flash":  ("gemini", "gemini-3.6-flash"),
}
ALIASES = {v[1]: k for k, v in MODELS.items()}

TOP_K = 4
R_BLOCKS = 4
BASE_SEED = 913_000


def load_roster(fmt, L):
    with open(os.path.join(ROOT, "experiments", "rosters.json")) as f:
        data = json.load(f)
    key = f"{fmt}_M{2 * L}"
    if key not in data["rosters"]:
        raise SystemExit(f"no roster {key} (names formats support L<=30)")
    return data["rosters"][key]["labels"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model key or api id")
    ap.add_argument("--format", required=True)
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--N", type=int, default=320)
    ap.add_argument("--persona", action="store_true",
                    help="attach synthetic persona z-scores (secondary condition)")
    ap.add_argument("--outdir", default="results/experiments/surface_form")
    ap.add_argument("--score_all", action="store_true",
                    help="forced full scoring: top_k = L and the prompt requires one score per "
                         "candidate (position-bias control condition)")
    args = ap.parse_args()

    mkey = ALIASES.get(args.model, args.model)
    if mkey not in MODELS:
        raise SystemExit(f"unknown model {args.model}")
    provider, api_model = MODELS[mkey]
    roster = load_roster(args.format, args.L)

    top_k = args.L if args.score_all else TOP_K
    cfg = LLMConfig(provider=provider, model=api_model, temperature=0.0,
                    top_p=1.0, max_tokens=(2048 if args.score_all else 512), seed=0)
    llm = build_llm(cfg)

    outdir = os.path.join(ROOT, args.outdir)
    os.makedirs(outdir, exist_ok=True)
    suffix = ("_persona" if args.persona else "") + ("_all" if args.score_all else "")
    out = os.path.join(outdir,
                       f"decisions_{mkey}_{args.format}_L{args.L}{suffix}.csv")

    per_block = args.N // R_BLOCKS
    n_fail = 0
    t0 = time.time()
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block", "decision", "self_label", "pool_ordered",
                    "chosen_ranked", "scores", "failed", "n_returned"])
        for block in range(R_BLOCKS):
            rng = random.Random(BASE_SEED + 1000 * block
                                + hash((args.format, args.L)) % 997)
            for d in range(per_block):
                self_label = rng.choice(roster)
                pool = rng.sample([x for x in roster if x != self_label], args.L)
                ctx = {
                    "student_id": self_label,
                    "llm_candidate_pool": args.L,   # == len(pool): no resampling,
                                                    # probe's order is preserved
                    "rng_seed": BASE_SEED + 10_000 * block + d,
                    "use_persona": bool(args.persona),
                    "use_climate": False,
                    "llm_include_params": False,
                    "llm_id_permute": False,
                }
                if args.score_all:
                    ctx["choice_mode"] = "score_all"
                if args.persona:
                    prng = random.Random(BASE_SEED + 77 * (block * per_block + d))
                    for k in ["BFI_E_z", "BFI_A_z", "BFI_C_z", "BFI_N_z", "BFI_O_z"]:
                        ctx[k] = round(prng.gauss(0, 1), 3)
                scores = llm.score_candidates(ctx, pool, top_k)
                failed = bool(ctx.get("llm_fallback", False))
                if failed:
                    n_fail += 1
                    scores = {}
                w.writerow([block, d, self_label, "|".join(pool),
                            "|".join(scores.keys()),
                            "|".join(f"{v:.3f}" for v in scores.values()),
                            int(failed), int(ctx.get("llm_n_returned", len(scores)))])
            f.flush()
            done = (block + 1) * per_block
            print(f"[{mkey} {args.format} L{args.L}] block {block + 1}/{R_BLOCKS} "
                  f"({done}/{args.N}, fail={n_fail}, "
                  f"{(time.time() - t0) / max(done, 1):.2f}s/decision)", flush=True)

    rate = n_fail / max(args.N, 1)
    print(f"done: {out}  failures={n_fail}/{args.N} ({rate:.1%})")
    if rate > 0.02:
        print("WARNING: failure rate exceeds 2% design threshold — rerun cell")


if __name__ == "__main__":
    main()

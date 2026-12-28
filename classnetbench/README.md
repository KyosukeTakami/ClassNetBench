# ClassNetBench

A benchmark for auditing generative social simulators (LLM-agent or
otherwise) on classroom-scale social networks — the operational companion to
the **Simulator Identifiability Audit**.

The audit's question is not *"does the simulation look realistic?"* but:

> Under this simulator, could any structure be identifiable — and is what we
> see attributable to the agents at all?

## What it provides

| module | what |
|---|---|
| `datasets.py` | standardized loaders: Knecht klas12b, Glasgow s50 (public SIENA data, fetched from original hosts), + `synthetic_*` presets |
| `synthetic.py` | planted-mechanism generator (homophily / popularity / blocks / reciprocity knobs) for mechanism-recovery tests |
| `run_bench.py` | one command: observed targets + conditional references (ER / degree-preserving / trait-logit) + component-wise evaluation of provided runs |
| `bench_sim.py` | run the architecture suite (T0–T5; `tools/experiments/arch_defs.py`) on any dataset |
| `fetch.sh` | fetch public raw data (never redistributed; research-use terms of the SIENA archive apply) |
| `../tools/experiments/` | audit machinery: twin calibration, surface-form probe, mechanism recovery, replication evaluation |

Standardized dataset interface: `load(name) -> {nodes (z-scored traits),
edges (directed nominations), focal_trait, traits, meta}`.

## Quick start (one-command reproduction)

```bash
./classnetbench/reproduce.sh          # fetch data + targets/references +
                                      # twin-architecture smoke + mechanism
                                      # recovery (CPU only, no API keys)
```

With API keys in `.env` (OPENAI_API_KEY etc.), LLM cells run via:

```bash
PYTHONHASHSEED=0 python tools/experiments/run_bench_arch.py \
    --arch T3 --dataset glasgow_s50 --scorer gpt4omini
PYTHONHASHSEED=0 python tools/experiments/run_bench_arch.py \
    --arch T3 --dataset glasgow_s50 --scorer twin:gpt4omini
PYTHONHASHSEED=0 python tools/experiments/bench_arch_eval.py
```

## Audit rules (summary)

1. Condition every generated graph on the observed edge count; evaluate
   components separately (degree KS, modularity, r(focal, degree),
   clustering, assortativity, isolation) — no composite index.
2. A component is **policy-identifiable** only if the policy beats BOTH
   conditional ER and its **volume-matched random twin** (same architecture,
   empirical score scale, matched selection volumes).
3. A gain is **socially attributable** only if it survives per-run label
   permutation (compute preference consistency in real-entity vs
   displayed-label spaces) — models prefer labels, not students, unless
   proven otherwise.
4. Validate the pipeline itself on planted mechanisms
   (`tools/experiments/mechanism_recovery.py`): specificity (random certifies
   nothing) and signature recovery.

## Data ethics

No participant-level data ships with this repository. Public datasets are
downloaded from their original archives; name rosters for the surface-form
probe are synthetic (public name-frequency lists). The in-vivo four-classroom
study data are not distributable.

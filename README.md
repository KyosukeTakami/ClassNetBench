# ClassNetBench & the Simulator Identifiability Audit

Code, frozen calibrations, and aggregated results for the paper

> **When Do LLM Agents Reproduce Human Social Structure? An Identifiability
> Audit of Generative Social Simulators** (under review).

The audit asks not *"does the simulated network look realistic?"* but *"is the
structure attributable to the agent policy at all, or to the simulator
architecture and its presentation surface?"* It answers with two controls —
an **architecture-matched, volume-matched random twin** and a **label
permutation test** — applied component-wise under density conditioning.

This repository contains **no person-level data**. The in-vivo classroom data
used in the paper are not distributable; every result here is reproducible on
the two public networks (fetched from their original hosts) and on synthetic
ground truth.

## Quick start (CPU only, no API keys)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
export PYTHONHASHSEED=0          # required: candidate sampling is hash-seeded
PY=python ./classnetbench/reproduce.sh
```

`reproduce.sh` fetches the public data, computes observed targets and the
conditional references (ER / degree-preserving / trait-logit), runs a random
twin on the T0 architecture, and runs the mechanism-recovery self-audit.

## Layout

| path | contents |
|---|---|
| `src/` | simulator (`simulate.py`: architecture A = information · choice protocol · edge dynamics), policies (`llm_agent.py`: OpenAI / Anthropic / Google / local OpenAI-compatible / random twin / synthetic oracle) |
| `classnetbench/` | dataset loaders (Knecht klas12b, Glasgow s50, synthetic presets), planted-mechanism generator, one-command runner |
| `tools/` | density-conditioned component evaluation, null references, stratified permutation tests |
| `tools/icml/` | architecture suite T0–T5 (`arch_defs.py`), twin calibration, identifiability matrix, mechanism recovery / confusion / scaling, surface-form probe, cross-provider and open-weight replication |
| `icml/` | frozen inputs (rosters, per-model empirical score distributions, calibrated parameters per architecture × dataset, verbatim prompt instances) and the aggregated CSV/figures behind the paper's tables. The directory name is historical (internal workstream name); raw runs are not included |
| `docs/` | framework definitions (operational policy-identifiability, social attribution, principles P1–P5) and experiment design notes with results logs |

## Reproducing the paper's LLM cells

LLM runs need provider keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
`GEMINI_API_KEY`) or a local OpenAI-compatible endpoint (`LOCAL_BASE_URL`, used
for the open-weight replication). Example — one critical cell on public data:

```bash
export PYTHONHASHSEED=0
python tools/icml/run_bench_arch.py --arch T3 --dataset glasgow_s50 --scorer gpt4omini --seeds 0,1,2,3,4
python tools/icml/run_bench_arch.py --arch T3 --dataset glasgow_s50 --scorer twin:gpt4omini --seeds 0,1,2,3,4
python tools/icml/bench_arch_eval.py
```

Provider SDKs are pinned in `requirements.txt`; model names are in
`tools/icml/run_bench_arch.py`. Scripts expect to be run from the repository
root (all paths are repo-relative).

## Data terms

Public networks are downloaded by `classnetbench/fetch.sh` from the SIENA
archive and are **not redistributed** here. The archive provides them for
research/teaching without a formal license; using them requires citing the
data originators (Knecht 2008; Snijders et al. 2010 — West & Sweeting 1995;
Michell & Amos 1997; Pearson & Michell 2000). See `DATA_TERMS.md` for the
full provenance, what is and is not tracked here, and the citations. Name
rosters used by the surface-form probe are synthetic, not student names.

## License

Code: MIT (see `LICENSE`). Frozen calibrations and aggregated results (`icml/`): CC BY 4.0.

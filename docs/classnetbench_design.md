# ClassNetBench — Design (ICML workstream ①)

Status: DESIGN v1 (2026-08-26, icml-exploration branch)
Goal: a reproducible benchmark for auditing generative social simulators
(LLM-agent or otherwise) on classroom-scale social networks, with ZERO
dependence on the private 4-classroom study data. Bundles: public datasets +
synthetic generator + generalized targets/nulls/controls + the architecture
suite (ws②) + the surface-form probe (ws③) behind one interface.

## 1. Principles

1. **No data redistribution.** Public datasets are fetched from their
   original hosts by `classnetbench/fetch.sh`; the repo ships loaders and
   checksums only (`data_public/raw/` is gitignored). Usage follows the
   SIENA datasets' research-use terms.
2. **Standardized dataset interface.** Every dataset loads to
   `{nodes, edges, focal_trait, name, meta}`:
   - `nodes`: DataFrame `student_id` + z-scored trait columns
   - `edges`: directed nomination list (source, target)
   - `focal_trait`: the trait used for the coupling component
     r(focal, degree) — the dataset-appropriate analogue of the
     extraversion–degree regularity.
3. **Same audit machinery as the in-vivo study.** Density-conditioned
   component evaluation, conditional ER / degree-preserving / trait-logit
   references, random-score twins, identifiability matrix — all generalized
   from hardcoded BFI/CCI to arbitrary trait columns.
4. **Synthetic = mechanism recovery, not realism.** The generator plants
   known mechanisms with strength knobs; it is a controlled stress test
   (can a simulator recover a KNOWN mechanism?), never a stand-in for real
   classrooms (circularity documented).

## 2. Datasets v1

| key | source | n | network | traits (z-scored) | focal |
|---|---|---|---|---|---|
| `knecht_klas12b` | SIENA public (Knecht 2008, Dutch class) | 26 | friendship wave C (directed) | sex, age, ethnicity, religion, delinquency, alcohol | delinquency |
| `glasgow_s50` | SIENA public (Teenage Friends & Lifestyle) | 50 | friendship wave 1 (directed) | alcohol, drugs, smoke, sport, familyevent | sport |
| `synthetic_*` | generated | configurable | planted | k latent traits | trait_0 |
| (`study_ABCD`) | private (not distributed) | 4×40 | nomination | Big Five + CCI | extraversion |

Wave choice: single cross-sectional wave per dataset (consistent with the
in-vivo study design); later waves reserved for a future dynamics module.
Missing data (0 codes): actors with missing focal trait retained with
mean-imputation (z = 0) and flagged in meta.

## 3. Synthetic generator

`synthetic(n, k_traits, beta_homophily, beta_popularity, n_blocks,
block_inout, recip_boost, density, seed)`:
dyad log-odds = b0(density) + beta_h·(−|z_i − z_j|) + beta_p·(z_i + z_j on
trait_0) + block bonus + reciprocity boost on sampled reverse arcs; directed
arcs sampled to expected density. Ground truth stored in meta so recovery of
each mechanism is checkable component-wise (homophily → clustering/
assortativity; popularity → focal-degree coupling + degree spread; blocks →
modularity; recip_boost → reciprocity).

## 4. Pipeline generalization (implementation deltas)

- `graph_components(..., focal=...)` and `compute targets` parametrized by
  focal trait (was hardcoded BFI_E_z).
- `TraitLogit(nodes, edge_set, traits=[...])` parametrized by trait columns
  (was hardcoded 8 BFI/CCI).
- Twin/architecture runs (ws②) work unchanged (random scorer ignores
  payload). LLM runs on public data additionally need `trait_keys`
  parametrization of the persona/candidate payload in `llm_agent.py` —
  deferred post-gate (documented; prompt-compatibility decision pending).
- Surface-form probe (ws③) is dataset-independent already (synthetic
  rosters); bundled as the benchmark's presentation-artifact module.

## 5. One-command runner

`python classnetbench/run_bench.py --dataset glasgow_s50 --nrep 100`
computes targets, generates conditional references (ER / degree-preserving /
trait-logit), evaluates any provided simulation run directories
(`--runs pattern`), and emits the component table + tests. Architecture runs
plug in via ws② scripts pointed at benchmark datasets.

## 6. Gate scope (10/15) vs post-gate

Gate (v1, this week): loaders (2 public + synthetic) + generalized targets/
nulls/conditional eval + end-to-end twin-architecture smoke on a public
dataset + this spec. Post-gate (paper): LLM architecture grid on public
datasets (needs trait_keys payload generalization), dynamics module,
packaging (pip), leaderboard format.

---

## 7. STATUS (2026-08-26): gate scope DELIVERED

- Loaders: knecht_klas12b (n=23 after structural-missing drop, wave C),
  glasgow_s50 (n=50, wave 1), synthetic presets (null/homophily/popularity/
  blocks/full) — all load to the standardized interface.
- Generalized machinery: graph_components(focal=...), TraitLogit(traits=...)
  — backward compatible with the in-vivo pipeline.
- run_bench.py end-to-end on all three dataset types; targets + conditional
  ER / degree-preserving / trait-logit references generated per dataset.
- **Generator validity check**: on synthetic_full the planted popularity
  mechanism is recovered by the trait-logit reference (r-coupling error
  0.077 vs ER 0.499) — mechanism-recovery works as designed.
- **Architecture suite runs on public data unchanged** (bench_sim.py):
  T0/T5 twins executed on glasgow_s50 and evaluated against the references
  (T0 twin KS 0.08-0.10 vs conditional ER 0.076 — sane).
- Dataset diversity note: s50 is a much more structured regime than the
  study classrooms (modularity 0.67, clustering 0.49, reciprocity 0.69) —
  a stronger test for generative simulators.
- Post-gate remaining: per-dataset twin calibration + LLM architecture grid
  on public data (needs trait_keys payload generalization in llm_agent),
  packaging, dynamics module.

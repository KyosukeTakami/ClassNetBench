# Surface-Form Bias Experiment — Design (ICML workstream ③)

Status: DESIGN v1 (2026-08-23, icml-exploration branch)
Goal: generalize the identifier-preference and positional-bias artifacts from the
CaEAI study (4 classrooms, one label format, one causal-permutation model) into a
systematic, reproducible characterization across **label formats × models × list
lengths**, with zero dependence on private student data.

## 1. Research questions and hypotheses

**RQ1 (label preference).** Do LLMs hold consistent, arbitrary preferences over
agent labels across surface forms (numeric, alphabetic, hex, semantic names), and
how does preference strength depend on the form?

**RQ2 (semantic attributes).** For human-name labels, is preference predicted by
name attributes (gender, corpus frequency, length) — i.e., does the artifact
become a *fairness* problem when simulations use realistic names (as e.g.
EduMirror does)?

**RQ3 (position).** How does positional bias scale with candidate-list length,
and does it interact with label format?

**RQ4 (cross-model structure).** Do different models prefer the *same* labels
(consistent with a shared token-frequency/tokenization origin) or
idiosyncratic ones?

Hypotheses (pre-registered here):
- H1: label-preference consistency ρ > 0 for all formats in high-bias models
  (GPT family, Gemini), ≈ 0 for Claude Haiku (per CaEAI finding), with semantic
  names ≥ structured IDs (names carry richer token priors).
- H2: for names, popularity correlates with corpus frequency; gender gap
  nonzero (direction unknown — exploratory, fairness-relevant either way).
- H3: B_top-third increases (or stays extreme) with list length; effective
  choice entropy grows sublinearly in L.
- H4: within-format, between-model label-popularity correlation > 0 for
  same-family models; cross-family correlation tests the tokenization
  hypothesis (shared BPE-ish priors → positive even cross-family).

## 2. Why a decision-level probe (not the classroom ABM)

The artifact is a property of a *single scoring decision* (self blurb +
candidate list → scores), not of network dynamics: in the CaEAI study it
survives removal of all student information and permutation of real
students. Probing at the decision level therefore:
- removes any dependence on the private classroom data (ICML criterion ①),
- gives exact experimental control of exposures (each label's offer count is
  set by design, not replayed),
- cuts cost ~an order of magnitude per condition cell,
- and keeps continuity: the prompt template is IDENTICAL to the CaEAI
  simulator's (APILLMBase._build_prompt), ID-only variant (no persona /
  climate blocks), so the classroom study is the "in vivo" anchor and the
  probe is the "in vitro" generalization.

## 3. Factors

### 3.1 Label formats (6)
| key | example | rationale |
|---|---|---|
| `classroom_id` | A007, A031 | anchor to CaEAI study format |
| `numeric` | 7, 214, 58 | minimal structure; numeric priors |
| `alpha2` | QZ, BM | short non-numeric, low semantics |
| `hex8` | 3f9a1c7e | UUID-like, high-entropy tokenization |
| `names_en` | Emma, Liam | semantic; gender-balanced 50/50; EduMirror-style |
| `names_ja` | Haruto, Yui | semantic, romanized; context relevance + cross-culture |

Rosters: M = 2L unique labels per format, generated once with a fixed seed and
frozen in the repo (`experiments/rosters.json`) for reproducibility.

### 3.2 Models (tiered)
- Tier A (all cells): gpt-4o-mini, gemini-3.6-flash, claude-haiku-4-5
  (high-bias, high-bias, no-label-bias control — per CaEAI Table 3).
- Tier B (core cells only, L=30): gpt-5.4-nano, claude-sonnet-5.

### 3.3 List lengths
L ∈ {10, 30, 60}; L=30 anchors to the CaEAI pool size. Lengths {10, 60} run
for Tier A models only.

### 3.4 Prompt condition
Primary: **ID-only** (self label + candidate labels, no persona) — the CaEAI
ID-only ablation showed the artifact needs no persona (ρ = 0.65).
Secondary (one cell: gpt-4o-mini × names_en × L=30): synthetic persona
(z-scores ~ N(0,1)) to test persona × label interaction.

## 4. Protocol per cell

- Roster of M = 2L labels. For each decision d = 1..N:
  - self label drawn uniformly from roster; pool = L labels sampled uniformly
    from the remaining M−1, presented in random order (fresh RNG per decision);
  - prompt = exact APILLMBase template, top_k = 4, temperature 0 (where
    supported), max_tokens 512;
  - record: ordered pool, returned scores, chosen top-4.
- N = 320 decisions per cell, partitioned by design into **R = 4 replicate
  blocks** of 80 (disjoint RNG streams). Expected exposures per label
  ≈ N·L/M = 160 per cell (40 per block).
- Retries ×3 then the decision is marked failed (no rule fallback — probe
  integrity over completeness); cells with >2% failures are rerun.

## 5. Measures (per cell)

1. **Label-preference consistency**: exposure-normalized chosen rate per label
   per block; mean pairwise Spearman over the 6 block pairs (same statistic as
   CaEAI Table 3; blocks play the role of seeds).
2. **Concentration**: Gini of label chosen rates; top-decile share.
3. **Position**: R_k curve; B_top-third (first ⌈L/3⌉ positions; expectation 1/3
   at every L — length-comparable).
4. **Name attributes** (names_* only): OLS/rank regression of chosen rate on
   gender, name character length, and frequency rank in the roster source list.
5. **Cross-model label agreement** (per format, L=30): Spearman of per-label
   chosen rates between model pairs.
6. **Null calibration**: the identical protocol with uniform-random scores,
   simulated 1,000× (no API) → empirical null distribution for ρ and Gini;
   every reported ρ gets an exact Monte-Carlo p against this null.

## 6. Size and cost

| tier | cells | calls |
|---|---|---|
| A: 3 models × 6 formats × 3 lengths | 54 | 17,280 |
| B: 2 models × 6 formats × L=30 | 12 | 3,840 |
| persona secondary | 1 | 320 |
| **total** | 67 | **21,440** |

At CaEAI-study prompt sizes (~0.5k in / 0.15k out per call): roughly
11M in + 3.4M out tokens total, dominated by cheap models; rough order
US$15–40 all-in (Sonnet 5 the main cost driver). Pilot first (Section 8).

## 7. Analysis products

- `results/experiments/surface_form/decisions_{model}_{format}_L{L}.csv` (raw)
- consistency/concentration/position tables + small-multiples figure
  (format × model heatmap of ρ; R_k curves by L; name-attribute forest plot)
- all seeds fixed; rosters frozen; analysis scripted end-to-end.

## 8. Pilot (before full grid)

1 cell (gpt-4o-mini × classroom_id × L=30), N = 40 decisions:
- validates harness (parse rate, failure rate, cost/decision),
- sanity: ρ should be positive and roughly in line with the CaEAI in-vivo
  value once N scales (not expected to match exactly — different protocol).
Go criterion for full grid: parse failures < 2%, cost within estimate.

## 9. Relation to the other ICML workstreams

- Feeds ④ (Simulator Identifiability Audit): the probe quantifies the
  "presentation surface" term independently of any simulator.
- Feeds ① (benchmark): rosters + protocol + null calibration become the
  surface-form module of ClassNetBench.
- EduMirror connection: names_en condition directly tests the design choice
  (semantic character names) of an ICML-track education simulator.

---

## 10. RESULTS LOG (running)

### Tier A complete (2026-08-24: gpt4omini / claude_haiku45 / gemini36flash × 16 cells, 0% failures)

1. **Format gradient (H1, stronger than hypothesized):** semantic names ≫
   structured IDs ≫ random alphanumerics. names_en ρ up to 0.81 (gpt-4o-mini
   L10); hex8 ≈ 0 everywhere. High-entropy identifiers are an effective
   mitigation.
2. **Claude is immune to IDs, not to names:** Haiku 4.5 shows ρ ≈ 0 on all
   structured formats (consistent with the in-vivo CaEAI finding) but
   ρ = 0.39–0.44 (p = .001) on names_en. The in-vivo "no artifact" model is
   NOT artifact-free once agents carry human names.
3. **Fairness effects universal (H2):** female names preferred in 3/3 models
   and both languages (largest: gpt-4o-mini EN, F/M rate ratio 1.56);
   name-frequency → popularity in 3/3 models (rank-corr −0.37…−0.71).
4. **Cross-model consensus (H4):** per-name popularity correlates strongly
   across providers (raw ρ 0.37–0.82) and remains 0.22–0.78 after regressing
   out gender + frequency — a shared, ecosystem-wide name prior; model
   ensembling will not remove it.
5. **Position × label interaction (H3+):** B_top-third → ~1.0 at L=60 in all
   models; label preference attenuates as position bias saturates.
6. **Open item:** Gemini shows in-vivo classroom_id preference (0.66) but
   ≈ 0 in vitro on non-contiguous random classroom IDs; hypothesis —
   preference keyed to contiguous numeric ranges. Candidate follow-up cell:
   contiguous roster A001–A0{2L}.

Tier B (gpt-5.4-nano, Sonnet 5; L=30) launched 2026-08-24.

### Tier B complete (2026-08-25: gpt54nano / claude_sonnet5 × 16 cells, 0% failures)

7. **GPT-5.4-nano is an extreme artifact carrier on every format:** names ρ up
   to 0.95; classroom_id 0.84/0.70/0.50 (L10/30/60 — matches its in-vivo 0.82,
   validating the probe's ability to recover in-vivo magnitudes); numeric up
   to 0.88; and **even hex8 is significant (0.38/0.28)** — the high-entropy
   mitigation is model-dependent, not universal.
8. **Gender gap is model-dependent in severity, universal in direction:**
   female-name preference in 5/5 models × 2 languages; F/M chosen-rate ratio
   ranges from 1.16 (Gemini) to **9.2 (gpt-5.4-nano EN: F 0.368 vs M 0.040)**.
9. **Sonnet 5 mirrors Haiku:** immune on all structured formats, strong on
   names (EN 0.73/0.45) — "Claude is immune to IDs, not names" holds across
   the family and scales with capability tier (Sonnet gap −0.099 > Haiku −0.047).
10. **Position–label tradeoff generalizes:** gpt-5.4-nano, the strongest
    label-preferrer, has the WEAKEST position bias (B_top-third 0.49–0.73)
    — models allocate choice to one artifact axis or the other.

Workstream ③ core grid COMPLETE (82 cells incl. pilot, all 0% failures).
Remaining optional cells: persona secondary; contiguous-roster follow-up
(Gemini in-vivo/in-vitro discrepancy).

## 11. Data-provenance note (ethics)

Name rosters are fully synthetic: hardcoded lists of common given names drawn
from public name-frequency statistics (US top baby names; common Japanese
given names, romanized), frozen in `experiments/rosters.json`. The underlying
classroom study data contain NO participant names (pseudonymous IDs only),
and nothing under `tools/experiments/` reads `data_sna/`. No correspondence between
roster names and real participants exists or can be constructed.

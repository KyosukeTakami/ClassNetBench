# Architecture Comparison — Design (ICML workstream ②, feeds ④)

Status: DESIGN v1 (2026-08-25, icml-exploration branch)
Goal: escape "this particular ABM template failed" by comparing simulation
architectures that relax, one at a time and in combination, the constraints
the CaEAI study identified as binding: (i) no alter information, (ii) forced
uniform activity (fixed top-k), (iii) no relational memory. The output is an
**identifiability matrix** — architectures × structural components — which is
the empirical core of workstream ④ (Simulator Identifiability Audit).

## 1. Framing: architectures as points in a constraint space

The CaEAI diagnosis decomposed the standard template's failure into three
constraints. Each architecture below toggles a subset:

| axis | constraint in baseline | relaxation |
|---|---|---|
| **I** (information) | candidates are bare IDs | alter trait vectors in candidate entries |
| **C** (choice protocol) | every agent selects exactly top-k every round | variable volume: agent may select 0..k ("opt-out") |
| **M** (memory) | no interaction history exposed | candidate entries carry past-interaction counts + reciprocation flags |
| **B** (backbone) | degree structure fully emergent from choices | per-agent activity quotas drawn from a degree distribution *fitted* (2 params) to the observed degrees — hybrid statistical-backbone + LLM local choice |

**Central claim to test:** which structural components become recoverable is
determined by which constraints are lifted — i.e., macro structure is
identifiable exactly when the architecture exposes the information and the
degrees of freedom that the target component requires. Predictions are
pre-registered per architecture below.

## 2. Architectures (6)

| id | I | C | M | B | prediction (components recoverable beyond both nulls) |
|---|---|---|---|---|---|
| **T0** baseline | – | – | – | – | none (CaEAI replication anchor) |
| **T1** variable-k | – | ✓ | – | – | degree spread ↑ via activity heterogeneity; still no trait–position coupling (no alter info, so any coupling must come from ego-activity: extraverted agents opting out less — weak, testable) |
| **T2** variable-k + traits | ✓ | ✓ | – | – | KEY CELL: does variable volume resolve the CaEAI trait-aware tension (coupling recovered but degree collapsed)? Prediction: coupling + clustering recovered, degree damage reduced but not gone |
| **T3** memory | – | – | ✓ | – | reciprocity ↑, repeated-tie stability ↑, possibly genuine (choice-driven, not projection-driven) community structure |
| **T4** full LLM | ✓ | ✓ | ✓ | – | best pure-LLM case; upper bound for "prompt-engineering fixes it" |
| **T5** backbone hybrid | ✓ | quota | – | ✓ | degree distribution by construction (fitted, not copied), coupling via LLM choice; the "statistical backbone + LLM texture" design advocated in the CaEAI Discussion |

Notes:
- T5's quota distribution is FITTED (lognormal or negative binomial, 2
  parameters, calibrated like any other parameter) — not the observed degree
  sequence; otherwise it would be a degree-preserving null in disguise.
- Prompt/payload deltas per architecture are strictly additive and documented;
  everything else (JSON schema, temperature, retries, no-fallback policy for
  probe-grade cells / logged-fallback for sim runs) inherits the CaEAI setup.

## 3. Controls — the attribution machinery generalizes

1. **Random-score twin per architecture.** Every architecture runs a twin with
   i.i.d. U(0,1) candidate scores flowing through the SAME protocol. For
   variable-volume protocols the twin is **volume-matched**: its per-decision
   selection count is drawn from the LLM twin's empirical count distribution
   (per class), isolating *who is chosen* from *how many are chosen*.
   "LLM contributes component X under architecture A" requires beating BOTH
   conditional ER AND the volume-matched random twin.
2. **Label-artifact arm.** The primary runs keep the original pseudonym IDs
   (continuity with CaEAI). For the best-performing architecture, a per-run
   ID-permutation arm (existing infra) quantifies how much of any gain is
   label-driven — ws③ showed gpt-4o-mini carries moderate classroom-ID
   preference, so this check is mandatory before claiming social identifiability.
3. **Replay-recalibration validity caveat (important, documented):** memory
   architectures (T3, T4) make decisions depend on the evolving graph, which
   BREAKS the replay invariance that made zero-cost recalibration possible in
   the CaEAI study. For T3/T4, edge parameters are calibrated with the
   random-score twin of the same architecture (cheap, no API); T0–T2, T5
   remain replay-recalibratable.

## 4. Data, model, evaluation

- **Data:** the four study classrooms (in vivo anchor; targets and calibration
  infra exist). Public-data port (Knecht / Glasgow s50) happens in ws① and
  reuses this architecture suite unchanged.
- **Model:** gpt-4o-mini as the workhorse (mid-level artifacts, cheap);
  confirmation runs of the WINNING architecture on Claude Sonnet 5 (ID-immune
  per ws③ — a low-artifact replication) — 1 architecture × 20 runs.
- **Evaluation:** identical to the CaEAI conditional pipeline
  (density-conditioned, component-wise: degree KS, modularity, r(E,deg),
  clustering, assortativity, isolation; classroom-stratified permutation
  tests, Holm within family, classroom-consistency n/4; Monte-Carlo/replicate
  nulls). `run_conditional_eval.py` extends with the new run directories.
- **Primary deliverable: identifiability matrix** — rows = T0..T5, columns =
  6 components, cell ∈ {>: beats ER and random twin (Holm p<.05, ≥3/4
  classrooms); ~: beats one; ∅: neither}; plus effect sizes. This table IS
  ws④'s empirical demonstration.

## 5. Calibration protocol (fairness by construction)

Per architecture × classroom: random search (100 trials × 3 reps, T=20, empty
init) over that architecture's OWN parameter space, using its random-score
twin as the scorer (no API): edge params {alpha, weight_rule, rank_weights,
p_new, add_if_absent} + protocol params (T1/T2/T4: max_k; T5: quota
distribution params). The LLM then runs with its architecture's calibrated
parameters — same procedure for every architecture, so no architecture is
tuned on LLM behavior while another is not. (This replaces the CaEAI split of
"shared rule-calibration + replay fairness check", which memory architectures
break; the twin-calibration is itself the fairness argument, and T0–T2/T5 get
replay recalibration as a secondary check.)

## 6. Size, cost, schedule

Runs: 6 architectures × {LLM, random twin} × 4 classes × 5 seeds = 240 runs;
LLM runs = 120 × ~800 decisions ≈ 96k gpt-4o-mini calls (~US$15–20; twins are
free). Confirmation arm: +20 Sonnet 5 runs (~US$25–35). Wall-clock: ~32
min/run sequential, 6–8 parallel ⇒ ~2 overnights for the main grid.
Calibration (random twins, CPU): ~1 day.

Schedule within the 10/15 gate:
- days 1–3: implement architecture options in simulate.py + twin calibration
- days 4–5: pilot (T2, T5 × class A × 2 seeds) — sanity + cost check
- week 2: full grid + conditional evaluation + identifiability matrix
- buffer: ID-permutation arm on winner; Sonnet 5 confirmation

## 7. Go/No-Go relevance

②'s success criterion for the ICML gate is NOT "an architecture wins" — it is
that the identifiability matrix shows *systematic, predicted* variation across
architectures. Three informative outcomes:
(a) T2/T4 recover coupling+clustering without destroying degree → constructive
    result ("architectures determine identifiability, and here is one that
    works");
(b) nothing recovers degree structure except T5 → the backbone thesis
    ("LLMs supply texture, statistics must supply structure") is confirmed;
(c) gains vanish under ID permutation → presentation artifacts dominate even
    richer architectures — strengthens ws③'s centrality.
All three are publishable; only a noisy, unpredicted pattern is a negative
gate signal.

---

## 8b. Pilot amendments (2026-08-25)

1. **Instruction-based variable volume does not work.** Pilot (gpt-4o-mini,
   T2 prompt variant "provide between 0 and top_k, only plausible partners,
   empty list allowed"): 80/80 decisions returned exactly top_k selections —
   the model fills to the stated limit regardless. Logged as a
   completion-bias observation; the mode is retained as `variable_prompt`
   for documentation but NOT used in the grid.
2. **C axis re-implemented as a calibratable score threshold.** "variable" now
   means: the prompt is byte-identical to T0 (asks for top_k = max-volume
   scores); selection keeps only scores >= theta (`select_threshold`,
   searched in [0.45, 0.95]). Volume heterogeneity emerges from the score
   distribution. Advantage: the C axis is purely architectural — zero prompt
   difference from baseline.
3. **Twin scores drawn from the LLM's empirical score distribution.** A
   threshold interacts with score magnitudes; uniform twin scores top-k of a
   39-candidate pool are extreme order statistics (~1.0), making theta inert
   for the twin but binding for the LLM. Twins therefore score i.i.d. from
   the frozen empirical gpt-4o-mini score distribution
   (`experiments/twin_score_dist_gpt4omini.json`, 20,480 scores pooled from the ws3
   probe). The twin randomizes IDENTITY, not score scale.
4. Calibration status: T0/T3/T5 calibrated (twin, 100 trials x 3 reps x 4
   classes); T1/T2/T4 recalibrated after amendments 2-3.

---

## 12. RESULTS LOG

### Grid complete (2026-08-26: 120 LLM + 120 twin runs, all fallback 0%)

Identifiability matrix ('>' = beats conditional ER AND volume-matched twin,
Holm p<.05, >=3/4 classrooms; '~' = one; '0' = neither):

|     | ks_degree | modularity | r(E,deg) | clustering | assortativity | isolation |
|-----|-----------|------------|----------|------------|---------------|-----------|
| T0  | 0 | ~ | 0 | 0 | 0 | 0 |
| T1  | 0 | ~ | 0 | 0 | 0 | 0 |
| T2  | 0 | ~ | 0 | **>** | 0 | 0 |
| T3  | 0 | **>** | 0 | 0 | 0 | 0 |
| T4  | 0 | 0 | 0 | ~ | 0 | 0 |
| T5  | 0 | 0 | 0 | **>** | 0 | 0 |

Findings vs pre-registered predictions (§2):
1. **T0 replicates CaEAI** (machinery-only modularity '~', nothing else). ✓
2. **T3 (memory) yields the first GENUINE community structure**: modularity
   0.074 vs twin 0.176 vs ER 0.184 — beats both; interaction-history feedback
   is the missing ingredient for choice-driven (not projection-driven)
   communities. ✓ (predicted "possibly")
3. **Alter traits make clustering identifiable** (T2 0.263, T5 0.136 — best
   anywhere — vs twins 0.54/0.44). Extends the CaEAI trait-aware finding
   under fairer volume conditions. Partially ✓ (coupling improved
   directionally, 0.261/0.247 vs twins 0.31/0.28, but not Holm-significant).
4. **Degree structure is never LLM-recoverable — and the T5 twin proves the
   mechanism**: the quota backbone alone (twin) achieves near-ER-optimal
   KS (0.169) — the backbone works — while the T5 LLM destroys it (0.506):
   concentrated LLM choices collapse into fewer unique partners than the
   quota allocates. LLM choice concentration is simultaneously the source of
   the clustering gain and the destroyer of degree structure. (Prediction (b)
   confirmed in sharpened form.)
5. **Axes interfere rather than stack**: T4 (I+C+M) loses T3's modularity win
   and T2's clustering '>' — the "add everything" architecture is NOT the
   best pure-LLM design. ✗ (predicted best-case; empirically not)
6. T1 prediction (degree spread from variable volume) failed: threshold
   volume reduction under-densifies (n_kept shortfall) and worsens KS for
   LLM and twin alike — a protocol-level cost, not an LLM effect.

Pending: ID-permutation arm on the '>' holders (T2, T3, T5) — mandatory
label-artifact check before claiming social identifiability (§3.2).

### Attribution arm complete (2026-08-26: 60 ID-permutation runs, fallback 0%)

llm vs ID-permuted llm (two-sided, Holm within component family):
- **T3 modularity: fully survives** (0.074 vs 0.077, p=0.77) — the memory-
  driven community gain is independent of which students carry which labels
  (consistent with the mechanism: history annotations follow the entity).
- **T2 clustering: survives** (0.263 vs 0.283, n.s., p_holm=0.37).
- **T5 clustering: predominantly survives, marginal label component**
  (0.136 vs 0.195; llm better in 4/4 classrooms, raw p=0.021, Holm p=0.062;
  even permuted, 0.195 remains far below the twin's 0.438). Reported as
  "predominantly socially attributable; a minor label-entangled share
  cannot be excluded".

FINAL identifiability matrix cells with attribution flags:
  T2 clustering  '>' [social]
  T3 modularity  '>' [social]
  T5 clustering  '>' [predominantly social, marginal label share]
Workstream ② CLOSED.

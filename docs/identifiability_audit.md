# The Simulator Identifiability Audit — Formalization (ICML workstream ④)

Status: v1 (2026-08-26, icml-exploration branch)
Role: the conceptual core of the ICML paper. Turns the empirical program
(CaEAI in-vivo study + ws② architecture grid + ws③ surface-form probe +
ws① benchmark) into a general, reusable audit framework with explicit
definitions, five necessary-condition principles, and an operational
protocol. Theory-lite by design: principles are stated with mechanism
arguments and verified empirically, not proved as theorems.

---

## 1. Setup and definitions

**Simulator.** A generative social simulator is a tuple **S = (A, π)** where
the *architecture* **A = (I, C, D)** consists of:
- **I — information exposure**: the map from world state to each decision
  context (what an agent is shown: own attributes? alter attributes?
  interaction history? and under what surface form — labels, ordering);
- **C — choice protocol**: the per-decision action space and scheduling
  (who acts, when, selecting how many alters, under what constraints);
- **D — edge dynamics**: the map from choice sequences to graph state
  (weight accumulation, new-edge gating, deduplication, any projection);

and **π — the agent policy** maps decision contexts to choices (an LLM, a
statistical rule, or random).

**Targets.** A set of structural components Φ = {φ₁…φ_m} computed on the
final graph conditional on density (here: degree-distribution KS, modularity,
trait–position coupling r(focal, degree), clustering, degree assortativity,
isolate rate) with respect to an observed network.

**Reference policy.** ρ_A = the *volume-matched random policy* for
architecture A: i.i.d. scores drawn from the audited policy's empirical
score distribution, per-decision selection counts drawn from its empirical
count distribution, flowing through the same (I, C, D).

**Definition 1 (policy-identifiability).** Component φ is
*policy-identifiable under A on data 𝒟* if the audited policy π separates
from ρ_A on φ:  err_φ(S(A, π)) < err_φ(S(A, ρ_A)) with statistical support
(stratified permutation over sites, multiplicity-corrected), where err_φ is
the density-conditioned discrepancy to the observed network. Intuition: A
leaves π a degree of freedom that is *visible in φ*. If no policy can
separate (in particular the audited one does not), φ is *unidentifiable
under A*: observing φ tells you nothing about the policy's social behavior.

**Definition 2 (social attribution).** A policy-identifiable gain on φ is
*socially attributable* if it is invariant under entity–surface decoupling:
(i) it survives per-run permutation of displayed labels (the gain attaches
to simulated individuals, not label strings), and (ii) it is not carried by
presentation position. Otherwise the gain is a *presentation artifact*.

The audit's output is the pair: **identifiability matrix** (architectures ×
components, policy-identifiability) + **attribution flags** (per gain:
social vs artifact).

**Analogy.** This is parameter identifiability transposed to simulators: the
"parameter" is the policy's social behavior; the "likelihood" is the
distribution of observable graph statistics; an architecture under which
that distribution is flat in the policy direction renders the behavior
unidentifiable — no experiment on φ can reveal it. The random twin is the
audit's flat-direction probe.

---

## 2. Five necessary-condition principles

Each principle has the form "φ is policy-identifiable under A only if A
provides X", argued mechanistically and verified in the empirical program
(verification pointers in brackets refer to the ws② identifiability matrix,
the ws③ probe, and the CaEAI in-vivo study).

**P1 — Attribute coupling requires alter information.**
If I shows candidates as bare labels, the policy's choice function is
exchangeable over candidates given surface forms; any dependence of choice
on alter attributes is impossible in principle, so trait–position coupling
and attribute-driven clustering are unidentifiable — whatever residual
structure appears must be a surface artifact (P5).
[Verified: T0/T1/T3 coupling & clustering = 0 in the matrix; exposing alter
traits flips clustering to identifiable (T2, T5 '>'); in-vivo trait-aware
recovered coupling directionally. Trait distance analysis shows the coupling
channel is convergent popularity selection, not homophily.]

**P2 — Degree heterogeneity requires volume degrees of freedom the policy
can actually use.**
Under uniform mandatory top-k, out-volume is constant; degree spread can
only arrive through in-degree concentration, which D's deduplication
converts into weight, not degree. A backbone (quota) supplies the volume
mechanically — but a *concentrated* policy collapses allocated volume onto
few distinct partners, destroying the very heterogeneity the backbone
provides.
[Verified: KS column = 0 everywhere for LLM policies; T5 twin achieves
near-optimal KS 0.169 (backbone works mechanically) while T5 LLM degrades to
0.506 (concentration collapse). T1's threshold volume under-densifies for
LLM and twin alike — a protocol cost, not a policy effect.]

**P3 — Choice-driven community structure requires feedback (memory).**
Without interaction history in I, the policy is a memoryless map; repeated
co-selection patterns that constitute genuine communities cannot condition
on past ties, so any modularity advantage must come from D (weight
concentration + density projection), which the random twin reproduces.
Exposing history makes tie-reinforcement expressible and communities
policy-identifiable.
[Verified: T0 modularity '~' explained by machinery (random twin also beats
ER; projection-provenance analysis); T3 modularity '>' — the only genuine,
policy-attributable community structure in the program.]

**P4 — Concentration couples local gains to global losses.**
For any policy with concentrated preferences, D's deduplication makes local
closure (clustering, triangles) and degree spread compete through the same
concentration parameter: the more different egos converge on the same
alters, the more triangles and the fewer distinct-partner degrees. Lifting
one constraint therefore redistributes error rather than removing it;
architecture axes need not compose (the "add everything" design can lose
individual gains).
[Verified: in-vivo trait-aware (clustering ↑, KS/assortativity collapse);
T2/T5 same signature; T4 loses both T3's modularity win and T2's clustering
'>' — axes interfere.]

**P5 — Social attribution requires surface controls.**
Policies carry preference mass over presentation surface forms themselves —
consistent label preferences (strongest for human names: universal across
five models from three providers; gender- and frequency-loaded; shared
across models even after controlling attributes) and extreme positional
bias (87–99.9% of choices from the first third of a randomized list). Any
entity-level structural claim made without decoupling controls is
confounded: apparent popularity may attach to the label, not the simulated
individual.
[Verified: ws③ grid; the two-space permutation test (real-student ρ = 0.01
vs displayed-label ρ = 0.78) is the canonical attribution instrument; the
ws② permutation arm applies it to the matrix's '>' cells.]

---

## 3. The audit protocol (operational)

Given a simulator S = (A, π), an observed network with actor attributes, and
a focal trait:

1. **Condition on density.** Project every generated graph to the observed
   edge count; evaluate components Φ separately (no composite index at the
   primary endpoint).
2. **References.** Conditional ER (chance), degree-preserving rewiring
   (diagnostic), trait-informed dyadic logistic (attribute-signal upper
   reference). [ws① runner]
3. **Twin.** Run ρ_A: same (I, C, D), scores from π's empirical score
   distribution, volumes from π's empirical count distribution.
4. **Policy-identifiability tests.** Site-stratified permutation tests of π
   vs ER and π vs ρ_A per component, Holm within family, plus per-site
   direction consistency → matrix row for A.
5. **Attribution controls.** (a) Per-run label permutation; recompute
   preference consistency in real-entity and displayed-label spaces; a
   social gain must survive in entity space. (b) Surface-form probe (label
   formats × list lengths) to measure the policy's artifact load, with the
   Monte-Carlo protocol-matched null. (c) Position-specific selection rates.
6. **Mechanism recovery (optional but recommended).** Re-run on synthetic
   data with planted mechanisms; a simulator claiming mechanism M must
   recover M's component signature when M is present and NOT produce it
   when absent (synthetic_null).
7. **Report.** Matrix + attribution flags + artifact load. Claims of the
   form "the simulator reproduces φ" are licensed only for cells that are
   policy-identifiable AND socially attributable.

Costs: steps 1–4 need one twin per architecture (no extra API for the twin);
step 5(a) is one extra LLM arm for winning cells; 5(b) is simulator-free.

---

## 4. Worked instantiation (this program)

| principle | audit instrument | outcome |
|---|---|---|
| P1 | T0↔T2 information toggle | clustering flips 0 → '>' with alter traits; coupling directional |
| P2 | T5 twin vs T5 LLM | backbone KS 0.169 vs LLM 0.506 — concentration collapse isolated |
| P3 | T0↔T3 memory toggle | modularity '~'(machinery) → '>'(policy) |
| P4 | T4 vs {T2, T3} | composed axes lose individual gains |
| P5 | two-space permutation + probe | labels-not-students (0.78 vs 0.01); artifact load model-dependent (names universal, IDs OpenAI/Gemini, hex ≈ safe except 5.4-nano) |

Pre-registered predictions vs outcomes are logged in
`iclr/architecture_comparison_design.md` §2/§12 — including the two misses
(T1 volume prediction; T4 best-case prediction), which the framework
explains post hoc via P2 (protocol cost) and P4 (interference).

## 5. Scope and limitations

Necessary-condition claims, not sufficiency: providing information/volume/
memory makes a component identifiable, not correct. Site count is small
(4 classrooms in vivo; public datasets extend regimes); principles are
verified on one simulator family (persona-conditioned scoring agents) and
one policy class per run — cross-policy generality rests on the five-model
ws③ grid and the two-provider in-vivo grid. Definitions are relative to the
component set Φ and the density-conditioned evaluation; dynamics (temporal
targets) are future work.

## 6. ICML paper mapping

- §1–2 intro/related: validation gap + auditing literature (Pandey & Jajoo;
  Liao; Li & Tao; Ye et al.)
- §3 framework: this document's §1–2
- §4 audit protocol: §3
- §5 in-vivo study (compressed CaEAI results as the anchor case)
- §6 architecture grid + identifiability matrix (ws②)
- §7 presentation artifacts (ws③, Fig: heatmap + two-space permutation)
- §8 benchmark (ws①) + mechanism recovery
- §9 discussion: design guidance (what to expose, what to constrain,
  what to control) + fairness implications (name artifacts on minors)

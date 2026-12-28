# Data terms and provenance

This repository redistributes **no observed network or person-level data**.
Every dataset is either fetched from its original host at run time or
generated synthetically.

## Public networks (fetched by `classnetbench/fetch.sh`)

Both datasets are distributed by the **SIENA datasets archive**
(https://www.stats.ox.ac.uk/~snijders/siena/siena_datasets.htm), which makes
them available for research and teaching. The archive states no formal
license; the accepted terms of use are (i) use for research/teaching,
(ii) citation of the data originators and of the archive publication,
(iii) no re-hosting of the files. This repository follows all three:

| dataset | what is used | not included here | required citations |
|---|---|---|---|
| **Knecht klas12b** (one Dutch secondary-school class, 4 waves) | friendship nominations of wave C (`klas12b-net-3.dat`); traits sex, age, ethnicity, religion, delinquency, alcohol (z-scored; values coded missing are mean-imputed and counted); actors whose nomination row is entirely missing are dropped, leaving n=23 | the `.dat` files (fetched) | Knecht (2008) PhD thesis; Snijders, van de Bunt & Steglich (2010) *Social Networks* 32:44–60 |
| **Glasgow s50** (50-girl excerpt of the *Teenage Friends and Lifestyle Study*, West of Scotland, 3 waves) | wave-1 friendship nominations; traits alcohol, drugs, smoking, sport, family event (z-scored); n=50 | the `.dat` files (fetched) | West & Sweeting (1995); Michell & Amos (1997); Pearson & Michell (2000); the SIENA archive |

What **is** tracked in `experiments/` are derived, aggregate quantities only:
calibrated simulator parameters, leaderboard scores, component-wise error
tables, permutation-test results, and LLM score distributions. None of them
contains node identifiers, nominations, or attribute values of the public
datasets, and none permits reconstruction of the original networks.

If the archive's terms change, or if you intend to use the loaders for a
purpose other than research/teaching, consult the archive page and the
original studies' investigators.

## In-vivo classroom data (paper only)

The four classroom networks used for the in-vivo anchor study are
pseudonymized student-level data collected under an institutional ethics
approval and **cannot be distributed**. Nothing derived from them at the
person level is in this repository; the aggregate results reported for them
are in `experiments/arch_eval/` and `experiments/arch_calib/` (parameters and pooled
statistics only).

## Synthetic data

`classnetbench/synthetic.py` generates planted-mechanism networks from fixed
seeds; the name rosters for the surface-form probe (`experiments/rosters.json`) are
drawn from public name-frequency lists and are not the names of any study
participant.

# Model plan (31 December 2026)
Written after the pre-set tests and the verdict, and before any model was run on real or simulated data. Not registered.

## What can and cannot be identified
Observed change in police records = real change + police recording drift. Observed change in certificates = real change + certificate recording drift. The data identify the two observed changes and the DIFFERENCE between the drifts. They cannot identify a drift shared by both systems. The model therefore needs an outside assumption on drift, states it openly, and reports how large a shared drift would have to be to overturn the result (tipping point).

## Model (each sex separately; 2016-2024; state s, year t)
- Police burn deaths (accident + suicide by fire): negative binomial, log mean = a_s + m_t + dP_t + (u_s + vP_s) x_t
- Certified burn deaths: negative binomial, log mean = b_s + m_t + dC_t + (u_s + vC_s) x_t + beta z_st
- x_t runs from 0 (2016) to 1 (2024). m_t: shared yearly change (real), free for each year, zero in 2016. u_s: state departures shared by both sources; vP, vC: departures in one source only.
- z_st: log certified NON-burn injury deaths, centred on the state's 2016 value or its mean: a proxy for certification coverage.
- dP, dC: random walks from zero in 2016, with standard deviation at 2024 of sP and sC and correlation rho.
- sP, sC are set by comparison causes, by this rule: root mean square of the national log change 2016-2024 in women (men for the male model) across, for police: accidental drowning, falls, electrocution, suicide by hanging, by poison, by drowning; for certificates: drowning, falls, self-harm, assault, all non-burn injury. Those changes include real change, so this overstates pure recording drift and is conservative.
- rho = 0.5 in the main analysis; 0 and 0.9 as sensitivity.

## Missing certificate cells
Zero burn deaths is treated as missing when the state-sex median of its non-zero years is 5 or more, or when the state reports no injury deaths at all.

## Estimands
R: real national change 2016-2024 (police-baseline-weighted). Observed changes GP and GC. D = GC - GP. Tipping point: shared fall in recording needed for the real fall to be only half the observed police fall.

## Simulation tests and pass marks (fixed now; 40 data sets each)
| Scenario | Truth | Pass mark |
|---|---|---|
| A. Drifts drawn from the assumed distribution | real change drawn between -80% and 0% | 95% interval for R covers truth in at least 34 of 40; mean error within 0.10 on the log scale |
| B. No drift | real fall 75% | at most 4 of 40 wrongly flag the sources as disagreeing (95% interval for D excludes zero) |
| C. Police recording alone falls by 60% | real fall 20% | at least 32 of 40 flag disagreement |
| D. As A, plus unseen partial under-reporting in 5% of certificate cells and heavy-tailed state departures | as A | covers in at least 32 of 40 |
| E. Both systems lose 65% of burns | real fall 20% | no pass mark: the model is expected to FAIL here. Reported to show the limit |

**Stop rule:** if A, B or C fails and no coding error is found, stop. D failing means the claim must be weakened or the model changed and retested on new simulated data.
**Go rule for the paper:** on real data, the 95% interval for R must exclude a fall of less than half the observed police fall in the main analysis, and the tipping point must be reported in the abstract.

**Note, before the tests were run:** one trial data set (scenario B) took 100 seconds, so the model was rewritten in terms of the police yearly path and the drift difference. This is the same model with a flat prior on m; the unidentified part of dP is drawn afterwards from its exact conditional distribution. Pass marks unchanged.

**Note, before the full tests:** the sampler was made faster in stages (state slopes re-expressed, a checked fast likelihood formula, data sets fitted in one batch). The statistical model and pass marks did not change. The few scenario B trial data sets used for timing (seeds 0 to 3) are not reused: the tests use seeds 100 to 139.

**Note, first full test abandoned (31 December, 20:45):** 6 of 10 parts hit a time limit and some finished data sets had poor sampler convergence (R-hat up to 1.14, 132 divergences in one). Cause: the state certificate slopes were sampled in centred form although certificates carry little information on them. They are now non-centred, and the model runs in a compiled sampler (`08c_nuts.py`) whose log density and gradient match the original to rounding error (`08d_check.py`) and whose answers match on two data sets (`outputs/crosscheck/`). The statistical model and pass marks are unchanged.
Partial scores HAD been seen for scenarios A, B, C and E (20 data sets each): A 18/20 covered, B 0/20 flagged, C 20/20 flagged, E 0/20 covered. They are kept in `outputs/superseded_first_sampler/` and not used. The full test is therefore repeated on new data sets, seeds 200 to 239.
**Convergence rule, set before the repeat:** any data set with R-hat above 1.05 or fewer than 200 effective draws is refitted with twice the draws and reported; if it still fails, the test counts it as a miss.

**Simulation result (seeds 200 to 239; `outputs/10_simulation_score.txt`):** A, B, C and D meet their pass marks. Two of 200 data sets broke the convergence rule and passed after refitting with twice the draws. As expected, E fails (0 of 40 covered, 1 of 40 flagged): a loss of recording shared by both systems is invisible to this model.
**Rule added after the tests and before any real-data fit:** in scenario C the disagreement was flagged in 40 of 40 but the interval for R covered the truth in 0 of 40. So if the 95% interval for D excludes zero on the real data, R must not be reported as the real change, whatever the go rule says. A flag is itself not proof of a large error: it also appeared in 17 of 40 data sets in A, where R was well estimated.

**Age analysis, added after the model results (31 December, evening).** The certificate age pattern (Table 6) was listed as a next step in the verdict note, without a predicted result. The police age pattern was added after the certificate pattern had been seen. Both are exploratory and must be labelled so in the paper.

**Analyses added after the results, in response to a critical review of the draft (31 December, night).** `17_posthoc.py`: certificate data for 2020 and 2021 left out; series stopped at 2019 (drift sizes recomputed for 2016–2019 by the same rule); no adjustment for certified non-burn injuries; drift assumed downwards on average in both systems. `18_injury_age.py`: certified deaths from injuries other than burns by age. The drift ×1.5 and five-state analyses in `12_checks.py` were also not in this plan. All are post hoc. The claim above that the drift sizes are conservative is withdrawn: comparison causes mostly rose, and a real rise can hide a fall in recording.

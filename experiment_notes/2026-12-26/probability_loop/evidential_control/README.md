# Training-free allocation with subjective opinions, Yager fusion and two-stage planning

[Selected policy and V3](summary.csv) · [Budget sensitivity](budgets.csv) · [Equal-count ablations](matched.csv) · [Decision interface](decision.py) · [Validation](robust.json)

**Finding.** A retrospective policy improves the observed count at each of the 15 dataset–radius pairs, while reducing both expensive branches. The margins are sensitive to photographer composition. The three ingredients have no consistent, individually significant advantage over simpler controls. Most of the accuracy gain over V3 is already present in the [previous decision rule](../routing_followup/README.md).

## Results

The candidate uses one final coordinate per image and treats invalid outputs as misses. Each accuracy difference is measured in percentage points (pp). The five radii receive equal weight.

| Archive | N | Net 1 km | 25 km | 200 km | 750 km | 2,500 km | Mean pp (95% interval) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Im2GPS3K | 2,997 | +6 | +10 | +18 | +5 | +8 | +0.314 (+0.022, +0.634) |
| YFCC4k | 4,536 | +7 | +3 | +6 | +21 | +12 | +0.216 (−0.009, +0.398) |
| YFCC26k | 21,423 | +16 | +16 | +28 | +57 | +9 | +0.118 (+0.023, +0.209) |

The smallest net change is +3 at 25 km on YFCC4k, from 22 corrections and 19 newly introduced errors. Against the previous staged 90% policy, the new rule changes the five-radius mean by +0.120, +0.022 and −0.038 pp. Each paired interval for that comparison includes zero.

| Resource | On-demand V3 | Previous 90% staged rule | This candidate |
|---|---:|---:|---:|
| 7B hierarchical executions V | 28,956 | 26,060 | 26,060 |
| 32B direct predictions X | 18,438 | 18,223 | 16,183 |
| Five-sample name blocks N | 6,699 | 6,699 | 6,699 |

All methods require six direct 7B coordinates and one greedy geocode G per image. The candidate saves 2,896 hierarchy executions (10.00%) and 2,255 direct 32B predictions (12.23%) relative to V3 with its own branch-skipping logic. The recorded hierarchy steps decrease by 11,281 of 109,285 observed steps. Twelve rows have incomplete step fields, so step totals concern recorded values only. A step can contain several queries. Neither GPU time nor throughput was measured. Direct-sampling early stopping from the earlier work is excluded because these decisions require all six points.

## Decision procedure

The inference interface is [decision.py](decision.py). Select model **nested**, mode **no_sl**, quota **0.90** at both decisions and keep city priority enabled. The historical mode name disables the extra standard-deviation penalty only. The method retains a binomial subjective opinion with a neutral base rate and prior weight two. The default **full** includes the additional penalty and is reported separately. The original visual SL ratings and counterfactual visual question outcomes are absent from this archive. These are geometric opinions about region support. The planner controls calls to whole branches.

1. **Subjective Logic.** For radii 200, 750 and 2,500 km, centre on the six-coordinate medoid A. Each valid point at distance \(d\) contributes fractional evidence \(s_r=1/(1+(d/r)^2)\) for the region and \(1-s_r\) against it. With positive and negative sums \(S,F\), use the opinion \((S,F,2)/(S+F+2)\). Missing observations add no evidence. Produce a separate opinion for a city-level G. A non-city G is vacuous. The six draws can be correlated with each other and G. This dependence limits the interpretation of the resulting probabilities.
2. **DST.** For two opinions \((a,b,u),(c,d,v)\), Yager fusion gives positive mass \(ac+av+uc\), negative mass \(bd+bv+ud\), and ignorance \(uv+ad+bc\). Project half the ignorance to each outcome. Enforce increasing probabilities across radii and difference them to form four distance-ring probabilities. Monotonic repair was unnecessary for the selected policy in the three archives.
3. **Two-stage POMDP surrogate.** The latent variable is the true distance ring around A. The terminal loss is the average Brier risk at the three cumulative boundaries. For an action, weight the reduction in this risk by the assumed probability of each outcome. A local success from V or a successful regional correction from X gets an additional utility of 0.2. The response matrices and bonuses in [nested.py](nested.py) are modelling assumptions. They were never fitted to benchmark outcomes.
4. **Allocate V.** Its value includes immediate risk reduction, a local refinement bonus, and the expected value of a later X check relative to skipping V. The continuation value is the positive part of X value minus 0.003, with zero continuation on a resolved branch. Rank this marginal value and select 90% of the batch. The fixed quotas approximate a constrained allocation. The price is in surrogate utility units and does not enforce the quota on its own.
5. **Observe and replan.** If V was acquired, label the response resolved when the earlier supported gate rules out X, distant if still eligible and the valid V is over 750 km away, and unresolved otherwise. Apply the Bayes update using exactly that outcome. An unqueried V leaves the original belief intact. Name blocks follow the original geometry test. The eligibility gate also uses available geocodes and the pre-existing consensus rules. The planner approximates this gate during lookahead. X is the last action, so only its expected information value enters ranking.
6. **Allocate X and decide.** Among eligible rows, put images with city-level G first, then order within each stratum by X value. Acquire X for 90% of eligible rows. Apply the [existing re-anchoring and country redirection rule](../routing_followup/dispatch.py) using only responses actually selected. Quotas are rounded per batch. For the scalar replay a skipped X returns the empty record without a model call. GT and observations of unchosen actions are excluded from routing. Tie hashes only order identical priority scores.

## What survives a change of sample?

| Archive | Win all five in 100 reordered batches | Win all five in 1,000 photographer bootstraps | Weakest radius in bootstrap |
|---|---:|---:|---:|
| Im2GPS3K | 96/100 | 67.7% | 750 km (74.0%) |
| YFCC4k | 98/100 | 46.5% | 25 km (63.8%) |
| YFCC26k | 99/100 | 56.6% | 2,500 km (70.3%) |

Each reordering partitions the archive into batches of 100 and recalculates both quotas within every batch. Each bootstrap resamples whole photographers with replacement and recomputes both allocations including duplicates. The reported intervals use percentiles of the resulting mean differences. Win frequencies are sensitivity diagnostics, not probabilities of future success. None of the intervals corrects for selecting among many policies.

Holding calls fixed, removing any single photographer preserves all five wins. Excluding the 168 known YFCC4k placeholders leaves +7/+3/+6/+22/+13 hits. Excluding authors shared with either smaller archive leaves 16,117 YFCC26k images with +7/+6/+14/+40/+9. These filters do not create an untouched evaluation set.

The 85%/85% option saves 4,343 V and 3,032 X calls, but its three bootstrap win frequencies fall to 43.6%, 38.7% and 41.3%. The 90%/90% option has the highest worst-archive bootstrap win rate among the four budgets in [budgets.csv](budgets.csv). The wider [budget grid](binomial.csv) includes settings where the all-five condition fails.

## Selection history and interpretation

All three archives were inspected in prior work. The initial [development choice](comparison_lock.json) was a two-state controller using 95% of V and 95% of eligible X. It lost two hits at 2,500 km on YFCC26k. The 90%/95% alternative won all 15, with two margins of one hit. Subsequent changes were made after observing these outcomes.

- [First pass](results.csv) tested a binary spatial belief. Its routing could become indistinguishable from confidence ordering.
- [Second pass](rescue.csv) introduced a bonus for an X observation that identifies a region outside the current estimate. This reduced the tendency to drop X following distant V observations.
- [Third pass](nested.csv) represented four distance rings. At 90%/95% it lost one hit at 200 km on YFCC26k. Adding the city-first priority improved several low-budget runs. The [stability sweep](stability.csv) then showed that removing the additional within-family variance penalty improved all three mean estimates. We retained the basic subjective opinion and rechecked the resulting candidate separately.

### Exact matched-count controls

[matched.py](matched.py) gives each control exactly the same number of V and X executions as the candidate within each dataset. The realised X eligibility count can vary with V allocation. Positive numbers favour the candidate. All controls share the final location rule, which already incorporates multiple models.

| Candidate minus control, pp | Im2GPS3K | YFCC4k | YFCC26k |
|---|---:|---:|---:|
| Unsmoothed raw votes without DST | +0.007 | +0.026 | −0.027 |
| Direct empirical masses without SL prior | −0.027 | +0.049 | −0.026 |
| Average opinions instead of Yager fusion | −0.007 | +0.018 | +0.019 |
| Extra variance penalty on direct votes | +0.040 | +0.031 | +0.003 |
| No city-first priority | +0.087 | −0.026 | +0.057 |
| No reward for finding an alternative region | +0.007 | +0.018 | +0.004 |
| No posterior update after V | 0.000 | +0.004 | −0.012 |
| One-step V score without future X | +0.040 | −0.004 | +0.003 |

The simple raw-vote control also exceeded V3 at all 15 dataset–radius pairs. At the same counts, suppressing the posterior update cost little. Removing city priority lost 21 hits at the weakest YFCC26k radius against V3. Its paired five-radius effect against the candidate was +0.057 pp in the candidate's favour (95% interval +0.006 to +0.111). These are exploratory comparisons. Further work should focus on the observation model and the geographic precision of the available evidence. A fair next test would freeze the selected policy, the raw-vote comparator and V3 on new authors, cache the actual visual checks, and measure wall time and GPU-seconds on identical hardware.

## Reproduction and safeguards

- Run `python3 -B verify_results.py` for the standard-library audit. It regenerates [summary.csv](summary.csv) from per-image hits, verifies all branch counts and reconciles paired corrections and breaks.
- Run `bash reproduce.sh` for a new local CPU replay. It uses a temporary copy of the experiment files with the [same private archives, metadata and offline uv cache](../README.md#reproduction). It compares all CSV tables and the final diagnostic JSON to the saved run. No server login is needed.
- The [counterfactual cache builder](replay_control.py) evaluates four branch combinations with denied outputs redacted, and matches the previous 90% reference per image. The cache contains outcome labels and is used only for offline evaluation. The [independent check](robust.py) replays the selected control using a scalar callback, verifies eligibility, selected coordinates and hits, and perturbs hidden outcomes. Use [decision.py](decision.py) for the online routing interface.
- The order perturbations, photographer bootstrap, equal-count comparisons and argument checks are recorded in [robust.json](robust.json), [budgets.csv](budgets.csv) and [matched.csv](matched.csv). The analysis is CPU-only. No pending Qwen3 results were accessed.


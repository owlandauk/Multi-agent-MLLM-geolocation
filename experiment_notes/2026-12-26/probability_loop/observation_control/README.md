# Observation models and conflict-aware allocation

This is a CPU replay of 28,956 archived images. The [previous policy](../evidential_control/README.md), the development-selected policy and the exploratory hybrid each beat V3 at all 15 observed dataset–radius pairs. The advantage does not consistently survive changes in photographer composition. No component has a reproducible positive marginal effect across all three datasets.

## Matched cost and evaluation

The fixed V and X budgets come from the earlier policy. V is one hierarchical 7B execution and X is one direct 32B prediction. All arms retain six direct 7B predictions, one greedy geocode G and the same conditional blocks of five sampled names. Each arm outputs one coordinate for all five thresholds. Invalid predictions count as misses.

| Archive | Images | V | X | Name blocks |
|---|---:|---:|---:|---:|
| Im2GPS3K | 2,997 | 2,697 | 1,079 | 420 |
| YFCC4k | 4,536 | 4,082 | 2,308 | 1,386 |
| YFCC26k | 21,423 | 19,281 | 12,796 | 4,893 |

Total V and X calls fall from 28,956 and 18,438 under on-demand V3 to 26,060 and 16,183. That saves 10.00% and 12.23%, respectively. V may involve different numbers of internal steps. Equal branch counts establish neither equal GPU time nor equal token consumption.

## Performance and robustness

All five net columns count additional hits relative to V3. Mean is the equal-weight accuracy change in percentage points across the five radii. Win 5 is the fraction of 1,000 photographer resamples with strict improvements at all five radii. Each replicate reallocates V and X to match the original per-image rates, rounding counts and capping X jointly at the minimum eligible count. The cap affected two Im2GPS3K replicates and no YFCC replicates. The earlier analysis used a fraction of eligible X instead, so its resampling results differ slightly.

| Archive | Policy | 1 km | 25 | 200 | 750 | 2,500 | Mean | Win 5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Im2GPS3K | Previous | +6 | +10 | +18 | +5 | +8 | +0.314 | 65.3% |
| | Selected | +6 | +10 | +23 | +9 | +9 | +0.380 | 75.1% |
| | Hybrid | +6 | +11 | +20 | +6 | +9 | +0.347 | 68.9% |
| YFCC4k | Previous | +7 | +3 | +6 | +21 | +12 | +0.216 | 45.7% |
| | Selected | +6 | +1 | +1 | +17 | +7 | +0.141 | 30.2% |
| | Hybrid | +7 | +4 | +6 | +22 | +11 | +0.220 | 48.5% |
| YFCC26k | Previous | +16 | +16 | +28 | +57 | +9 | +0.118 | 55.4% |
| | Selected | +15 | +15 | +35 | +65 | +18 | +0.138 | 68.8% |
| | Hybrid | +15 | +15 | +37 | +64 | +13 | +0.134 | 62.5% |

For the hybrid minus previous comparison, the paired resampling intervals for mean pp are [−0.027, +0.083], [−0.044, +0.059] and [−0.013, +0.051]. All include zero. After excluding YFCC26k photographers shared with either smaller archive, the hybrid retains +7, +4, +23, +36 and +9 hits at the original allocation. Historical exposure remains. See [validation.json](validation.json) for intervals, per-radius frequencies and subsets.

## What changed

**Selected.** The [development lock](dev_lock.json) was made using Im2GPS3K before applying this suite to the two YFCC archives. All three archives had been studied in earlier work. No weights were fitted to labels. Labels informed configuration selection. The [160 observation variants](dev_observation.csv) were ranked by the sum of relative V log loss, X log loss and posterior ranked probability score. The [77 routing variants and three references](dev_routing.csv) use the minimum net hits, then mean gain for selection among the variants.

The latent state is the distance ring around the medoid of six direct draws, with cuts at 200, 750 and 2,500 km. Remove the medoid's own vote. Form two binomial subjective opinions from remaining draws and city-level G, with prior weight two and cumulative base rates 0.25, 0.5 and 0.75. Yager fusion transfers conflicting committed mass to ignorance. Add 0.2 times mean ignorance to the V score.

The observation likelihood mixes 25% of a fixed state-conditional channel with 75% of a smoothed histogram from the other draws. The V histogram includes three additional votes for city-level G. V outcomes use medoid distance cuts at 200 and 750 km, and X outcomes use 200 and 2,500 km. Missing V leaves the posterior unchanged. The two-stage POMDP approximation ranks V by expected risk reduction, refinement utility and the change in expected continuation value. The X decision uses paid V evidence and retains city priority. The final [coordinate rule](../routing_followup/dispatch.py) is unchanged. The likelihood and utilities are modelling assumptions. The archive supports geometric opinions and whole-branch planning only.

| Archive | V log loss | X log loss | Posterior RPS |
|---|---:|---:|---:|
| Im2GPS3K | 0.836 → 0.716 | 0.832 → 0.726 | 0.137 → 0.129 |
| YFCC4k | 0.907 → 0.821 | 0.922 → 0.853 | 0.176 → 0.172 |
| YFCC26k | 1.018 → 1.033 | 0.902 → 0.826 | 0.174 → 0.171 |

These comparisons hold the prior fixed (no_echo → observation in [audit.json](audit.json)). Lower is better. The log losses use all valid archived responses. RPS uses the true ring after a hypothetical V for every image. YFCC26k V log loss gets worse in this controlled comparison. Better forecasts alone cannot guarantee useful calls.

**Hybrid, exploratory.** All eligible images with city-level G already received X under the selected policy. The original conflict mass was zero elsewhere, so adding a residual conflict bonus changed no X selections. We tried [111 conflict variants per dataset](conflict.csv) and [64 stage pairings](stages.csv) after seeing transfer outcomes. The hybrid is fixed_novel. It plans with fixed channels, uses the mixed V likelihood for the actual update, then ranks X with the fixed channel. It subtracts 0.2 times the opposing support between the prior and V when V is at least 200 km from G, including missing G. The penalty scales with V resolution and is zero for absent V. Relative to dropping this penalty, it swaps 7, 59 and 79 X calls, changing five-radius means by 0.000, +0.031 and −0.003 pp. The hybrid improves the weakest dataset's resampling frequency relative to Selected while reducing it on both other datasets.

## Component attribution

Switches control SL prior weight (two vs zero), DST fusion (Yager vs averaging the two projected opinions and their ignorance), and planning (lookahead and posterior feedback vs myopic scoring with no posterior feedback). Physical eligibility remains enforced in all arms. The hybrid's direct disagreement feature remains available even without planning. Each main effect averages four paired on-minus-off contrasts. Interactions are differences of contrasts. Intervals use 5,000 cluster resamples of the paired outcomes conditional on the original allocation. They are descriptive and unadjusted for model selection and multiple comparisons.

| Policy | Component | Im2GPS3K pp | YFCC4k pp | YFCC26k pp |
|---|---|---:|---:|---:|
| Selected | SL | +0.025 | +0.007 | −0.041 |
| | DST | −0.005 | +0.015 | +0.035 |
| | Planning | +0.015 | −0.024 | +0.007 |
| Hybrid | SL | +0.028 | +0.029 | −0.043 |
| | DST | −0.022 | +0.018 | +0.030 |
| | Planning | +0.028 | 0.000 | −0.006 |

For Selected on YFCC26k, DST helps in all four combinations, with a mean interval of [+0.010, +0.061] pp. SL hurts in all four, with an interval of [−0.069, −0.014] pp. See [factorial rows](factorial.csv), [selected effects](contrasts.csv), [hybrid effects](hybrid_contrasts.csv), [single removals](comparison.csv) and [hybrid removals](hybrid.csv). A positive single removal comparison may depend on the presence of the other components.

A [16-cell prior weight sweep](strength.csv) isolated the repeated direct family as the larger source of degradation on YFCC26k. The exploratory light policy gives one unit of prior weight to G alone. Its SL main effects are +0.003, +0.015 and +0.001 pp, with all three intervals crossing zero. Its five-radius win frequencies are 45.5%, 34.0% and 69.7% under separate reallocation. See [light controls](light.csv), [contrasts](light_contrasts.csv) and [resampling](light_validation.json). This change does not establish a general SL gain.

## Reproduction

Run `bash reproduce.sh` from this folder. It uses the adjacent [counterfactual replay caches](../evidential_control/replay_control.py), the existing private archives and the offline Python environment. It checks the development lock and compares regenerated CSVs, JSON and decompressed decision logs in a temporary directory. No GPU or network access is needed. The caches include ground truth for retrospective scoring. [Validation](validate.py) removes labels, hides unpurchased responses, perturbs unused eligibility and independently replays the scalar dispatcher for Selected and Hybrid on every row.

A useful next trial would freeze the hybrid, the version without conflict discount, the previous rule and V3 on new photographers. Log the actual time of every call and whether the answer changes the final coordinate. Estimate the chance of a correctable error separately from the chance of observing disagreement.

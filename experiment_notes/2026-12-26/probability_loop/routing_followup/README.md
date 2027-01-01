# Routing and correlated evidence, 27 December 2026

[Accuracy, fixes, breaks and branch counts](summary.csv) · [Inference](dispatch.py) · [Independent check](validation.json) · [Parent experiments](../README.md)

## Result and scope

With the archived 7B and 32B outputs, a deterministic staged policy exceeds V3 at all 15 dataset–radius pairs. This is a retrospective result. The 90% hierarchy budget was chosen after seeing the budget curves. The supported-street option was one of two alternatives in a later [comparison](staged_lock.json). These datasets have informed method design. A new photographer-disjoint evaluation is required to establish generalisation.

One location serves all five thresholds. The entries below are net hits against V3. The last column is the difference of the mean of the five accuracies in percentage points, with the paired 95% photographer bootstrap interval. Each bootstrap resamples whole photographers 5,000 times, holding decisions fixed. It cannot account for choosing this rule among alternatives.

| Archive | 1 km | 25 km | 200 km | 750 km | 2,500 km | Mean pp (95% interval) |
|---|---:|---:|---:|---:|---:|---:|
| Im2GPS3K, 2,997 | +5 | +4 | +14 | +4 | +2 | +0.194 (−0.083, 0.463) |
| YFCC4k, 4,536 | +6 | +4 | +6 | +22 | +6 | +0.194 (−0.027, 0.402) |
| YFCC26k, 21,423 | +14 | +29 | +37 | +79 | +8 | +0.156 (0.061, 0.255) |

The two smaller archives have intervals spanning zero. Even on YFCC26k, individual radii include uncertainty around zero. The smallest lead is two hits. After excluding 168 placeholder images on YFCC4k the changes are +6, +4, +6, +23 and +7. After excluding photographers shared with either smaller archive, 16,117 YFCC26k rows remain, with +8, +18, +18, +59 and +4. The filtered analyses preserve the original decisions and allocation.

## How to run the candidate

[dispatch.py](dispatch.py) implements `supported_90_fixed` on a batch of predictions. It has no ground-truth, image-ID or future-answer argument in the decision function. The caller passes a callable that retrieves a branch only if requested. No fitting is performed. The caller still needs the 7B and 32B backends and geocoder. Existing GPU jobs and the main pipeline are unchanged.

1. For each image obtain a greedy 7B location, five sampled direct coordinates and one greedy geocode G. Use the medoid of the six coordinates as A. Rank by ascending mean distance to A, clipping invalid distances to 20,040 km. Allocate the hierarchical 7B procedure V to the closest 90% of images in the batch. A stable hash breaks ties. The motivation is that local refinement can recover a street when the region is already plausible.
2. Keep the same name-sampling eligibility as V3 at A. For a valid anchor and G, the extra five names N can only change V3 when A is more than 1,250 km from G. A small boundary tolerance is included. Missing-anchor fallbacks are handled explicitly. If a later anchor changes, this variant does not reopen N.
3. Before acquiring X, the direct 32B point, check whether consensus or proximity to V already resolves the original decision. A street-level V within 500 km of A and within 100 km of a city G or of at least two direct samples can also make X unnecessary when G lies within 1,000 km of A. The code includes a conservative geometric bound for another subset. Only the bound is an exact certificate for the expanded anchor. The broader early commitment is a policy choice.
4. Compute the medoid of the six coordinates plus any available X and V. Move to it only if it differs from A by more than 25 km and lies within 750 km of X. Apply local refinements, the distant agreement rule and the country-to-local redirection from the earlier exploratory variant.

| Variable cost | V3 evaluated on demand | Staged policy | Saved |
|---|---:|---:|---:|
| V, hierarchy executions | 28,956 | 26,060 | 2,896 (10.00%) |
| X, 32B direct predictions | 18,438 | 18,223 | 215 (1.17%) |
| N, five-name blocks | 6,699 | 6,699 | 0 |

Both methods pay for all six direct coordinates and G. The reference evaluates V first, then omits N and X only if V3's output cannot depend on them, verified by masking their outputs. Other possible schedules may yield different costs. Prior savings from stopping direct sampling early are excluded. This ranking needs the full six-point spread. Hierarchy executions may involve different numbers of internal calls. Timing, batching, memory and throughput require a live benchmark.

### What drove the gain

- The [initial test](hierarchy.csv) used 7B only. The specified 25/200 km score at a 50% budget changed the mean against random by −0.113, −0.024 and +0.119 pp. The alternative mean distance to the medoid was more consistent, with +0.220, +0.324 and +0.210 pp. That choice was exploratory.
- With X and N held available in [V3](joint.csv), assigning V to the tighter half beat an equal-count uniform choice by +0.190, +0.317 and +0.156 pp. At 1 km alone the gains were +0.951, +0.937 and +0.700 pp. Relative to using V everywhere, the five-radius mean still fell by 0.133, 0.146 and 0.084 pp.
- The [first 90% rule](lazy.json) saved V executions but needed 3,078 more X calls than the on-demand reference. In the [staged comparison](staged.csv), the prespecified primary variant `v3_90_fixed` needed 130 more X calls overall. The supported-street variant above eliminated the excess. Full hierarchy with supported streets also wins all 15 comparisons, scoring +0.254, +0.256 and +0.140 pp. Most of the accuracy gain is attributable to changes in the final rule. The 90% allocation trades a small part of this gain for fewer hierarchy executions.
- Relative to allocating the same number of V executions uniformly, the staged rule gained +0.019, +0.042 and +0.060 pp. These are exact random expectations over V assignments, with X subsequently determined by the policy. X counts therefore differ.

### Generalisation and validation

The [independent scalar replay](verify.py) computed both hierarchy choices for each image, using callbacks that expose only requested outputs. All 57,912 cases matched the vectorised replay in coordinates, branch choices and hit vectors. [summarize.py](summarize.py) also checks the aggregate tables against the exported per-image records.

A single deployment cutoff fixed at the Im2GPS3K 90th percentile (6,807.88 km mean spread) kept all 15 differences positive. It allocated V to 3,600 YFCC4k and 16,486 YFCC26k images, increasing X counts by 42 and 164 over the respective V3 references. A fixed cutoff trades compute differently from a batch quota. In 100 seeded random permutations of batches of 100, allocating V to 90% within each batch won all five radii in 94, 99 and 100 permutations. This tests batch sensitivity using the same images.

## Sequential belief updates

The [correlation experiment](correlated.py) changes the two-source planner from the [previous loop](../sequential.py). For each source a, hidden location h and categorical observation o, use the Dirichlet posterior predictive

\[
P_t(o\mid h,a)=\frac{\alpha P_0(o\mid h,a)+n_{a,o}}{\alpha+n_a}.
\]

The counts concern previously revealed observations from that source. This reduces the weight of repeats. The primary concentration is one. An exploratory additional test treats a name more than 200 km from all hypotheses, or a direct draw more than 750 km away, as an abstention. The observation model uses assumed spatial kernels. It does not supply missing visual ratings from the original pipeline.

On YFCC4k, 3,987 of the independent planner's 11,751 name draws exceeded 200 km from every hypothesis. Another diagnostic counted 2,039 repeated mappings to a previously observed hypothesis. The two sets overlap. Conditioning on these events is descriptive. It cannot by itself identify why a decision failed.

| Change in mean pp | Im2GPS3K | YFCC4k | YFCC26k |
|---|---:|---:|---:|
| Dirichlet vs independent | −0.194 | +0.772 | −0.048 |
| Dirichlet + distance rejection vs independent | +0.080 | +0.970 | +0.068 |
| Same combined rule vs four uniform choices | +0.021 | −0.336 | −0.040 |
| Same combined rule vs three coordinates and one name | +0.060 | −0.613 | −0.052 |

On YFCC4k, replaying the old actions with just the revised belief update recovers 0.886 pp of the 0.970 pp. Replanning adds 0.084 pp. The remaining gap to simple controls argues for testing observation quality before adding more planning steps. The YFCC26k improvement also hides a loss of 217 hits at 2,500 km. See [policy contrasts](correlated.csv) and [diagnostics](correlated.json). The staged rule above uses a separate deterministic policy and does not depend on these planner results.

## Reproduction

Run `bash reproduce.sh new_routing_replay` here with the [parent inputs and offline environment](../README.md#reproduction) available. The [script](reproduce.sh) writes to a new sibling directory, then compares results. The saved code locks document the order of the exploratory rounds. The first independent replay reference check expected per-image records for fixed policies that were stored only in aggregate. The corrected check uses the archived five accuracies for those controls and retains per-image checks for the prior and original adaptive policy.

No training, fresh GPU inference or additional Qwen3 data enter these experiments. Qwen3-based V4 and V4-Lite remain separate endpoints.


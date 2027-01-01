# Training-free geolocation experiments, 26–27 December 2026

**Primary question.** Can a frozen 7B model improve on its own direct prediction at every radius, without an additional model or a supervised router? The answer is yes for the observed point estimates on all three archives. Whether the effect at every radius generalises remains open. The additional image prompts and geocoding are real costs. No comparison here establishes equal GPU time.

[Main table](all_methods.csv) · [Paired contrasts](paired.csv) · [Exact stopping counts](early_stop.csv) · [Inference functions](predict.py) · [Reproduction](reproduce.sh)

## What transfers

Each image receives one coordinate. Percentages use inclusive great-circle radii and retain invalid final predictions as misses. The baseline uses Qwen2.5-VL-7B. V3 combines 7B with a direct 32B prediction.

| Dataset | Method | 1 km | 25 km | 200 km | 750 km | 2,500 km |
|---|---|---:|---:|---:|---:|---:|
| Im2GPS3K | Direct 7B | 4.70 | 31.00 | 49.78 | 68.40 | 81.08 |
| 2,997 | V3 | 11.48 | 36.30 | 51.05 | 69.54 | 82.82 |
| | **7B only** | **11.85** | **36.50** | **51.35** | **69.74** | **83.18** |
| | 7B + 8B | 11.88 | 36.70 | 51.82 | 70.47 | 83.32 |
| | Mixed, all models | 11.81 | 36.97 | 52.49 | 70.74 | 83.82 |
| YFCC4k | Direct 7B | 2.01 | 14.64 | 28.17 | 47.35 | 64.20 |
| 4,536 | V3 | 6.06 | 18.78 | 31.13 | 50.07 | 68.21 |
| | **7B only** | **6.24** | **19.11** | **31.15** | **51.39** | **68.72** |
| | 7B + 8B | 6.35 | 19.40 | 32.36 | 52.56 | 69.89 |
| | Mixed, all models | 6.37 | 19.53 | 33.13 | 53.20 | 70.33 |
| YFCC26k | Direct 7B | 2.74 | 18.07 | 34.20 | 52.64 | 67.55 |
| 21,423 | V3 | 7.02 | 21.39 | 34.89 | 54.35 | 71.56 |
| | **7B only** | **6.95** | **21.29** | **34.60** | **54.83** | **71.34** |

**7B only** is `solo7`. All prediction paths use archived outputs. Development labels informed method selection. No model parameters were trained. All three datasets had been inspected before this project iteration. Im2GPS3K was used for development, so its gains are in-sample. The Qwen3 results here use the existing five draws only on Im2GPS3K and YFCC4k. YFCC26k has no additional Qwen3 records in this snapshot.

### Mean change over five radii in percentage points

Parentheses give the paired 95% bootstrap interval for the mean. Columns below are three separate comparisons with the same final 7B-only policy.

| Dataset | vs direct 7B | vs V3 with 32B disabled | vs complete V3 |
|---|---:|---:|---:|
| Im2GPS3K | +3.530 (2.633, 4.481) | +0.587 (0.119, 1.044) | +0.287 (−0.121, 0.706) |
| YFCC4k | +4.048 (3.506, 4.634) | +0.463 (0.071, 0.870) | +0.472 (0.062, 0.887) |
| YFCC26k | +2.762 (2.461, 3.112) | +0.346 (0.199, 0.495) | −0.039 (−0.198, 0.120) |

Relative to direct 7B, the 200 km interval includes zero on both Im2GPS3K and YFCC26k. The 7B-only method loses 15, 21, 61 and 47 hits to V3 at four radii on YFCC26k, gaining 102 at 750 km. The earlier simpler 7B rule without name consensus (`single_no_M`) still beats our method by 0.163 pp on average on YFCC4k. Comparing only to a weak baseline would conceal that.

**7B + 8B** is `mixed_no32`. The two smaller models contribute six and five direct coordinates, respectively. Within-family averaging prevents sample count alone from determining the vote. The five-radius mean improves over V3 by +0.601 pp (0.113, 1.096) and +1.261 pp (0.783, 1.742) in dataset order. The latter remains +1.291 pp after removing placeholders, with all five differences positive. The simpler mixed medoid without 32B wins by 0.322 pp on YFCC4k but loses by 0.247 pp on Im2GPS3K. A matched-cost comparison is still needed.

**Mixed, all models** is `mixed_full`. Its five-radius gains over V3 are +0.928 pp on Im2GPS3K and +1.662 pp on YFCC4k. Relative to the existing mixed medoid and city-level rule the gains are +0.260 and +0.384 pp. This comparison uses 7B, Qwen3-VL-8B and 32B. It should not be used to claim that a single backbone generalises.

**Same V3 inputs** is `v3_inputs`. The locked comparison improves the mean by +0.234, +0.353 and +0.202 pp. It loses 13 and 57 hits at 2,500 km on the two YFCC datasets. The later guard below addresses this observed failure and remains exploratory.

## How the loop worked

1. **Direct utility.** Compare a distance medoid with minimum Bayes risk (MBR) choices using empirical hit mass or smooth distance kernels. A sharp five-radius utility improves some middle radii but can trade away fine or coarse hits. Reusing the same draws as hypotheses and votes creates dependence. An independent proposal and scoring split is a necessary future control.
2. **Evidence families.** Generate a candidate from the medoid and a challenger by maximising average regional support. For each family of direct, named or hierarchical outputs, compute signed support for the challenger minus the incumbent. Kernel values average \(1/(1+(d/r)^2)\) over 200, 750 and 2,500 km for regional support or all five radii for fine-scale support. Average within family, multiply by valid coverage and, in the SL-inspired variant, by \(\max(0.3,1-\mathrm{sd})\). Switch only above a signed score of 0.05. This is a geometric proxy for uncertainty. It does not reconstruct the original visual support ratings.
3. **Recurrent correction.** On Im2GPS3K, compare a regional challenger, a family-averaged candidate and a no-name-override candidate in a fixed order. The latter uses the archived 7B country posterior when both labels exist and differ. Finally allow a street result within 750 km if supported within 200 km by two direct 7B outputs or a city geocode. Pass the chosen coordinate to the next comparison. Reusing evidence does not create independent observations. This is a bounded sequence of decisions, with no accumulation of posterior odds across rounds. Four tracks were locked in [locked.json](locked.json) before this suite was scored on YFCC. The full mixed track stops after the first comparison.
4. **Post-hoc guard.** Following the YFCC coarse-scale regressions, limit the size of changes relative to the earlier exploratory `anchor_plusV_25_redirect` rule. The subsequent dev-selected multi-model guard still lost 7 and 5 hits at 2,500 km on the two YFCC splits. One retrospective alternative (`multi_previous_200`, [guarded_200](predict.py)) beats V3 at all fifteen combinations using 7B and 32B only. It accepts a competing anchor-based output if it lies within 200 km of the previous result. It was identified after comparing the results. It must not be presented as an independent replication.

| Exploratory guard vs V3, net hits | 1 | 25 | 200 | 750 | 2,500 | mean pp (95% interval) |
|---|---:|---:|---:|---:|---:|---:|
| Im2GPS3K | +5 | +6 | +13 | +7 | +4 | +0.234 (−0.058, 0.520) |
| YFCC4k | +7 | +8 | +11 | +25 | +9 | +0.265 (0.057, 0.467) |
| YFCC26k | +21 | +38 | +50 | +79 | +9 | +0.184 (0.092, 0.278) |

Its incremental net gains over the previous rule are [−1,+1,+1,−1,0], [0,0,0,−1,0] and [+3,+5,+7,0,0]. The older rule already won on all fifteen combinations. Prefer the simpler rule until a fresh comparison separates them.

## Data quality and uncertainty

[Archive audit](archive_groups.py) identified 168 byte-identical Flickr unavailable-image placeholders in the YFCC4k image directory. SHA-256 is `6f38049c08670c05cf14fc02d1fbcc84d80fc91f8178c86c7cecb588cc1b6f88`. On the 4,368 remaining images, the 7B-only result versus V3 becomes +8 / +15 / **0** / +53 / +11 hits. The mixed result stays positive at +14 / +35 / +91 / +141 / +97. The fingerprint targets only that one placeholder. Keeping all records in the primary table preserves the original denominator.

Photographer identifiers come from Im2GPS3K filename suffixes, YFCC4k metadata and YFCC26k photo URLs. There are 198, 3,481 and 10,925 groups. Excluding authors shared with Im2GPS3K leaves 21,313 YFCC26k images. Excluding authors shared with either smaller split leaves 16,117. The latter 7B-only mean gain over direct 7B is +2.577 pp and its mean change vs V3 is −0.115 pp. Such filtering cannot remove historical tuning on these benchmarks.

[Paired comparisons](paired.csv) use 5,000 draws of entire photographers with replacement. Each resample preserves paired decisions and recomputes the denominator. The max absolute deviation column gives an approximate common 95% half-width across five thresholds within one contrast. These intervals condition on fixed decisions and do not correct for searching many methods. The underlying audit JSON also retains unadjusted image-level exact tests for inspection.

## Sequential decisions with posterior feedback

[Sequential replay](sequential.py) treats hidden location as one of up to five initial proposals. The prior mixes equal weights with a point mass on the initial anchor, each at weight 0.5. At each step the agent chooses between another direct coordinate (three draws left) or another name geocode (five left). The observation is the closest proposal or abstention. Each conditional observation distribution gives abstention probability 0.15 and distributes the remaining mass in proportion to \(0.05+0.95/(1+(d/r)^2)\) with \(r=750\) or \(200\) km respectively. These are assumptions. Coordinates outside the initial set cannot become final outputs here.

For a proposed point \(p\) and hidden hypothesis \(h\), define \(U(p,h)\) as the fraction of the five radii within which they agree. With belief \(b\) and observation likelihood \(L_a\), the one-step improvement is

\[
\mathrm{VOI}(a)=\sum_o\max_p\sum_h b(h)L_a(o\mid h)U(p,h)
-\max_p\sum_h b(h)U(p,h).
\]

Reveal one chosen observation and update \(b'(h)\propto b(h)L_a(o\mid h)\). Replan after every observation. Four-action comparisons hold the number of draws fixed. The [exact random control](sequential_controls.py) averages over all fair choices, exhausting the direct branch after three. Weights on 0, 1, 2 and 3 direct draws are 1, 4, 6 and 5 out of 16. The same-mix control randomly reassigns the observed action counts across images in expectation. Name and coordinate draws may cost different amounts.

| Dataset | VOI vs entropy, pp | VOI vs random, pp | VOI vs same mix, pp | VOI vs fixed 2+2, pp | STOP draws of 8 | STOP vs all, pp |
|---|---:|---:|---:|---:|---:|---:|
| Im2GPS3K | +0.160 | +0.213 | +0.196 | +0.260 | 1.32 | −0.007 |
| YFCC4k | +0.300 | −0.755 | −0.478 | −0.780 | 2.28 | −0.088 |
| YFCC26k | +0.106 | −0.015 | +0.021 | −0.076 | 1.59 | −0.029 |

The STOP experiment uses a separate eight-draw cap and stops when the maximum expected gain is at most 0.003. All three paired intervals against using every draw contain zero. This does not establish equivalence. The [second pass](tempered.json) softens the likelihood in both the planner and the update. At exponent 0.25, the YFCC4k gap to random narrows to −0.012 pp. Downweighting repeated observations by \(1/(1+n_a)\) gives +0.004 pp there but still loses 0.114 pp at the same mix. There is no reliable routing advantage across datasets.

## What SL, DST and POMDP can explain

All original rows report the LLM policy. The archive has the final country distribution but lacks the ratings of the actions the planner could have taken. This limits causal attribution. The [module checks](module_checks.py) import the actual implementation and use synthetic observations. They are separate from the [coordinate evidence proxies](fusion.py).

- **Subjective Logic.** Compared with plain agreement on identical candidates, disagreement shrinkage changes mean accuracy by +0.067, −0.101 and +0.010 pp in dataset order. In [sl.py](../../../cvhci/geo_pipeline/modules/sl.py), directly parsed support bypasses sampling. Disabling SL also changes the sample count on the fallback path. The next controlled comparison should replay identical five-rating sets at uncertainty penalties zero and one and report the fraction bypassed. A formal SL opinion would separately represent positive evidence, negative evidence and uncommitted mass.
- **Dempster–Shafer theory.** A binary Yager combination changes accuracy by −0.027, −0.132 and +0.005 pp relative to the proxy above. In [dst.py](../../../cvhci/geo_pipeline/modules/dst.py), disagreement is one minus the modal fraction. With only two winning labels it cannot exceed 0.5, so a strict threshold of 0.5 never activates the fallback. Measure continuous conflict mass and remaining ignorance separately. A high-conflict observation may justify a different source of evidence even if it should have little influence on the point estimate.
- **POMDP.** In entropy mode [pomdp.py](../../../cvhci/geo_pipeline/modules/pomdp.py) clips each branch's entropy decrease before taking its expectation. On a two-state example the scores are 0.05378 and 0.05871 nats. Keeping signed changes gives 0.05378 and 0.05079 and reverses the action. Even with correct averaging, fitting likelihoods from three draws per state under an identical-noise null gives estimated information of 0.05289 nats on average. Selecting the best of six independent such actions gives 0.12931 despite zero true information. See [exact enumeration](module_checks.json). This diagnostic concerns the optional planner. It cannot explain archived LLM-policy gains.

**Next pilot.** Freeze an author-disjoint sample from an unseen source. Record shared outcomes for each visual question, such as left-hand traffic, right-hand traffic or unknown, before scoring any location. Obtain the expected distribution of those same outcomes per location, then independently read one outcome from the image. Keep the table, observation and timing for every action so the policies can be replayed fairly. Compare fixed allocation, random allocation, corrected entropy and expected geographic gain with identical action menus and actual GPU-time budgets. Include STOP with value zero and charge each other action its measured cost times a prespecified utility trade-off. Report oracle candidate coverage, errors outside the hypothesis set and accuracy conditional on coverage to separate proposal failures from ranking failures. Reserve the final sample until all choices are frozen.

## Stopping when the output is fixed

For the unmodified V3 rule, [certify.py](certify.py) skips 2,453 of 14,985 direct samples on Im2GPS3K (16.37%), 2,411 of 22,680 on YFCC4k (10.63%) and 13,137 of 107,115 on YFCC26k (12.26%). Across all 28,956 rows, 18,001 of 144,780 draws (12.43%) can be omitted. Every selected column matches the full replay. For the separate mixed medoid and city rule, Qwen3 savings are 42.10% and 26.46% on the smaller datasets. The other branches are assumed available. These counts cannot be added to savings from skipping those branches without a joint policy. A deployment needs a stable per-image sample stream and a scheduler that can cancel future draws. No GPU runtime reduction has been measured.

**Why the bound works.** Let \(n\) valid coordinates have been seen and at most \(m\) more remain. Let \(F\) be the total distance to all final valid points, \(z\) a final medoid, \(y\) any valid seen point, and \(d_{(i)}\) the sorted distances from \(y\) to seen points. For each of the nearest \(k\) points the difference in distance from \(z\) versus \(y\) is at least \(d(z,y)-2d_{(i)}\). For every other point it is at least \(-d(z,y)\). Since \(y\) is a feasible medoid,

\[
0\ge F(z)-F(y)\ge (2k-n-m)d(z,y)-2\sum_{i=1}^{k}d_{(i)}.
\]

Take the minimum upper bound on \(d(z,y)\) over positive denominators, or infinity if none exist. Intersect the resulting distance intervals around all seen points for each potential override. Stop only when the final rule forces a single output under every such interval. Otherwise request the next sample. The guarantee depends on the specified metric, medoid and order of overrides. It does not apply to the recurrent 7B policy or the V4 router.

An [initial assertion](cert_before_fix.txt) caught a far 32B override that could be superseded by a street prediction in the mixed rule. The revised certificate abstains in that case. The [first lock](lock_before_cert_fix.json) and [updated lock](locked.json) preserve the distinction. The prediction rules were unchanged. [Validation](validation.py) checks hidden future columns, removes labels and unused model inputs from candidates, verifies original scalar hit tests and exercises 59,940 synthetic comparisons. See [validation results](validation.json).

## Research basis

- [Shi et al., GeoBayes, AAAI 2026](https://doi.org/10.1609/aaai.v40i11.37855) motivates sequential geographic belief updates. Its full system also includes retrieval. These results concern a different inference pipeline.
- [Eikema and Aziz, EMNLP 2022](https://aclanthology.org/2022.emnlp-main.754/) motivate separating candidate generation from expected utility estimation in minimum Bayes risk decoding. We adapt the idea to geographic errors.
- [Yager, 1987](https://doi.org/10.1016/0020-0255(87)90007-7) motivates transferring conflict to ignorance. Repeated samples from one model need a dependence control.
- [Golovin, Krause and Ray, 2010](https://arxiv.org/abs/1010.3091), [Javdani et al., 2014](https://proceedings.mlr.press/v33/javdani14.html) and [Chen et al., 2017](https://proceedings.mlr.press/v54/chen17b.html) motivate decision-relevant tests under noisy or correlated observations. A greedy, one-step VOI policy has no general optimality guarantee here.
- [Aggarwal et al., 2023](https://arxiv.org/abs/2305.11860) study adaptive stopping for sampled answers. Here the stopping condition follows from geographic distance bounds and a particular downstream decision rule.

## Reproduction

Run `bash reproduce.sh new_replay` from this directory, choosing a new sibling directory name each time. The [script](reproduce.sh) uses the offline Python 3.10 uv cache, [the previous replay code](../offline_v4/replay.py), repository metadata and four private archives in `$GEO_ARCHIVE` (default `/private/tmp/geo_research_dec26`). Keep these inputs private. The temporary cache can be cleared by the OS. The evaluation tables and per-image hit files remain available without this cache.

| Compressed input | Extractor run in the server experiments directory |
|---|---|
| `replay.json.gz` | [extract.py](../offline_v4/extract.py) |
| `extra_t0.gz` | [extract_t0.py](../offline_v4/extract_t0.py) |
| `hypotheses.gz` | [archive_signals.py](archive_signals.py) |
| `author.gz` | [archive_groups.py](archive_groups.py) |

Each extractor emits gzip bytes to standard output. The original hashes are in the lock file. Regenerating a gzip stream can change the container timestamp. Verify source hashes and row alignment before using another snapshot. The script writes its lock in the new directory, then compares the three result CSVs with the originals. A second full local run reproduced all three byte for byte and all six decompressed per-image files exactly. Each five-digit hit string follows increasing radius. Aliases in the main table reuse existing decisions and do not count as separate evidence.

### Pending YFCC26k comparison

The original V4 and V4-Lite job has its own [collector](../yfcc26k_v4/collect.py) and [plan](../yfcc26k_v4/plan.json). Those variants use fitted routers, so the two training-free mixed rules need a separate comparison. When authenticated access is available, first collect the job's final results. Then run [archive_draws.py](archive_draws.py) in its completed server directory and save the compressed output privately. This read-only extractor exports only hashed keys, the five coordinate draws and provenance hashes. Run [transfer.py](transfer.py) with that archive path in the reproduction environment. It checks all 21,423 keys, protocol identifiers, row counts, original V3 predictions and both mixed rules before writing `yfcc26k_transfer.json`. It never uses the additional greedy Qwen3 draw.

The command `transfer.py --test` reproduces the smaller datasets after discarding all Qwen3 fields except the five coordinate pairs and checks isolation of the 32B column. Both passed. A temporary synthetic fixture exercised the extraction and join code. It supplies no accuracy evidence. The 26k Qwen3 results remain unknown until the real archive is collected.

## Follow-up and completion scoring

The [routing follow-up](routing_followup/README.md) evaluates a staged rule with fewer hierarchy executions, checks two-source Dirichlet updates and records the full branch counts. See [summary.csv](routing_followup/summary.csv) for the selected exploratory result. A separate clean replay reproduced all five follow-up CSV tables and the validation JSON exactly.

The CPU evaluator in [completion](completion/check_mixed.py) was generated from the same functions by [make_remote_check.py](make_remote_check.py). On the two smaller archives it reproduces the accuracy, paired fixes, breaks and net hits for both mixed rules. It is installed in the separate server directory `yfcc26k_mixed_20261227`. [after_job.sh](completion/after_job.sh) waits on the original writer's file lock, verifies successful completion of the 21,423-row run, then evaluates both mixed rules without a GPU. It writes `mixed.json` there and leaves the original job untouched.

[collect_all.py](completion/collect_all.py) makes one blocking read of the completion lock. It verifies input plan, protocol, evaluation code, sample counts, V3 reference and per-radius hit arithmetic. On success it writes `completion/mixed_remote.json` and the original V4 job's `results.json` and `results.csv` in the sibling `yfcc26k_v4` directory. If the SSH connection drops, the server evaluation remains independent and this collector can be run again. The local `transfer.py` path above is optional for additional photographer-level analysis.


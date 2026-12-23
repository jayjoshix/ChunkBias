# Who Taught the Robot? Hidden Sampling Bias in Human Intervention Data

*Jay Joshi · [ChunkBias](../README.md)*

Across 5,829 corrections of at least 20 actions, the last ten actions received 7.86 times as many target appearances as the first ten under human-start masking at horizon 100. [Why the direction follows from the sampler and the magnitude depends on the data](#within-a-correction).

**A human starting frame does not guarantee human action targets.** In one explicit sampling experiment on BodenAI's RW-RL-HIL-Dataset, the answer depends on what gets counted. At 100 actions, **50.54% of windows** have a policy majority. Weighting every valid action occurrence equally gives **47.09% policy** and **52.91% human**. The same policy can supply a narrow majority in many windows and almost nothing in others.

Masking removes direct policy targets in this experiment. Does it preserve the human behavior distribution? **A human action in a long correction appears 2.06 times as often as one in a short correction.** The resulting task mix depends on the horizon and the weight assigned to each occurrence. Here bias means a departure from an explicit reference distribution. Whether that departure helps a robot remains unknown.

[Interactive offline report](training-exposure.html) · [350 exposure rows](training-exposure.csv) · [693 distribution rows](exposure-bias.csv) · [Reproduce](#reproduce)

![Action horizon, majority frequency, strict frame retention and a recorded hand-back](training-exposure.svg)

## Observed annotations

The [BodenAI release](https://huggingface.co/datasets/BodenAI/RW-RL-HIL-Dataset/tree/9290f5a96dc91ea58256e81d9ce2dd9621890b51) at `9290f5a96dc91ea58256e81d9ce2dd9621890b51` contains nine task folders. We retrieved each original `meta/episodes.jsonl` independently, 1,102,584 bytes in total. The [reproducer](../examples/reproduce_exposure.py) records folder names and SHA-256 digests. No full-corpus video or action tensors were downloaded.

The summaries enumerate **3,347 episodes, 4,440,155 frames and 6,408 human runs**. There are 506,832 annotated human frames (11.4147%). Assuming the published ranges are complete leaves 3,933,323 policy and zero unknown frames. Completeness is an interpretation of these annotations. The summaries alone cannot audit a physical hand-off. Human run length in frames has mean 79.09, minimum 1, p10 20, median 65, p90 156, p95 192, p99 270 and maximum 708. Of 114 runs ending at the final frame, 112 occur in the tabletop task.

For each task we checked episode numbering, bounds, lengths, intervention counts, frame sums, presence flags and summary segment numbering. The [release card](https://huggingface.co/datasets/BodenAI/RW-RL-HIL-Dataset/blob/9290f5a96dc91ea58256e81d9ce2dd9621890b51/README.md) uses **inclusive** ends. We converted [a,b] to [a,b+1) before counting. The task names match the pinned directory listing. No adjacent pairs occurred. ChunkBias accepts adjacent annotations, checks their declared count before merging, and treats continuous human control as one run.

The summary's contiguous `segment_index` and the recorded Parquet `intervention_segment_index` are separate fields. The publisher reports 4,567 rows differing in numbering across the release. We checked only the local [22 distinct BodenAI Parquet episodes](dataset-investigation.md), where all 25,696 flags agreed with the ranges and 1,020 source IDs differed. Those samples deliberately include short gaps. In tissue-box episode 28, the first three human ranges are [79,80), [81,98), [251,317). Frames 79, 80 and 81 carry source IDs 0, −1 and 0. The 100 targets starting at 79 include **18 human and 82 policy**. A human mask selects 79 and 81–97. Stopping at hand-back selects only 79. The extracted first clip ends after frame 80, so that same start now has one human, one policy and 98 padded positions.

Credit goes to BodenAI, *RW-RL-HIL-Dataset* (2026), and Boden Intelligence, Junpu Innovation Center and MINT Lab at Shanghai Jiao Tong University, [*RW-RL Dataset*](https://huggingface.co/datasets/MINT-SJTU/RW-RL-Dataset) (2026). The subset is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These derived counts and graphics convert inclusive annotations, reconstruct control labels and simulate forward windows. Retain attribution, the license link and a description of changes with reused material. The data terms are separate from any license for project code.

## Sampling experiment

For each eligible row t of an episode with n rows, request K positions at offsets 0 through K−1. The default `clip` mode counts [t, min(n,t+K)) and reports missing slots as padding. `drop` removes incomplete starts before sampling. Both exclude padding from supervision. Authority is the label on the action's own row. We assume one occurrence of each selected start and unit weight per active position.

| Strategy | Start selection | Supervised positions |
|---|---|---|
| `all` | Every eligible row | All valid, including unknown |
| `human` (default) | Human anchors | All valid, including later policy, unknown and further interventions |
| `strict` | Only complete uninterrupted K-human chunks | All K |
| `masked` | Same as human | Every valid human action, including later interventions |
| `stop` | Same as human | Initial uninterrupted human prefix only |

`stop` implements the cutoff as a target mask. The requested context, raw target counts and padding therefore stay comparable with `human` and `masked`. An unknown is never relabeled. A clock break separates runs and interrupts `stop` and `strict`. Other modes follow physical row offsets like the map-style reader. A gap does not invent a missing action. All modes respect observable episode ends, including shorter exported clips. No strategy changes an existing loader or loss.

### Metric definitions

* Raw frame share uses observable human rows / all observed rows. Episode and frame counts on exports include repeated views. Distinct counts use original coordinates when available. A run is a maximal observed human interval in one source episode, split by missing coordinates, clock breaks or other authority. Duration distributions are in frames. A task denotes a dataset, revision and task folder. A single LeRobot root is one group even if it has several task descriptions.
* `windows` counts eligible starts. `human_start_share` divides human starts by windows. Requested positions equal K × windows. Human, policy and unknown targets sum to valid positions. Valid plus padding equals requested. Exposure for a label divides its pre-mask targets by valid positions. Supervision divides its active occurrences by all active occurrences. `masked_valid` counts valid targets removed. Empty ratios and quantiles are null in JSON, blank in CSV and a dash in text.
* A fully human window has only human **valid** positions and can be short. Mixed means at least two distinct labels, including unknown. Strict human and policy majorities each require more than half of all valid slots. A tie is an equal positive human and policy count. Unknown windows can overlap these categories or have no classified majority or tie. Window shares divide by sampled windows. `full_*` restricts the corresponding counts to K valid actions. Under `all`, `full_starts` includes any authority.
* A retained frame has at least one active occurrence. A retained run has any such human frame. Exclusions are complements against unique observed human frames and source runs. `strict_chunks` counts complete, uninterrupted human windows independent of the selected strategy. In an uncut run of length L there are max(0,L−K+1) such starts. The `short_*` counts cover runs with L < K and all their distinct frames. Fragmented exports can lose additional strict targets. Inspect the actual `strict` row.
* Each `x_vs_y_difference` is x−y in fractions and each `x_vs_y_ratio` is x/y. Zero divisors are undefined. For human starts at K=100 the human share moves from 11.4147% raw to 100% at starts (8.761×) to 52.9147% of valid targets (4.636× raw, +41.50 percentage points, 0.529× starts). These are descriptive comparisons.

## Results across horizons

Every row uses 506,832 human starts across all nine tasks. Percentages in the first and third numeric columns divide by those starts. The middle percentage divides by all valid targets, including repeat appearances. Strict coverage uses distinct retained human frames / 506,832. Counts are pooled before taking ratios.

| K | Mixed | Policy targets | Policy majority | Short runs lost | Human frames lost | Strict coverage | Mean reuse | Effective actions |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0% | 0% | 0% | 0 | 0 | 100% | 1.00 | 506,832 |
| 8 | 8.7% | 4.3% | 3.7% | 59 | 300 | 99.94% | 7.36 | 523,624 |
| 16 | 18.3% | 9.2% | 8.7% | 309 | 2,962 | 99.42% | 13.47 | 541,872 |
| 32 | 35.8% | 18.6% | 18.2% | 1,240 | 24,652 | 95.14% | 23.06 | 580,991 |
| 64 | 61.8% | 34.3% | 35.4% | 3,102 | 111,965 | 77.91% | 35.95 | 667,905 |
| 100 | 78.6% | 47.1% | 50.5% | 4,608 | 231,171 | 54.39% | 45.56 | 772,355 |
| 128 | 85.9% | 54.1% | 59.0% | 5,310 | 310,347 | 38.77% | 51.12 | 853,630 |

At **K=100**, 398,122 windows mix authority and 108,710 contain only human labels among available positions. There are 256,178 policy majorities, 246,241 human majorities and 4,413 ties. Of 50,683,200 requested positions, 26,470,975 are human, 23,554,788 policy and 657,437 padding. Restricting to the **490,125 full windows** leaves 392,664 mixed and **250,802 policy majorities (51.17%)**, with 25,821,406 human and 23,191,094 policy targets. Episode-end clipping alone cannot explain the majority result.

### Task variation at K=100

Human starts equal the frame counts in the human column. The majority percentage divides by those starts within the task. Policy share uses that task's valid targets. Strict coverage uses its observed human frames.

| Task | Episodes | Frames | Human | Runs | Policy majority | Policy share | Strict coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean tabletop | 384 | 551,566 | 99,328 | 628 | 24.98% | 26.50% | 91.44% |
| Fold clothes | 321 | 552,574 | 55,015 | 515 | 44.46% | 42.82% | 68.39% |
| Hang clothes | 291 | 567,146 | 83,586 | 1,515 | 67.91% | 60.03% | 24.52% |
| Fit spray nozzle | 424 | 573,993 | 56,274 | 915 | 66.66% | 58.63% | 26.40% |
| Line trash can | 461 | 553,296 | 85,264 | 701 | 37.81% | 37.44% | 76.29% |
| Plug in charger | 275 | 222,848 | 32,826 | 422 | 49.44% | 48.07% | 64.83% |
| Pour water | 177 | 543,730 | 43,309 | 597 | 60.34% | 54.33% | 34.62% |
| Replace tissues | 509 | 325,038 | 28,327 | 525 | 70.75% | 61.97% | 22.88% |
| Scoop litter | 505 | 549,964 | 22,903 | 590 | 78.56% | 68.77% | 17.67% |

Only five of nine tasks have more policy-majority windows than half of their human starts. The pooled headline is sensitive to this task mixture. The [CSV](training-exposure.csv) includes exact folder names and the numerators at every horizon.

### Strategy comparison at K=100

| Strategy | Windows | Supervised | Human / policy | Runs kept | Human frames kept | Unique actions | Reuse | Effective actions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 4,440,155 | 427,447,850 | 11.80% / 88.20% | 6,408 | 506,832 | 4,440,155 | 96.27 | 4,330,994 |
| Human | 506,832 | 50,025,763 | 52.91% / 47.09% | 6,408 | 506,832 | 1,097,958 | 45.56 | 772,355 |
| Strict | 97,461 | 9,746,100 | 100% / 0% | 1,800 | 275,661 | 275,661 | 35.36 | 168,810 |
| Masked | 506,832 | 26,470,975 | 100% / 0% | 6,408 | 506,832 | 506,832 | 52.23 | 360,184 |
| Stop | 506,832 | 25,974,752 | 100% / 0% | 6,408 | 506,832 | 506,832 | 51.25 | 353,088 |

All starts include autonomous behavior and give relatively uniform reuse. Strict filtering trades coverage for complete corrections and retains only 28.09% of runs. Both masked strategies keep every human action at least once with clipped windows. Counting later interventions adds **496,223 human occurrences without adding one distinct human action**. Choose according to the intended supervision and whether a later correction belongs in the current sequence.

## Source-action concentration

An action's identity is (dataset, revision, task folder, original episode, original frame). Equal vectors at different coordinates remain distinct. Overlapping cuts may repeat a source frame, as with tissue frame 80. The sidecars let us merge those occurrences while keeping output windows separate. With only a plain dataset, analysis is confined to observable rows. Unrecorded upstream duplication, recordings repeated across revisions and unobserved frames cannot be inferred.

Let cᵢ count supervised occurrences of action i, C = Σ cᵢ and wᵢ = cᵢ / C. Among positive counts, mean reuse is C / number of exposed actions. Quantiles interpolate adjacent ranks at (N−1)p. Top p uses the largest ceil(pN) counts divided in sum by C. Herfindahl concentration is Σ wᵢ². Its inverse, **N_eff = C² / Σ cᵢ²**, is the number of uniformly weighted actions with the same concentration. Recompute after summing counts by episode or task. Run-level concentration includes only supervised human targets, grouped by maximal run.

For human starts at K=100, 1,097,958 different actions appear. Reuse has median 41, p90 96, p95 100, p99 100 and maximum 100. The heaviest 1%, 5% and 10% carry 2.195%, 10.974% and 21.893% of occurrences. HHI is 0.000001294741, giving 772,355 effective actions. Corresponding effective counts are 2,642.51 human runs, 1,982.52 episodes and 7.48 tasks. The interactive curve ranks the most reused actions first.

Unique observations at the anchors, unique supervised actions and occurrence-weighted counts answer different questions. For example, 506,832 anchors expose 591,126 distinct policy actions plus the human ones. Overlapping windows are statistically dependent. Neither unique counts nor inverse concentration measure independent information, semantic diversity or neural-network influence.

## Which distribution does masking produce?

Even with perfect human coverage, an action near the beginning of an isolated correction has fewer opportunities to appear in a chunk. In a continuous human run, the first action occurs once and the j-th action occurs min(j,K) times under stopping. With masking, human starts in earlier runs may reach it too. For example, in H P H H H at K=3 the four human actions occur 1, 2, 2 and 3 times with masking. The first window contributes one action to the one-frame run and one to the three-frame run. Stopping gives 1, 1, 2 and 3. We assign **every target to its own run**.

### Task shares

The unit of analysis here is a human action. Normalize each column by its own total **human** mass, retaining all nine source folders in every column. In particular the human portion of unmasked human starts is identical to masked counts. The earlier all-authority table separately counts autonomous targets. For the original column, each distinct human frame counts once. For the next three, each active human occurrence counts once. Equal action splits each action's original mass across all of its masked occurrences.

![Task shares before and after filtering and equal action weighting](task-mix.svg)

| Task at K=100 | Original | Masked | Strict | Stop | Equal action |
|---|---:|---:|---:|---:|---:|
| Clean tabletop | 19.60% | 26.03% | 40.68% | 26.45% | 19.60% |
| Line trash can | 16.82% | 20.12% | 24.38% | 20.13% | 16.82% |
| Hang clothes | 16.49% | 12.61% | 6.30% | 12.07% | 16.49% |
| Fit spray nozzle | 11.10% | 8.78% | 3.87% | 8.62% | 11.10% |
| Fold clothes | 10.85% | 11.87% | 12.30% | 12.04% | 10.85% |
| Pour water | 8.55% | 7.47% | 5.33% | 7.43% | 8.55% |
| Plug in charger | 6.48% | 6.44% | 4.87% | 6.56% | 6.48% |
| Replace tissues | 5.59% | 3.98% | 1.17% | 4.01% | 5.59% |
| Scoop litter | 4.52% | 2.70% | 1.11% | 2.68% | 4.52% |

Clean tabletop and Line trash can together supply **36.42%** of human source frames, **46.15%** of masked occurrences and **65.06%** of strict targets. Their strict windows supply 6,340,800 of 9,746,100 positions. Clean tabletop alone moves by +21.08 percentage points under strict selection, a 2.08× amplification. Its long corrections give it many more full starts per original action than a task dominated by short runs.

For original shares P and resulting shares Q, signed shift in percentage points is 100(Q−P) and amplification is Q/P. The latter is undefined for P=0. An eliminated task with P>0 has Q=0 when other tasks remain. If either total is zero the comparison is undefined. The [comparison code](../src/chunkbias/bias.py) uses the same ordered groups in both distributions.

* Total variation, TV = ½ Σ|P−Q|, is the fraction of probability mass that would need to move to match the other distribution.
* Jensen–Shannon divergence is ½ KL(P‖M) + ½ KL(Q‖M) for M=(P+Q)/2 and KL(P‖M)=Σ P log₂(P/M). Zero terms contribute zero. We report bits without taking a square root. Both TV and this divergence lie in [0,1].
* The unscaled Herfindahl index (HHI) is Σ Q². Its reciprocal gives the effective number of tasks or actions. It reaches the support size for uniform weights by the sum-of-squares inequality. A large effective count does not establish learning value.

| K=100, human mass | Task TV | JS bits | Task HHI | Effective tasks | Action TV |
|---|---:|---:|---:|---:|---:|
| Original | 0 | 0 | .13468 | 7.425 | 0 |
| Human starts, human portion / masked | .10745 | .01027 | .15798 | 6.330 | .27999 |
| Strict | .30081 | .08560 | .25098 | 3.984 | .55994 |
| Stop | .11436 | .01153 | .15916 | 6.283 | .29084 |
| Equal action / original task mix | 0 | 0 | .13468 | 7.425 | 0 |
| Equal run | .18499 | .03192 | .13252 | 7.546 | .27666 |
| Equal task | .19579 | .03936 | .11111 | 9.000 | .19579 |

Rounded zeros include floating-point residuals. The action comparison retains all original human coordinates, even when strict filtering assigns them zero. The [machine-readable table](exposure-bias.csv) contains all horizons, objectives and groups, including group counts and retention. Pooled statistics repeat across groups. Filter on `view`, `strategy`, `objective` and `horizon` before aggregating group fields.

### Correction length

![Masked share of short corrections compared with the original human frame share at each horizon](length-bias.svg)

The short group changes with K. Each row compares L<K with L≥K using the original observed human run length L. Means and medians use every original action in that group, including any zero counts after filtering. At K=1 no short group exists. The following numbers describe masking with clipped starts.

| K | Short runs | Short actions | Short occurrences | Mean short / long | Median short / long | Task TV |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 0 | — / 1.00 | — / 1 | 0 |
| 8 | 59 | 300 | 1,117 | 3.72 / 7.65 | 4 / 8 | .00850 |
| 16 | 309 | 2,962 | 17,490 | 5.90 / 14.55 | 6 / 16 | .01887 |
| 32 | 1,240 | 24,652 | 292,312 | 11.86 / 26.69 | 11 / 32 | .04089 |
| 64 | 3,102 | 111,965 | 2,490,784 | 22.25 / 47.24 | 20 / 60 | .08128 |
| 100 | 4,608 | 231,171 | 7,669,374 | 33.18 / 68.21 | 30 / 77 | .10745 |
| 128 | 5,310 | 310,347 | 12,779,097 | 41.18 / 83.58 | 37 / 91 | .11662 |

At K=100 the 1,800 long runs contribute 275,661 actions and 18,801,601 occurrences. The ratio of long to short means is **2.06×**. Short runs account for 45.61% of frames, 28.97% of masked targets, 28.18% under stopping and zero under strict selection. Equal run weighting sends them **71.91%** of total mass because 4,608 of 6,408 runs are short. These alternatives answer different questions. There is no evidence here that one is optimal.

## Within a correction

The length comparison leaves a question open. If two actions belong to the very same correction, does the sampler treat them alike?

I lined up the runs at the first human action, then again at the last. For the paired comparison I kept the 5,829 corrections with at least 20 actions. The first ten and last ten are disjoint even in a run of exactly 20. Each side contains 58,290 different source actions. The same runs appear at every horizon, and a filtered action contributes zero. Dividing the two totals gives the ratio of the means.

**With policy targets masked at K=100, an early action appears 8.45 times on average and a late action 66.42 times.** Across these matched groups that is a 7.86× difference. There are 5,766 runs with more appearances at the end and 63 ties. Those ties are informative. A short correction close to a preceding one can have a nearly full set of eligible starts from the beginning.

![Paired early and late target appearances and a takeover-aligned curve with its contributing run counts](event-exposure.svg)

| K | Masked first ten | Masked last ten | Last / first | Stop first ten | Stop last ten | Last / first |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 58,290 | 58,290 | 1.00× | 58,290 | 58,290 | 1.00× |
| 8 | 303,222 | 466,320 | 1.54× | 303,108 | 466,320 | 1.54× |
| 16 | 320,983 | 930,778 | 2.90× | 320,595 | 930,778 | 2.90× |
| 32 | 324,180 | 1,783,603 | 5.50× | 320,595 | 1,783,521 | 5.56× |
| 64 | 360,720 | 3,036,518 | 8.42× | 320,595 | 3,034,843 | 9.47× |
| 100 | 492,491 | 3,871,655 | 7.86× | 320,595 | 3,848,688 | 12.00× |
| 128 | 625,122 | 4,295,910 | 6.87× | 320,595 | 4,215,712 | 13.15× |

### Count backwards from one target

An action at frame t can be reached from at most K starting frames in one uncut episode. For human starts and a human target, write Hₛ = 1 for human control and 0 otherwise. With clipped starts including offset zero,

$$c_t = \sum_{s=\max(0,t-K+1)}^t H_s.$$

Within its own uninterrupted run of length L, action j (zero-based) can be reached from positions max(0,j−K+1) through j. This gives **min(j+1,K)** appearances from that run, exact under stopping. End clipping never removes an already observed target. At K=100 the first ten therefore get 1+2+…+10 = 55 appearances per run. The observed stop total is exactly 55 × 5,829.

There is also a useful check on the direction of the result. From one human target to the next in the same run, the masked count changes by 1−Hₜ₋ₖ₊₁, taking H outside the episode as zero. A new start enters and at most one old start drops out. **A decrease inside the run is impossible under these assumptions.** The direction follows from the sampler. What requires measurement is the size of the difference, how much it varies by task and where the earlier starts come from.

Requiring a full uninterrupted human chunk gives another control. Starts now end at L−K. The count is the size of the intersection of [0,L−K] with [j−K+1,j], inclusive, or zero when L<K. Reflecting j about the midpoint leaves that count unchanged. The paired ratio is 1 whenever the denominator is positive. At K=100 each side has just 94,383 appearances, with only 18,000 of 58,290 actions supported per side. A symmetric average can hide both a hollowed-out edge and an entire missing population.

### A takeover reached from 47 earlier starts

In [tabletop episode 7](https://huggingface.co/datasets/BodenAI/RW-RL-HIL-Dataset/blob/9290f5a96dc91ea58256e81d9ce2dd9621890b51/clean_stains_off_tabletop/meta/episodes.jsonl), the inclusive intervals are policy 0–644, human 645–840, policy 841–892, human 893–980, policy 981–1074 and human 1075–1275. The recording ends there. We have no evidence of a final hand-back.

Take frame 893. Start 793 ends at 892 and misses. Start 794 ends at 893 and includes it. Every human start from 794 through 840 reaches it, as does 893 itself. The 52 intervening policy frames stay in the clock even when masked. This gives **47 earlier contexts and one from the new run**. Stopping leaves just one. Strict K=100 leaves none because this correction lasts 88 frames. [Inspect the recorded coordinates](training-exposure.html#case) and move the target across the policy interval. This is a reconstruction from annotations alone.

Across the corpus, 20,457 masked windows span multiple human runs. At most three runs occur together. A window spanning three contributes to two later onsets, explaining the gap between the window count and **20,497 earlier-origin onset occurrences**. Exactly 40 windows reach three runs. A second hand-back can also occur without reaching a third takeover.

| K=100, masked | Numerator / denominator | Share |
|---|---:|---:|
| Runs with an earlier origin | 674 / 6,408 | 10.52% |
| Distinct human actions reached | 22,702 / 506,832 | 4.48% |
| All human target occurrences from earlier starts | 496,223 / 26,470,975 | 1.87% |
| Occurrences at offset zero from earlier starts | 20,497 / 26,905 | 76.18% |

The average of each run’s own earlier-occurrence fraction is 2.88%. At onset, 5,734 runs contribute exactly one appearance each. A small set of repeatedly reached onsets dominates the occurrence total. Whether those contexts belong together depends on what a sequence should teach.

Stopping removes 171,896 appearances from the first group but only 22,967 from the last. Their means become 5.50 and 66.03. This explains why stopping **increases** the ratio. It also helps explain why masking peaks at 64 among the tested horizons. By K=128, more late actions have exhausted the starts in their own run while longer windows can bridge more gaps before takeover.

### Holding the population still

The [event curves](training-exposure.html#eventCurves) expose a second selection effect. At takeover, the masked mean is 4.20 over 6,408 runs and the median is one. At offset 50, the mean is 51.42 over 4,002 runs. By offset 100 every remaining action appears 100 times, but only 1,772 runs remain. Holding those 1,772 runs fixed gives 3.91, 51.39 and 100.00 at the same offsets. Looking backwards, the last human action averages 63.95 appearances across 6,294 observed hand-backs and 99.66 across 114 episode endings. Of the latter, 112 are from a single task.

For relative position I divided j by L−1, excluding 17 singletons only from this view. In 20 equal bins the first and last bins average 6.60 and 80.48 appearances per action. Giving each contributing run one vote after averaging within a bin changes those means to 5.78 and 64.03. All 6,391 nonsingletons contribute to the outer bins. Interior bins can skip short runs. The fixed version keeps L≥20 throughout.

At K=100 the masked ratios for widths 1, 5, 10, 20 and 32 are **15.40, 10.65, 7.86, 5.53 and 4.41** respectively. Widening the groups moves them toward the middle and changes the qualifying population. For width ten the ratio is 7.73 across the 5,715 runs bounded on both sides by policy and 13.36 in the 1,246 episodes with one qualifying correction and no other runs. Task ratios range from 4.91 for hanging clothes to 14.46 for cleaning the tabletop. [Full counts and controls](events.md) describe this frozen dataset. Repeated uses of a frame cannot supply independent evidence of generalization.

### Equal mass, different contexts

Splitting an action’s desired mass equally across its occurrences restores a paired mass ratio of 1 under full support. For frame 893, the earlier starts still receive 47/48 of that action’s mass. With uniform source actions, the pooled earlier share at takeover falls from 76.18% to 9.84%, yet **across all positions it rises from 1.87% to 2.21%**. The change comes from how much each action contributes to the aggregate. The set of contexts is unchanged.

These calculations do not establish the value of an early or late target. No model was trained. A loss can assign different errors and gradients to different contexts of the same action. The next section specifies exactly which coefficients we can control.

## Allocating the same mass across repeated targets

Let cᵢ count supervised occurrences of a distinct human source action i across eligible clip-local windows, after padding and authority filtering. Assign desired normalized mass qᵢ on exposed actions, summing to one. Each occurrence gets **wᵢⱼ = qᵢ / cᵢ**. Summing over its cᵢ appearances returns qᵢ. In units of one per source action the weight is 1/cᵢ. The exported convention divides that by the exposed population for the equal-action objective. Inactive and padded slots receive zero.

| Objective | Allocation to exposed actions |
|---|---|
| `uniform-source-actions` | 1/N for N exposed actions |
| `preserve-task-distribution` | Within each supported task t, split its original human-frame share equally across its exposed actions |
| `uniform-interventions` | 1/R for each of R supported runs, divided equally among that run’s exposed actions |
| `uniform-tasks` | 1/T for each of T supported tasks, divided equally among that task’s exposed actions |

Only tasks with original human frames participate in these objectives. For complete coverage, task t has Nₜ original and exposed actions, so (Nₜ/N)/Nₜ = 1/N. The first two objectives then coincide. With partial coverage they can differ. For example, if one task loses half its frames but retains some, preserving task mix allocates its original share to those survivors. No weight can recover an absent action.

The engine reports the numbers of missing actions and runs, missing task indices, and `unreachable_mass` before renormalizing over supported groups. That mass is the fraction of missing actions for equal actions, fraction of completely absent runs for equal runs, original share of absent tasks for preservation, or fraction of absent human-bearing tasks for equal tasks. Thus zero unreachable **task** mass can coexist with missing actions. With no eligible targets the aggregate is zero, shares and concentration are undefined, and all originally requested mass is unreachable if an objective existed. With no original humans, unreachable mass itself is undefined.

### Concentration after reweighting

Rank by actual aggregate mass cᵢwᵢ. Top shares use the largest ceil(p × exposed human count) actions. Compare distances on the full original support. Each weighted masked row retains the same 506,832 actions and 26,470,975 raw occurrences. For the strict row 275,661 actions remain.

| K=100 | Top 1% | Top 5% | Top 10% | Action HHI × 10⁶ | Effective actions |
|---|---:|---:|---:|---:|---:|
| Original / equal action / preserved tasks | 1.00% | 5.00% | 10.00% | 1.97304 | 506,832 |
| Masked | 1.91% | 9.57% | 19.15% | 2.77636 | 360,184 |
| Strict | 2.83% | 14.14% | 26.73% | 5.92382 | 168,810 |
| Stop | 1.95% | 9.76% | 19.51% | 2.83216 | 353,088 |
| Equal intervention | 6.80% | 19.69% | 30.25% | 3.97312 | 251,692 |
| Equal task | 2.46% | 12.07% | 22.01% | 2.49660 | 400,545 |

Equalizing interventions **increases** action concentration here. Short runs divide their mass among fewer actions. Even under equal-action weighting individual occurrence weights range from 1.97304×10⁻⁸ to 1.97304×10⁻⁶. The median is 2.43585×10⁻⁸ and p95 is 8.96837×10⁻⁸. These quantiles count each positive occurrence, implemented with cumulative integer frequencies. The reference comparison checked original task shares after summing measured weighted occurrences for every horizon. The largest absolute difference was below 10⁻¹³ in share units.

## What LeRobot actually returned

We inspected installed LeRobot 0.7.1 and ran the [CPU integration checks](../tests/test_exposure_act.py) with Torch 2.11.0. No weights or training were needed.

1. [ACTConfig](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/policies/act/configuration_act.py) defaults to chunk size 100 and action deltas 0…99. Execution length is a separate inference setting. The [dataset factory](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/datasets/factory.py) maps the action feature and divides by FPS. For Boden we explicitly mapped `action.qpos` to `action` for offset resolution, then queried the stored feature name.
2. [Delta conversion](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/datasets/feature_utils.py) checks the timestamp grid and rounds delta × FPS. The [reader](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/datasets/dataset_reader.py) uses absolute row indices and episode bounds. [Clamping](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/datasets/utils.py) repeats the last row for unavailable future positions and sets a per-feature padding flag. An internal hand-back leaves an action valid.
3. For map-style training the [training script](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/scripts/lerobot_train.py) uses the shuffled [EpisodeAwareSampler](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/datasets/sampler.py) with episode selection and optional first/last trimming. On these roots the untrimmed sampler enumerated every row once. It never selected human starts automatically. Streaming, distributed sharding, partial epochs, nonuniform samplers and custom transforms can change the mixture.
4. For each real input we independently identified the first and last human anchors of every run from raw Parquet and reconstructed the cuts using a separate partition-based test oracle. Singletons count once. We used real LeRobotDataset and DataLoader batches at K=1, 8 and 100, asking for frame index and control on the same grid as actions as extra probes. We compared all returned action components against the source, local indices, flags, masks, anchor state and timestamps, and the engine's per-start counts. Across 87 chunks the intended offsets round-tripped at 15 Hz. No tested chunk crossed an episode. Fresh exports separately passed [camera verification](alignment-verification.md) on 2,412 pick and 708 takeover image pairs.

| Input | Anchors per K | K=1 H/P/pad | K=8 H/P/pad | K=100 H/P/pad |
|---|---:|---:|---:|---:|
| Original pick | 12 | 12/0/0 | 54/42/0 | 513/579/108 |
| Exported pick | 12 | 12/0/0 | 54/42/0 | 513/336/351 |
| Exported tissue episode 28 | 5 | 5/0/0 | 19/15/6 | 86/170/244 |

The above probes deliberately sample run edges. For **all** human anchors the analytical policy shares at K=100 are 34.45% for original pick and 27.41% after extraction, 71.64% for original tissue episode 28 and 60.81% for its export. The latter has 236 rows but 235 unique actions because frame 80 occurs twice. On the other local subsets, tabletop has 26.67%, tissue 59.04% and toys 0% under the explicitly selected numeric flag. All 13 sampled toy runs end at the episode boundary. These samples do not estimate broader population rates. LeRobot 0.7.1 read the v3 pick source and v3 exports. The full BodenAI result remains a summary-based simulation.

### ACT reduction

The installed [ACTPolicy.forward](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/policies/act/modeling_act.py#L140-L167) computes componentwise absolute errors, zeros padded positions and divides their sum by max(1, valid slots across the batch × action dimension). In a two-sequence, three-slot, two-component test, the valid slot error sums were (4,16) and (8). The second slot of the first sequence represents a policy action. With fixed predictions the actual forward method returned 28/6 = 4.6667. Combining padding with a human-only mask gave 12/4 = 3. Changing only the policy prediction to remove its error changed stock L1 to 12/6 = 2 and left human-only L1 at 3. The all-masked L1 was zero. An error confined to policy positions of real probe masks also produced positive stock L1 and zero masked L1.

This isolates the installed reduction using a fixed-output model stand-in. Stock ACT has no automatic authority mask. Its default variational path can also condition on actions via the encoder padding mask and adds a separately averaged KL term. A post-hoc L1 mask alone does not filter encoder inputs, dataset normalization statistics or other losses. See [masked actions](training-semantics.md). Skip batches with no active targets. Per-batch normalization can give the same occurrence different loss weights in different batches. No corpus percentage equals a guaranteed share of the loss or gradient.

### The minibatch denominator

For a fixed prediction in window s at offset j, let ℓₛⱼ be the **mean** absolute error over D action components. This weights each vector once and gives each component a factor 1/D. For fixed D it matches ACT’s component convention before adjusting slot weights. Different dimensionalities, missing components and mixed units need an explicit component rule. A feature normalizer can change the relative errors.

For active slots define Aₛ = Σⱼ wₛⱼℓₛⱼ and Bₛ = Σⱼ wₛⱼ. The exhaustive objective is L = Σₛ Aₛ, with Σₛ Bₛ=1 when covered. The same human action can have different prediction errors at different offsets. Equal mass describes coefficients in this sum.

For independent draws with replacement at known probabilities pₛ>0 on all contributing windows, the mean of Aₛ/pₛ estimates L because Σₛ pₛ Aₛ/pₛ = L. Uniform draws multiply each sum by the eligible window count. With a shuffled exhaustive pass at fixed predictions, sum each window once. For uniform subsets each draw has a uniform marginal, but successive draws are dependent. For other without-replacement designs, inclusion probabilities require separate treatment. Zero-probability windows contributing to L break this argument. Rebuild the counts on the reachable support and report what is lost.

A per-batch ratio Σ(Aₛ/pₛ)/Σ(Bₛ/pₛ) has a random denominator correlated with its numerator. Its expectation generally differs from L. Averaging Aₛ/Bₛ per sequence gives still another weighting. Variable padding and human counts change Bₛ. None of these calculations certifies unbiased optimization with an evolving network, stochastic latent, clipping or auxiliary losses.

The [CPU example](../examples/weighted_loss.py) uses two episodes H H P H and H at K=3. Human source actions have fixed component-mean errors 1, 3, 9 and 5. The policy error is 20. The four windows contain 3, 3, 1 and 1 valid positions, with 2, 2, 1 and 1 human positions. Human reuse is (1,2,2,1). The stock ACT reduction on the complete batch gives 70/8 = **8.75**. Masked L1 gives 30/6 = **5**. Equal action mass yields (1+3+9+5)/4 = **4.5**. The [tests](../tests/test_weighted_loss.py) call the installed reduction, check zero direct gradient on excluded positions and verify invariance to repeating all components.

Enumerating the four singletons and 16 ordered pairs per sampler gives the following expected losses. Equal episodes draws one of two episodes uniformly, then a human start uniformly within it. The resulting probabilities are (1/6,1/6,1/6,1/2). The last column always multiplies by four, even when draws are nonuniform.

| Sampler | Batch size | Global | Batch ratio | Sequence mean | Global ignoring sampler |
|---|---:|---:|---:|---:|---:|
| Uniform windows | 1 | 4.5000 | 5.4167 | 5.4167 | 4.5000 |
| Uniform windows | 2 | 4.5000 | 4.9458 | 5.4167 | 4.5000 |
| Equal episodes | 1 | 4.5000 | 5.2778 | 5.2778 | 4.6667 |
| Equal episodes | 2 | 4.5000 | 5.0556 | 5.2778 | 4.6667 |

On the pinned data we used the indicator of a short target run as ℓ. The exhaustive equal-action objective is **45.6110%**. With NumPy seed 2026, 100,000 draws per sampler and global correction, uniform windows gave **45.3718%** (Monte Carlo SE 0.2507 percentage points). Uniform choice among episodes with eligible starts followed by uniform human starts gave **46.0795%** (SE 0.2950 points). Ignoring the latter sampler and multiplying by 506,832 yields an expected **61.3192%** for this indicator. This last value is an unnormalized estimate, so it need not behave as a probability generally. SE is the sample standard deviation of the corrected draw values divided by √100,000. It measures sampling noise conditional on this corpus, with no population inference.

### Conditioning beyond L1

In training mode ACT projects the action sequence into the variational encoder. Its key-padding mask uses the supplied `action_is_pad` plus unmasked conditioning tokens. The posterior influences predictions and the KL term. Changing only the reduction after the forward pass leaves this route open.

With a small randomly initialized CPU ACT, no images, no dropout, fixed latent noise and no optimizer, changing one policy component from 0 to 20 changed the posterior mean by up to 0.00971 and a human prediction by up to 0.02998. Passing a combined exclusion mask **before** the same forward pass gave zero change in both measured values. This isolates one path under controlled inputs. It does not audit other normalizers, observations, auxiliary terms or all architectures. The separate real-data check joins weights at the first and last human starts of each eligible pick episode to the actual LeRobot frame, authority and padding arrays.

## Implementation and independent checks

The [local adapter](../src/chunkbias/exposure_io.py) uses Source, authority detection and the same validation scan as extraction. Invalid sources fail closed. Projected authority takes one byte per observed row plus clip and metadata overhead. An explicit summary adapter uses the existing inclusive range parser. Exports use ordered frames, windows and manifest sidecars with bounds and mask checks. Run the independent verifier for agreement with actual media and numeric rows. Missing provenance cannot establish upstream uniqueness.

The [engine](../src/chunkbias/exposure.py) uses episode prefix differences for window composition. The number of eligible starts within the preceding K positions, including the current position, gives action reuse before masking. Human streak lengths implement uninterrupted windows. Clips sharing a source key accumulate by original frame before updating histograms. Typical work scales with frames × horizons × strategies, with extra sorting for duplicate coordinates. Memory includes all compact labels, per-episode arrays and histograms. Overlaps can require an accumulator per horizon and strategy for one original episode. No frame × horizon-length action tensor is materialized.

The independent script builds literal label strings, slices windows, splits at policy positions and counts each outcome directly. A second backward search counts every K=100 exposure by target identity. All **70** task and pooled comparisons matched the window counts, including full-window counts. The independently reconstructed reuse histograms also matched. The [tests](../tests/test_exposure.py) also compare all five strategies under both padding modes against enumerated positions with unknown labels, gaps, overlapping clips, zero denominators, repeated identities and unequal task sizes.

The [independent task calculation](../examples/check_bias.py) tags every human frame by the length of its own interval and literally slices forward from each human start. Counts, shares and short/long splits matched all nine K=100 task rows. It also compares measured equal-action task masses to the independently counted frames at every horizon. The [weight tests](../tests/test_rebalance.py) enumerate individual occurrences and check conditional allocations even on incomplete support.

## CPU measurements

Windows x64, Intel Core i5-8350U, Python 3.12.5, NumPy 2.2.6, PyArrow 26.0.1. Sequential fresh processes with [measure_exposure.py](../benchmarks/measure_exposure.py). One observation per setting, including local input reading or generation, excluding imports and output serialization. Peak working set includes imports. Throughput divides input frames by elapsed seconds once. Filesystem caches and other machine load were uncontrolled.

| Input | Episodes | Frames | Horizons × strategies | Seconds | Peak MiB | Frames/s |
|---|---:|---:|---:|---:|---:|---:|
| Pick | 5 | 1,863 | 7 × 5 | 1.617 | 85.52 | 1,152 |
| Tabletop sample | 12 | 17,111 | 7 × 5 | 1.986 | 89.14 | 8,617 |
| All summaries | 3,347 | 4,440,155 | 1 × 1 | 4.666 | 53.12 | 951,657 |
| All summaries | 3,347 | 4,440,155 | 7 × 1 | 14.547 | 55.69 | 305,236 |
| All summaries | 3,347 | 4,440,155 | 7 × 5 | 53.345 | 67.15 | 83,235 |
| Synthetic | 1,024 | 2,097,152 | 7 × 1 | 5.807 | 45.64 | 361,166 |
| Synthetic | 4,096 | 8,388,608 | 7 × 1 | 21.391 | 53.14 | 392,162 |

Quadrupling synthetic rows took about 3.68× as long. Small Parquet runs include schema and validation overhead. The metadata timings exclude downloading and the much slower independent oracle.

### Weighting performance

A separate [benchmark](../benchmarks/measure_bias.py) reads or generates traces, computes all nine human comparison rows at each of seven horizons and writes one K=100 gzip manifest. Timings exclude imports, the independent oracle, figure rendering and downloads. Peak working set includes imports. Each input ran once in a fresh Windows process on the machine above. Other checks ran concurrently. These are observations under shared CPU load. Takeover is also present in tissue.

| Input | Frames | Human actions | Masked occurrences at 100 | Seconds | Peak MiB | Manifest bytes |
|---|---:|---:|---:|---:|---:|---:|
| Pick | 1,863 | 756 | 48,666 | 1.545 | 85.45 | 753 |
| Takeover | 667 | 84 | 2,382 | 1.675 | 85.48 | 665 |
| Tabletop subset | 17,111 | 5,292 | 362,148 | 2.262 | 89.37 | 1,235 |
| Tissue subset | 8,585 | 1,116 | 45,032 | 2.038 | 88.09 | 1,000 |
| Toys | 5,133 | 1,607 | 97,382 | 1.840 | 85.92 | 902 |
| Nine summaries | 4,440,155 | 506,832 | 26,470,975 | 48.964 | 122.99 | 67,889 |
| Synthetic | 8,388,608 | 1,403,469 | 61,299,456 | 94.753 | 221.88 | 121,898 |

Summary comparisons took 6.29, 6.78, 6.42, 6.99, 6.80, 7.26 and 7.25 seconds in horizon order, excluding reading and export. At 100, reporting each objective on shared counts took 0.397, 0.393, 0.400 and 0.423 seconds respectively in the allocation table's order. The pinned portable manifest measured about 68 kB. The generic benchmark includes a local path, so sizes can vary. The engine stores source-length count and weight arrays, sorts for ranks, and builds a compact JSON payload in memory. It never builds the full window tensor. Highly fragmented clips, many groups or long recordings increase memory and sorting costs.

### Event study performance

The full [event analysis](../benchmarks/README.md#event-aligned-exposure-on-all-nine-tasks) ran on CPU from a clean wheel installation. Verifying and reading local summaries and computing all 105 horizon, filter and weighting combinations took 104.44 seconds. Writing the 83.17 MB of structured results added 19.52 seconds. Peak working set was 308.26 MiB. The separately rendered offline page is 2.36 MB. The [event data dictionary](events.md) describes the outputs and input assumptions.

## Related work and limits

[DAgger](https://proceedings.mlr.press/v15/ross11a.html) studies learning under learner-induced state distributions. [HG-DAgger](https://arxiv.org/abs/1810.02890) gives a human expert control over intervention timing. [Intervention Weighted Regression](https://sites.google.com/stanford.edu/iwr) balances intervention and non-intervention samples. [Sirius](https://arxiv.org/abs/2211.08416) treats intervention and pre-intervention experience differently. [ACT](https://arxiv.org/abs/2304.13705) predicts action chunks. [Re-Mix](https://proceedings.mlr.press/v270/hejna25a.html) addresses the mixture of data sources for imitation learning. More recent work also investigates [autonomous relabeling with sparse human corrections](https://arxiv.org/abs/2611.24273). Intervention weighting and dataset rebalancing have clear precedents.

The mathematics applies established [importance sampling and ratio estimation](https://artowen.su.domains/mc/Ch-var-is.pdf) and [order-two effective counts](https://pmc.ncbi.nlm.nih.gov/articles/PMC2982003/). The contribution investigated here is empirical and operational. We link pinned control intervals to the multiplicity of each source action across overlapping chunks, distinguish five sampling rules, and follow provenance through exports into a tested loss calculation. This search cannot establish priority or rule out similar implementations.

[LeRobot's HIL collector](https://huggingface.co/docs/lerobot/main/hil_data_collection) can record corrections alone or retain autonomous actions. [BodenAI's analysis](https://huggingface.co/datasets/BodenAI/RW-RL-HIL-Dataset/blob/9290f5a96dc91ea58256e81d9ce2dd9621890b51/scripts/analyze_lerobot_intervention.py) examines intervention runs. Neither the human-start hypothesis nor the weighting scheme describes a verified training recipe of the dataset authors.

A human intervention is not automatically a failure label. Human authority does not guarantee expertise. Autonomous actions can provide useful context or supervision. Different policies use different temporal semantics. For example, [LeRobot Diffusion](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/policies/diffusion/configuration_diffusion.py) can start at offset 1−n_obs_steps. Past offsets, shifted action labels, action interpolation and nonuniform training batches need separate checks. Keep source episodes together across splits. No model was trained. Whether a strategy improves robot performance remains untested.

### Closest precedents for the event study

Putting different recordings on a shared clock follows the logic of [Fama, Fisher, Jensen and Roll’s split-month study](https://www.anderson.ucla.edu/documents/areas/fac/finance/1969-1.pdf) and [peri-event histograms aligned to movement onset](https://pmc.ncbi.nlm.nih.gov/articles/PMC7688308/). Here time zero is a recorded change in authority. We estimate no causal event effect.

[Intervention Weighted Regression](https://arxiv.org/pdf/2012.06733) balances human and autonomous samples. [Sirius](https://www.roboticsproceedings.org/rss19/p005.pdf) explicitly treats the period before takeover differently. [ANR Robot’s intervention experiments](https://anrrobot.com/robots/experiments/dagger.html) discuss retaining a chunk of rollout before takeover to expose the policy to preceding states. [DAM-VLA](https://arxiv.org/pdf/2603.00926) weights steps by distance within a predicted chunk. That distance changes between occurrences of a single recorded action. Its position relative to takeover stays fixed.

This audit joins original source coordinates to both ends of each reconstructed correction, decomposes exposure by the originating correction and evaluates alternative objectives on the same annotated episodes. The search found related methods and practice without establishing priority for this combination.

## Reproduce

Use Python 3.12 at the checkout root. Core analysis is local, CPU-only and independent of video. The pinned research script downloads only missing summaries and checks digests even for local files. Use fresh output filenames and an unused event directory. The renderer writes five SVGs, two original CSVs and one offline HTML file with the event study. Omitting `--events` preserves the earlier report.

```sh
python -m pip install -e ".[test]"
python examples/reproduce_exposure.py artifacts/exposure-summaries --download --output artifacts/study.json --manifest artifacts/weights.json.gz
python examples/reproduce_events.py artifacts/exposure-summaries --output artifacts/events-study
python examples/exposure_report.py artifacts/study.json artifacts/figures --events artifacts/events-study/events.json
python -m pytest -q -m real tests/test_events_real.py
chunkbias events artifacts/exposure-summaries --summaries --horizons 100 --widths 10 --strategy masked stop strict --objective ordinary uniform-source-actions
chunkbias exposure artifacts/exposure-summaries --summaries --compare --horizons 100
chunkbias exposure artifacts/exposure-summaries --summaries --padding drop --horizons 100 --csv
```

For an offline repeat, omit `--download`. Generic `--summaries` does not pin revisions or authenticate input. Choose it only for complete Boden-style annotations. It reads **all** metadata episodes, even in a directory with only partial frame shards.

With the [local samples](dataset-investigation.md) already present, run the commands below. Fetch missing names only. To enable actual LeRobot and camera tests, install the export extra in the same environment. On the reviewed Windows configuration use the [constraints](../constraints-windows-py312.txt).

```sh
python -m pip install -c constraints-windows-py312.txt -e ".[export,test]"
chunkbias exposure samples/pick --horizons 1 8 16 32 64 100 128
chunkbias exposure samples/pick --compare --horizons 100 --json
chunkbias exposure samples/tissue --ranges --horizons 8
chunkbias exposure samples/toys --flag is_intervention --horizons 100
python examples/weighted_loss.py
python -m pytest -q
python -m pytest -q -m real
python -m pytest -s -m real tests/test_exposure_act.py
python -m pip check
ruff check src tests examples benchmarks
ruff format --check src tests examples benchmarks
python -m pip wheel --no-deps . -w artifacts/wheels
```

For direct use in Python, the first rows are pooled, followed by task groups. Within each group results follow requested horizon then strategy order. Counts include both window composition and active targets. CLI CSV emits histogram and warning fields as JSON inside cells. The compact [published CSV](training-exposure.csv) selects numeric columns for this binary dataset. Raw local reports can include paths in the dataset field.

```python
from chunkbias.exposure_io import analyze

rows = analyze("samples/pick", [100], strategies=["human", "masked"])["rows"]
print(rows[0]["policy_targets"], rows[1]["supervised"])  # 25572 48666
```

For canonical in-memory episodes, use `chunkbias.exposure.analyze_episodes` with a single source's Episode iterator. For mixed sources use `Trace.from_controls(number, controls, dataset=..., revision=..., task=..., start=...)` with normalized Control values and the original frame offset of each clip. Repeated source keys indicate duplicate views. Supply distinct identities for unrelated recordings. The engine rejects conflicting authority at the same coordinate.

### Using the weights

```sh
chunkbias exposure artifacts/exposure-summaries --summaries --horizons 100 --task-mix --length-bias --csv
chunkbias exposure samples/pick --horizons 100 --buckets 8 32 100 200
chunkbias exposure samples/pick --horizons 100 --seconds 1 3 5
chunkbias exposure samples/pick --horizons 100 --exact --json
chunkbias rebalance samples/pick --horizon 100 --objective uniform-source-actions --manifest artifacts/pick-weights.json.gz
chunkbias rebalance samples/pick --horizon 100 --strategy strict --objective uniform-interventions --json
```

Task and length views show the original, human starts, strict, masked, stop and all four weighted masked comparisons. JSON includes both groupings. The default length split is relative to K. Custom edges use left-closed, right-open bins starting at zero. `--exact` gives observed run lengths in frames. Seconds use L/fps including one period for the final action, only when all contributing recordings have at least two timestamps and consecutive differences match the period within 0.1% relative or one microsecond absolute tolerance. This is a duration estimate on a regular clock. Missing or irregular clocks and summary-only inputs cannot establish it.

```python
from chunkbias.bias import describe
from chunkbias.exposure_io import load_traces
from chunkbias.rebalance import ExposurePlan

traces, provenance, warnings = load_traces("samples/pick")
plan = ExposurePlan(traces, horizon=100)
weights = plan.weights("uniform-source-actions", "masked")
print(provenance, warnings)
print(describe(plan, "masked", weights.objective)["action"])
print(weights.window(0, 77))  # clip index, local human start
```

The [engine](../src/chunkbias/rebalance.py) counts each eligible start once in each input clip. Repeated source coordinates share an action's aggregate mass. The input must describe one contiguous source interval per clip. Provide a dataset identifier for every trace. Revision and task folder distinguish identical episode and frame indices. With unpinned input or missing upstream history, interpret the result only within the supplied coordinates. An observed fragment can underestimate the original run length. Missing sidecar components, conflicting control at the same coordinates and inconsistent parent mappings are errors. [Repeated extraction](training-semantics.md#split-before-sampling) retains a separate chain to the original episode.

`weights.window(clip_index, start)` returns K normalized weights in offset order and rejects ineligible starts. Match the clip index to input order, then the local start to the loader's episode-relative frame. Exclude padding and unknown positions. With `stop`, exclude every later target after the first barrier even if it has positive weight in other windows. Recompute the plan after changing the split, sampler support, clip layout, padding, horizon or mask.

The versioned JSON manifest stores task identities, clip layout, strategy, padding, horizon, missing coverage and runs. The fields arrays describe each record. A run stores its task index, source episode, first frame, per-exposed-action mass and ordered counts. For a supervised action at frame f, take count c at index f−first frame in its run and use mass/c if c>0. Never index the next episode for padding. Run boundaries preserve clock breaks. A `.gz` suffix requests deterministic gzip. Existing files are refused. Local coordinates may contain paths, so use the pinned reproducer for portable identifiers. A manifest is an explicit input to a custom loss. Stock LeRobot does not load it.

Run these separately to measure CPU and memory locally.

```sh
python benchmarks/measure_exposure.py samples/pick --compare
python benchmarks/measure_exposure.py samples/boden --compare
python benchmarks/measure_exposure.py artifacts/exposure-summaries --summaries --horizons 100
python benchmarks/measure_exposure.py artifacts/exposure-summaries --summaries
python benchmarks/measure_exposure.py artifacts/exposure-summaries --summaries --compare
python benchmarks/measure_exposure.py synthetic --episodes 1024
python benchmarks/measure_exposure.py synthetic --episodes 4096
python benchmarks/measure_bias.py samples/pick
python benchmarks/measure_bias.py samples/takeover
python benchmarks/measure_bias.py samples/boden
python benchmarks/measure_bias.py samples/tissue
python benchmarks/measure_bias.py samples/toys --flag is_intervention
python benchmarks/measure_bias.py artifacts/exposure-summaries --summaries
python benchmarks/measure_bias.py synthetic
```

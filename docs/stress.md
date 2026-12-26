# One frame early, one frame late

*How annotation timing changes robot learning supervision · [Interactive matrices](https://jayjoshix.github.io/ChunkBias/docs/stress.html) · [Offline file](stress.html) · [Reproduce](#reproduction)*

Suppose the takeover flag in a robot log is offset by one row. A training sampler uses that flag twice, first to pick window starts and again to select the actions it should learn from. A check of the number of starts, targets and even the task mix could miss the offset completely.

We simulated both directions on the same 2,954 episodes. At a horizon of 100 actions, each shift removed **412,341 original supervision pairs** and introduced exactly as many. The late shift put a policy action in the target position **14.84 times** as often as the early shift.

![Early introduces 386,050 policy-start human-target pairs. Late introduces 383,745 human-start policy-target pairs.](stress.svg)

A source action is one recorded row. A window starts at an observation and requests several actions. Each selected start and eligible target together form **one supervision pair**. Counting those pairs counts target occurrences, including repeat uses of the same action from different starts. Training can assign unequal weights to the pairs. Neither the count nor the assigned weight tells us the gradient or what a robot will learn.

The [previous ChunkBias experiment](training-exposure.md) measured the column totals of this start-by-target matrix. On 5,829 corrections of at least 20 actions, the last ten actions received 7.86× the exposure of the first ten, rising to 12.00× when stopping at hand-back. Across the full sample, actions from corrections of at least 100 frames received 2.06× the mean masked exposure of actions from shorter ones. Before masking, 50.54% of human-start windows had a policy majority. The same matrix can answer a different question. When a label moves, which rows and columns enter or leave?

## Observations and assumptions

[BodenAI’s RW-RL-HIL-Dataset](https://huggingface.co/datasets/BodenAI/RW-RL-HIL-Dataset/tree/9290f5a96dc91ea58256e81d9ce2dd9621890b51) supplies the reference annotations. The nine pinned episode summaries contain **3,347 episodes, 4,440,155 frames, 506,832 human frames and 6,408 corrections**. We verified the nine SHA-256 digests and converted inclusive intervention ranges to half-open intervals. We treat their complement as policy. Physical hand-off times and the frequency or direction of real annotation errors are unknown. No timing error in the recordings is alleged.

Each correction is a maximal contiguous human run. For the paired translation we excluded 279 episodes with no correction and 114 episodes where one of the two shifts would cross an episode boundary. The latter contain 247 corrections and 44,900 human actions. The comparison uses **2,954 original episodes, 4,089,062 frames, 6,161 corrections and 461,932 human actions**. Exclusion is selective. In the [original release analysis](training-exposure.md#observed-annotations), 112 of the 114 runs touching the final frame were in the tabletop task.

At each selected start, request the action at that frame and the following H−1 actions. Stop at the episode end. Every eligible target counts, including one in a later correction. No padding contributes. Each selected start is used once. We shift binary labels relative to the same source actions. We never move observations or action values.

## A four-action explanation

Consider an isolated correction A, B, C, D surrounded by policy actions. At horizon four the retained windows are ABCD, BCD, CD and D. The four positions receive 1, 2, 3 and 4 appearances. Shift early and a new row starts just before A. Its targets are the preceding policy action and A, B, C. Shift late and a new column appears just after D. It receives policy targets from four starts. In either case six original pairs survive and four change.

* Equal occurrences assign the wrong action 1/10 early or 4/10 late.
* Equal windows assign it (1/4)/4 early or (1/4 + 1/3 + 1/2 + 1)/4 late. The single-target window gives its entire unit to the last position.
* Equal reachable source actions assign it 1/4 in either direction. Early contamination goes **up** relative to equal occurrences. The missing human action still has zero weight.

## Why the pair counts match

Fix a dataset, revision, task and original episode. Keep that identity on every pair when pooling. Let A contain the reference human frame indices, H be the horizon, and d a translation. Let T_d shift both coordinates by d. Assume the population is fixed, every translated frame remains inside its episode, and every allowed pair occurs once.

```text
S = S_H(A) = {(s,t) in A × A with 0 ≤ t−s < H}
S_H(A+d) = T_d S = {(s+d,t+d) for (s,t) in S}
T_−d (S ∩ T_d S) = T_−d S ∩ S
```

The second line holds in both directions because adding d preserves the lag and subtracting d reverses the map. The last line gives a bijection between the two intersections. The shared count is therefore even in d. Subtract it from the unchanged total to obtain the same number removed and introduced for either direction. The actual identities of the missing pairs can differ.

There is a one-dimensional check. Shared pairs are exactly S_H(A ∩ (A+d)). For each lag ℓ, form the binary sequence g(s) = 1_A(s) 1_A(s+ℓ), zero outside the episode. Its contribution is the temporal overlap ∑ g(s)g(s−d), the discrete autocorrelation at d. Reindexing gives the same value at −d. Summing over allowed lags proves symmetry again. Ordinary frame overlap alone would omit the requirement that both endpoints survive. The proof works for any fixed set of lags, including backward windows.

**Direction enters through the target count.** For a selected target t the multiplicity c(t) is the number of starts from t−H+1 through t. At −1 each original run [a,b) puts c(a) on policy. At +1 it puts c(b−1) there. Within a run c(t+1)−c(t)=1−1_A(t−H+1) ≥ 0. Thus the late count weakly dominates for this forward, one-frame comparison. For an isolated run of length L, the two counts are 1 and min(L,H). Backward windows reverse the advantage. This direction and the empirical size of the ratio require separate arguments from the equality of turnover.

### What changed at horizon 100

Each arm contains 23,172,656 pairs, of which 22,760,315 are shared with the original. Pair retention is 98.221%, turnover 1.779%, symmetric difference 824,682 and Jaccard similarity 96.503%. The table classifies only introduced pairs, using original authority at each endpoint.

| Start → target | Early −1 | Late +1 |
|---|---:|---:|
| Human → human | 0 | 0 |
| Policy → human | 386,050 | 22,258 |
| Human → policy | 19,930 | 383,745 |
| Policy → policy | 6,361 | 6,338 |
| **Introduced** | **412,341** | **412,341** |

Every human-to-human pair satisfying the lag rule was already present. Early, 392,411 new pairs (95.17%) start under policy control. Late, 390,083 (94.60%) target policy actions. The other two marginal counts are 26,291 early policy targets and 28,596 late pairs starting under policy control. Summing marginals counts the last category twice. A policy-controlled start may provide precisely the context needed to predict a human recovery action.

| Why an original pair disappeared | Early −1 | Late +1 |
|---|---:|---:|
| Only the start left eligibility | 22,258 | 386,050 |
| Only the target left eligibility | 383,745 | 19,930 |
| Both left | 6,338 | 6,361 |

The two tables mirror one another across signs. Subtract d from both coordinates of a newly introduced pair. It becomes an original pair removed at −d, with exactly its policy endpoints now ineligible. This stronger identity gives an independent check on all three nonzero categories.

### Which weighted symmetry survives?

Normalize each objective over its own pairs. Write p for baseline pair mass, zero elsewhere. Equal occurrences split mass over pairs, equal windows split it first over nonempty starts, and equal sources split it first over reachable targets. Under coupled translation, every window length and every target multiplicity moves intact. Each of these rules therefore gives p_d(x)=p(x−(d,d)) for a pair x. The overlap ∑ min(p(x),p_d(x)) is even in d by reindexing and exchanging the arguments of min. One minus overlap is pair total variation. The same translation argument applies to the frame marginal.

At horizon 100 the overlaps are **98.221%** for occurrences, **94.186%** for windows and **94.171%** for sources, identical across signs to numerical precision. Equal sources remove the directional difference in policy target weight while moving more normalized pair mass than equal occurrences. Dropping the minimum and counting only the baseline window mass still present breaks symmetry. In the four-action example it gives (3/4 + 2/3 + 1/2)/4 = 23/48 early and 3/4 late.

### Limits and counterexamples

* Clip A={0,1} at the left edge with H=2 and space to the right. Early has one pair and late has three. Both lose two original pairs, but early introduces none and late introduces two. Clipping alone preserves the intersection if it only deletes pairs outside the original domain. It breaks the bijection of totals.
* Require even-numbered starts for A={1,2,3}, H=2. Of the two original pairs starting at 2, early keeps one and late keeps both. Absolute-time eligibility breaks translation invariance. Fixed clock-based sampling weights can also break weighted symmetry. With H=1 and A={1,2}, give frame 0 weight 10 and every other frame weight 1. Normalized minimum overlap is 1/11 early and 1/2 late.
* Move takeover alone in the four-action example. Advancing it keeps all original pairs, delaying it removes four. Mask-only shifts lose four early and one late. Start-only shifts lose one early and four late. The [dataset comparison](#separate-the-start-selector-from-the-mask) measures these effects at scale.
* If different episodes qualify for each direction, the sums need not match. Comparing a singleton early with a four-frame run late at H=4 gives one loss versus four even if both runs have ample margins.

## Results on the paired episodes

At horizon 100, either translation includes 6,161 distinct policy frames and omits 6,161 human frames. Both leave 6,144 of 6,161 corrections represented by at least one original human action. Here the denominator changes from the new pairs alone to **all assigned weight**.

| Weight allocated to policy | Early | Late | Late / early |
|---|---:|---:|---:|
| Equal per occurrence | 0.1135% | 1.6834% | 14.84× |
| Equal per nonempty window | 0.1562% | 5.6790% | 36.37× |
| Equal per reachable selected action | 1.3337% | 1.3337% | 1.00× |

The late excess under equal occurrences is **1.570 percentage points**. A large ratio can coexist with a small absolute share. Equal-source weighting erases the directional ratio by distributing equal mass to the same number of wrong actions. It raises the early share nearly twelvefold and lowers the late share. Each appearance of a once-used action gets 100 times the mass of one appearance of an action used 100 times. That choice changes how individual windows contribute. Whether it improves training requires new evidence.

| Horizon | Replaced each way | Early policy targets | Late policy targets | Occurrence ratio | Window ratio |
|---:|---:|---:|---:|---:|---:|
| 1 | 6,161 | 6,161 | 6,161 | 1.00 | 1.00 |
| 8 | 49,230 | 6,190 | 49,116 | 7.93 | 21.52 |
| 16 | 96,903 | 6,249 | 96,595 | 15.46 | 49.82 |
| 32 | 183,231 | 6,761 | 182,175 | 26.94 | 86.03 |
| 64 | 314,724 | 11,574 | 308,328 | 26.64 | 60.32 |
| 100 | 412,341 | 26,291 | 390,083 | 14.84 | 36.37 |
| 128 | 466,670 | 39,942 | 429,979 | 10.77 | 29.23 |

Turnover matched for every task and tested horizon. At horizon one every new pair is policy at both ends. At eight frames, 99.98% of early introductions start under policy control and 99.77% of late introductions target policy actions. At 128 these shares fall to 92.85% and 92.14%. The largest occurrence ratio was at 32. Longer windows can increase both counts while reducing their ratio.

### Exploratory checks on correction spacing and length

For each new pair, associate the target with its original run before translation. At horizon 100 only 666 runs had a preceding gap shorter than 99 policy frames. They account for **20,796 of 26,291 early policy targets** (79.1%), including all 19,930 introductions from human starts to policy targets. An older start can still reach the next takeover. This raises the early denominator of the late-to-early ratio.

Restricting to the 4,945 runs with no other run within reach on either side leaves 4,945 early and 314,354 late policy targets, a **63.57×** ratio. These isolated runs contribute no cross-run pairs. The 1,590 runs of at least 100 actions in the full paired sample give 159,000 / 6,784 = 23.44×, compared with 231,083 / 19,507 = 11.85× for shorter runs. Length, gap and task mix covary. These are overlapping descriptive groupings, with no claim that duration alone caused the difference.

At horizon 100 the task ratios ranged from **7.70×** for hanging clothes to **66.93×** for plugging in a charger. Hanging clothes alone supplies 39.0% of early and 20.2% of late policy targets. Leaving it out raises the pooled ratio to 19.41×. Pooled rates use summed numerators and denominators. Averaging the nine ratios would answer a different question.

These are exact summaries of a fixed population. As a sensitivity check on episode composition, 2,000 paired bootstrap draws of 2,954 episodes with replacement gave central 95% ranges of **13.92–15.94×** for occurrence ratios and **34.06–39.00×** for window ratios at H=100. Each draw kept all corrections and both signs of each episode together and recomputed both rates. NumPy's default generator used seed 2026. Task counts can fluctuate. Dependence between recordings, operators or sites could make these ranges too narrow for inference elsewhere.

## Separate the start selector from the mask

A metadata consumer may use one field for starts and a different field for target eligibility. Holding one fixed changes even the direction of some effects. All six rows below use the paired population and H=100.

| What moved | Total after shift | Policy targets | Lost original pairs | New pairs with human targets | Empty windows |
|---|---:|---:|---:|---:|---:|
| Both −1 | 23,172,656 | 26,291 | 412,341 | 386,050 | 0 |
| Both +1 | 23,172,656 | 390,083 | 412,341 | 22,258 | 0 |
| Mask −1 | 22,803,180 | 20,607 | 390,083 | 0 | 5,488 |
| Mask +1 | 23,534,721 | 388,356 | 26,291 | 0 | 0 |
| Starts −1 | 23,534,721 | 0 | 28,596 | 390,661 | 0 |
| Starts +1 | 22,803,180 | 0 | 392,411 | 22,935 | 5,488 |

**Fixed starts.** The early shift loses the high-exposure last action of each run. Only 673 of the 6,161 new policy frames have a preceding human start close enough to reach them. Late, all 6,161 are reachable. Equal-source contamination becomes 673/456,444 = 0.1474% early and 6,161/461,932 = 1.3337% late. The coupled 1.00× result no longer holds. The early mask also leaves 1.188% of starts empty. A trainer dividing by retained length must decide how to handle them.

**Fixed targets.** Policy contamination stays zero by construction, yet a late shift leaves 5,488 human actions unreachable. Sixteen corrections lose all supervision. A zero contamination metric alone would miss both effects.

**Gross loss and composition.** Early coupled selection loses 390,083 pairs through omitted targets and another 22,258 through changed starts on surviving targets. Redistribution cannot recover a missing observation–action pairing. Both coupled shifts have frame TV 1.6834% and task TV zero. Mask-only shifts have task TV 0.2423% early and 0.2290% late.

## Wider stress grid and reverse thresholds

We reran all seven modes, eleven signed settings from −5 through +5 and seven horizons on their **single intersection**. Requiring all perturbations to fit removed another 204 episodes beyond the paired exclusions. Of those, 186 had a collapsing correction, one a collision, and 17 both. This leaves 2,750 episodes, 3,834,799 frames, 5,580 corrections and 437,128 human actions. The one-frame coupled ratio at H=100 becomes 15.15×. All remaining runs exceed ten frames. Perfect run coverage under coupled shifts here reflects the eligibility rule. It says little about very short corrections.

At H=100, delaying just the hand-back one frame gives 1.6383% policy occurrences. Advancing just takeover one frame gives 0.1096%. Expanding both ends by one gives 1.7380%. Contracting both ends by one instead loses 3.4526% of baseline pairs.

**What if some boundaries move early and others late?** Draw −1, 0 or +1 independently with equal probability for each boundary and then reflect all the draws for a paired comparison. With seed 0, the reflected and original draws give policy shares of 0.5953% and 0.5995%. Across seeds 0–19, the 40 shares ranged from 0.5739% to 0.6294%, averaging 0.5949%. Each sign gave the higher share in ten pairs. Reflection preserves this symmetric error law by construction. The large systematic-delay ratio cannot be applied to mixed jitter. The frequencies used here are hypothetical.

For each sign and metric, scan all tested nonzero magnitudes in ascending order and return the first **strict exceedance**. There is no interpolation or assumption of monotonicity. These configurable research thresholds have no established robotics safety interpretation.

| Coupled, H=100, full grid | >0.5% | >1% | >2% | >5% | >10% |
|---|---:|---:|---:|---:|---:|
| Policy occurrences, negative | −4 | — | — | — | — |
| Policy occurrences, positive | +1 | +1 | +2 | +4 | — |
| Equal windows, positive | +1 | +1 | +1 | +1 | +3 |
| Pair loss, either magnitude | 1 | 1 | 2 | 3 | — |

A dash means no observed crossing within the grid. For the full results, including each task, empty frequency and correction loss, open the [offline report](stress.html) and choose **Full grid**.

## Engineering implications and related work

Keep start selection, target eligibility and reduction separately inspectable. Log the original episode, start, target frame, number of active targets, empty count and any resampling rule. Compare both signs and a horizon-one control before interpreting a training difference. Check input clocks separately. A shifted annotation, a delayed operator response and a misaligned action stream are different mechanisms.

[ACT](https://arxiv.org/abs/2304.13705) studies action sequences in imitation learning. [HG-DAgger](https://arxiv.org/abs/1810.02890) discusses human control and lag during labeling. [Sirius](https://github.com/UT-Austin-RPL/sirius) provides an implementation of intervention-based learning. [SeRA](https://arxiv.org/abs/2611.24273) explicitly uses step masking in partially supervised action chunks. The [LeRobot ACT implementation](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/act/modeling_act.py) and [ChunkBias's version-specific checks](training-semantics.md) illustrate why a padding mask and the exact loss reduction deserve inspection. These connections preclude treating intervention weighting or chunk masking alone as a new idea. This targeted search establishes no priority claim.

The intervention masks here are hypothetical. A different start distribution, nonconsecutive offsets, strict stopping at hand-back, padding, loss normalization, or action-conditioned encoder can change the result. None of the three weights measures gradients, independent information, action quality, or robot performance. There was no policy training or hardware experiment.

## Reproduction

Use Python 3.12 in an activated environment and fresh output paths. Only the nine public summary files are needed. Omit `--download` for a repeat. Add `--reference PATH` to the first study command to check the separate timing archive if available.

```sh
python -m pip install -e ".[test]"
python examples/reproduce_stress.py artifacts/exposure-summaries --download --output artifacts/timing
python examples/stress_report.py artifacts/timing artifacts/timing/report.html --svg artifacts/timing/stress.svg
python -m pytest -q tests/test_stress.py
python -m pytest -q -m real tests/test_stress_real.py
python benchmarks/measure_stress.py artifacts/exposure-summaries
python benchmarks/measure_stress.py artifacts/exposure-summaries --grid
```

To repeat the extra jitter check, use the most extreme expansion and contraction to select the grid population. They bound all other perturbations on this grid. At radius five each episode must have five spare frames on both sides, run lengths above ten and gaps above ten.

```python
from pathlib import Path
from statistics import mean
from chunkbias.stress import analyze_stress
from examples.reproduce_stress import pinned

tasks, traces = pinned(Path("artifacts/exposure-summaries"))

def fits(record):
    _, n, runs = record
    return (bool(runs) and runs[0][0] >= 5 and n - runs[-1][1] >= 5
            and all(b - a > 10 for a, b in runs)
            and all(c - b > 10 for (_, b), (c, _) in zip(runs, runs[1:])))

wide = [t for t in traces if fits(tasks[t.task][t.number])]
assert len(wide) == 2750
pairs = []
for seed in range(20):
    report = analyze_stress(wide, [100], modes=["jitter"], shifts=[-1, 1], seed=seed)
    pairs.append([r["occurrence"] for r in report["rows"] if r["scope"] == "pooled"])
print(min(map(min, pairs)), max(map(max, pairs)), mean(map(mean, pairs)))
print(sum(b > a for a, b in pairs))
```

The [reproducer](../examples/reproduce_stress.py) writes `paired/` and `grid/` results. The [literal check](../examples/verify_stress.py) slices windows independently from public ranges and compares 420 nonzero task and pooled results across three selectors, seven horizons and both signs. Checks against the supplied timing archive matched every normalized episode, all 70 timing rows and both weighting rows. The additional fixed-start totals also agreed. Randomized [small-case tests](../tests/test_stress.py) explicitly construct sets of pairs for all modes. The [engine](../src/chunkbias/stress.py) uses sorted physical frame positions, bounded searches and prefix differences on the union of supports. It avoids enumerating all pairs. See the [API, denominators and CLI](stress-api.md) and [CPU measurements](../benchmarks/README.md#annotation-timing).

Adapted annotations and measurements credit BodenAI (2026), Boden Intelligence, Junpu Innovation Center and MINT Lab, Shanghai Jiao Tong University. Source revision `9290f5a96dc91ea58256e81d9ce2dd9621890b51`. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) applies to the adapted data. [Attribution and transformations](../DATA_SOURCES.md).

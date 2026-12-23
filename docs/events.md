# Event-aligned exposure in ChunkBias

[Technical article](training-exposure.md#within-a-correction) · [Offline report](training-exposure.html#events)

## Source and methods

[BodenAI RW-RL-HIL-Dataset](https://huggingface.co/datasets/BodenAI/RW-RL-HIL-Dataset/tree/9290f5a96dc91ea58256e81d9ce2dd9621890b51), revision `9290f5a96dc91ea58256e81d9ce2dd9621890b51`. The nine SHA-256 checked files contain 3,347 episodes, 4,440,155 frames, 506,832 human actions and 6,408 reconstructed runs. The [original provenance discussion](training-exposure.md#observed-annotations) credits the parent release and describes the assumed policy complement. These tables transform the published ranges under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

An action is identified by dataset, revision, folder, episode and original frame. Replace the frame with the first human frame in the same uninterrupted run to identify a correction. Adjacent human ranges merge unless a clock barrier intervenes. A reused publisher ID cannot bridge a policy frame. Summary segment indices and recorded row IDs occupy separate fields. In the real tissue-box example the recorded ID repeats across the gap at frame 80. The event analysis preserves both IDs when available. An unknown row interrupts continuous human control and cannot establish an observed hand-back.

A forward start s requests [s,s+K) inside its own input clip. A later human target t sees starts in [max(0,t−K+1),t] for an uncut episode. Counting the human indicators in that interval gives its masked multiplicity. The same-run part is min(j+1,K) at zero-based position j with clipping. In production, [ExposurePlan](../src/chunkbias/rebalance.py) supplies the actual masked, stop and strict counts, including clip overlaps and optional incomplete-start exclusion. Masked minus stop isolates earlier origins because the two filters share eligible starts. Binary searches over human coordinates give the first and last originating run in each clip. The union of those intervals deduplicates originating runs for repeated views. Drop mode can leave disconnected origin intervals. Every contributing view still contributes occurrences. There is no window × horizon tensor.

For a fixed configuration, the extra work is linear in the observed frames plus searches and grouping on the human actions, typically O(F + A log A) for F input frames and A human observations. Counts are combined at original coordinates. The implementation stores compact arrays, one horizon’s plan at a time and the requested summary rows. Output volume grows with horizons, filters, objectives, offsets, tasks and bins. The number of tasks and requested settings is fixed in the benchmark. Fragmented overlapping clips increase grouping costs.

## Paired evidence

Each row uses **5,829** runs of length ≥20 and **58,290** actions per side. The count includes a start on the target itself unless eligibility forbids it. Occurrences sum before division. No surviving-run filter is applied.

| K | Mask first | Mask last | Ratio | Stop first | Stop last | Ratio | Strict each side |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 58,290 | 58,290 | 1.000 | 58,290 | 58,290 | 1.000 | 58,290 |
| 8 | 303,222 | 466,320 | 1.538 | 303,108 | 466,320 | 1.538 | 303,108 |
| 16 | 320,983 | 930,778 | 2.900 | 320,595 | 930,778 | 2.903 | 318,733 |
| 32 | 324,180 | 1,783,603 | 5.502 | 320,595 | 1,783,521 | 5.563 | 274,326 |
| 64 | 360,720 | 3,036,518 | 8.418 | 320,595 | 3,034,843 | 9.466 | 171,818 |
| 100 | 492,491 | 3,871,655 | 7.861 | 320,595 | 3,848,688 | 12.005 | 94,383 |
| 128 | 625,122 | 4,295,910 | 6.872 | 320,595 | 4,215,712 | 13.150 | 57,187 |

At 100 the group means are 8.449 and 66.421 under masking, 5.500 and 66.027 under stopping. Restricting starts to complete human intervals gives equal counts at opposite edges by reflection. Including clipped starts removes that symmetry. As K grows, the late numerator eventually saturates for isolated runs. Earlier windows can start bridging policy gaps and increase the denominator. The masked ratio peaks at K=64 on this grid. No optimum is implied.

| Width at K=100 | Required L | Runs | Mask first | Mask last | Mask ratio | Stop ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 6,391 | 26,865 | 413,817 | 15.40 | 64.33 |
| 5 | 10 | 6,226 | 189,438 | 2,017,635 | 10.65 | 21.46 |
| 10 | 20 | 5,829 | 492,491 | 3,871,655 | 7.86 | 12.00 |
| 20 | 40 | 4,664 | 1,234,258 | 6,820,036 | 5.53 | 6.93 |
| 32 | 64 | 3,306 | 1,971,499 | 8,695,103 | 4.41 | 4.97 |

## Event alignment and selection

Takeover index zero is the first human action. End index zero is the last human action, with increasing distances going backwards. An observed hand-back requires a following policy row with no intervening break. Episode termination is a separate censored category. An unverified clip edge remains unobserved. For these absolute alignments contributions are one action per run at each offset. The action and run averages coincide. The default fixed population can reach offset 100 and therefore requires length ≥101.

| Masked K=100 | Runs at 0 / 50 / 100 | Available mean at 0 / 50 / 100 | Fixed runs | Fixed mean at 0 / 50 / 100 |
|---|---|---|---:|---|
| Takeover | 6,408 / 4,002 / 1,772 | 4.20 / 51.42 / 100.00 | 1,772 | 3.91 / 51.39 / 100.00 |
| All ends | 6,408 / 4,002 / 1,772 | 64.58 / 50.79 / 47.94 | 1,772 | 100.00 / 83.72 / 47.94 |
| Hand-back | 6,294 / 3,888 / 1,660 | 63.95 / 49.38 / 44.80 | 1,660 | 100.00 / 82.63 / 44.80 |
| Episode end | 114 / 114 / 112 | 99.66 / 98.72 / 94.48 | 112 | 100.00 / 99.94 / 94.48 |

For L>1 the normalized position is j/(L−1). With B bins use min(B−1, floor(Bj/(L−1))). Interior edges go to the right and 1 goes in the last bin. No interpolation creates a missing action. A singleton has undefined position, still contributes to both absolute alignments and cannot enter a disjoint pair. Fixed normalized curves require L≥max(2,B) so every run contributes to every bin. Empty bins have zero counts and mass, undefined means and quantiles. Quantiles interpolate sorted ranks (n−1)p. The run-weighted distribution uses one within-bin mean per contributing run.

| Twenty bins, K=100 | Runs first / last | Action means first / last | Run means first / last |
|---|---|---|---|
| Available | 6,391 / 6,391 | 6.60 / 80.48 | 5.78 / 64.03 |
| Fixed | 5,829 / 5,829 | 6.67 / 81.79 | 6.03 / 68.72 |
| Short, L<100 | 4,591 / 4,591 | 5.63 / 59.58 | 5.21 / 49.96 |
| Long, L≥100 | 1,800 / 1,800 | 7.50 / 99.94 | 7.23 / 99.92 |

## Attribution and tabletop case

At K=100, 25,974,752 same-run plus 496,223 earlier-run occurrences give 26,470,975. The 20,457 windows with multiple human runs include 40 reaching three, the maximum. In contrast, 2,547 windows contain at least two observed human-to-policy transitions. A window may end in policy control after its second hand-back. Only **674/6,408 runs (10.52%)**, **22,702/506,832 actions (4.48%)** and **496,223/26,470,975 occurrences (1.87%)** have earlier origins. The mean of the within-run fractions is 2.88%. At offset zero the earlier count is 20,497 of 26,905 (76.18%). That last statistic counts repeated appearances.

The verified source for [the interactive example](training-exposure.html#case) is `clean_stains_off_tabletop`, episode 7, length 1,276. From frame zero, the inclusive ranges are P 0–644, H 645–840, P 841–892, H 893–980, P 981–1074, H 1075–1275. Frame 893 admits starts 794–840 and 893. That is 48 masked windows, one under stop and zero under strict eligibility. The autonomous interval spans 52 frames. The local video samples do not establish the scene at that coordinate. Only control metadata is displayed.

## Weighting and inaccessible support

All weights use their own eligible counts. Inactive positions and padding contribute zero. The ordinary rule assigns 1/C per active occurrence for total C. The other objectives assign qᵢ/cᵢ for cᵢ>0. Sum within each original action before measuring concentration. Task preservation and equal actions agree on complete support. HHI is the sum of squared assigned action masses. Its reciprocal gives the effective count.

| K=100 | Paired mass ratio | Short mass | Earlier mass | Earlier onset mass share | Effective actions | Missing actions |
|---|---:|---:|---:|---:|---:|---:|
| Mask | 7.86 | 28.97% | 1.87% | 76.18% | 360,184 | 0 |
| Stop | 12.00 | 28.18% | 0% | 0% | 353,088 | 0 |
| Strict | 1.00 | 0% | 0% | 0% | 168,810 | 231,171 |
| Mask + equal actions | 1.00 | 45.61% | 2.21% | 9.84% | 506,832 | 0 |
| Mask + original task mix | 1.00 | 45.61% | 2.21% | 9.84% | 506,832 | 0 |
| Mask + equal interventions | 1.00 | 71.91% | 3.25% | 8.93% | 251,692 | 0 |
| Mask + equal tasks | 1.00 | 52.55% | 1.96% | 7.79% | 400,545 | 0 |

Under strict selection 45.61% of equal-action and 71.91% of equal-intervention objective mass is unreachable. Both task objectives have zero unreachable group mass because every task retains some support. Redistributing among survivors does not restore the missing actions. For a given reachable action the earlier fraction is xᵢ/cᵢ both before and after applying the same weight to each occurrence. For example, the share at frame 893 stays 47/48. Changing the mixture of actions can move the aggregate sharply in either direction.

One additional control follows directly. All four reweightings assign equal mass to supported actions **within** a run, so they all give paired ratio 1 with complete support. They still give different normalized curves, task shares and effective action counts. Even ordinary strict selection gives 1 by a different mechanism. The paired ratio alone is insufficient to select a training objective.

## Stress tests and residual uncertainty

| Task, masked K=100, width 10 | Runs | First mean | Last mean | Ratio |
|---|---:|---:|---:|---:|
| Clean tabletop | 628 | 6.58 | 95.15 | 14.46 |
| Plug in charger | 332 | 5.50 | 79.10 | 14.38 |
| Fold clothes | 510 | 6.29 | 82.38 | 13.11 |
| Replace tissues | 455 | 6.08 | 54.17 | 8.91 |
| Line trash can | 696 | 10.39 | 87.03 | 8.38 |
| Pour water | 584 | 7.99 | 61.77 | 7.73 |
| Scoop litter | 436 | 6.69 | 41.29 | 6.17 |
| Fit spray nozzle | 796 | 9.97 | 60.62 | 6.08 |
| Hang clothes | 1,392 | 10.46 | 51.43 | 4.91 |

| Stratum, same experiment | Runs | Last / first |
|---|---:|---:|
| Starts at episode boundary | 0 | Undefined |
| Ends at episode boundary | 114 | 17.15 |
| Policy on both sides | 5,715 | 7.73 |
| Earlier masked start reaches onset | 628 | 2.02 |
| No such earlier start | 5,201 | 12.08 |
| Only run in observed episode | 1,246 | 13.36 |
| Length 20–39 | 1,165 | 3.42 |
| Length 40–63 | 1,358 | 5.14 |
| Length 64–99 | 1,506 | 8.59 |
| Length 100–199 | 1,526 | 12.11 |
| Length ≥200 | 274 | 13.47 |

These strata overlap across definitions. The policy-bounded comparison uses 485,871 first and 3,758,135 last occurrences. Removing censored runs, narrowing the length range and excluding nearby corrections all leave a substantial disparity. Ties occur in 63 matched runs, with no reversed pairs. That last check follows from the nonnegative sliding-count increment derived in the [article](training-exposure.md#count-backwards-from-one-target). It checks implementation correctness. The 5,829 runs cannot be treated as independent trials.

The results describe a census of these recorded annotations under one specified sampler. No significance tests or intervals are warranted for these identities. For population inference, sample whole episodes within tasks and define the intended task mixture first. Unknown annotation errors, time alignment, authority conventions, partial epochs, other horizons, controller-specific supervision, repeated views and batch reductions remain possible differences. The 22 locally checked BodenAI episodes cannot validate the remaining physical interventions.

## How to reproduce and inspect

Use a fresh checkout and Python 3.12. Install inside an activated empty virtual environment. Only installation and the first metadata download need network access. The summary fetch checks SHA-256 digests. Reuse existing verified summaries by omitting `--download`. Choose new analysis output paths for a repeat.

```sh
python -m pip install ".[test]"
python examples/reproduce_events.py artifacts/exposure-summaries --download --output artifacts/events-study
python examples/reproduce_exposure.py artifacts/exposure-summaries --output artifacts/study.json --manifest artifacts/weights.json.gz
python examples/exposure_report.py artifacts/study.json artifacts/figures --events artifacts/events-study/events.json
python -m pytest -q -m real tests/test_events_real.py
chunkbias events artifacts/exposure-summaries --summaries --horizons 100 --widths 10 --strategy masked stop strict --objective ordinary uniform-source-actions
python benchmarks/measure_events.py artifacts/exposure-summaries artifacts/events-repeat
```

Open `artifacts/figures/training-exposure.html` or [the included report](training-exposure.html) directly. Use the timing link near the top. Try the hand-back population and fixed cohort, then set the case to 893 and compare the three filters. The frame slider, probe and selects accept keyboard input. The [browser check](../tests/check_events.js) runs in the loaded page's developer console on a fresh load. It requires no external requests. The earlier exposure report remains available by omitting the renderer’s optional event input.

For local data, `chunkbias events PATH --horizons 8 100 --max-offset 64 --bins 10 --widths 5 10 --output artifacts/local-events` uses the same validated adapters as `exposure`. Select `--summaries` only for complete inclusive annotations. Use `--flag` or `--ranges` for the corresponding original dataset conventions. The command defaults to K=100, all three filters and ordinary weighting. It supports multiple objectives, `--padding drop`, `--json` for the full study and `--csv` for paired strata. Generic local reports can include local source paths and lack revision information. Use the pinned script for portable artifacts.

```python
from chunkbias.event_exposure import EventExposure
from chunkbias.event_report import analyze_events
from chunkbias.exposure_io import load_traces
from chunkbias.rebalance import ExposurePlan

traces, provenance, warnings = load_traces("artifacts/exposure-summaries", summaries=True)
study = analyze_events(traces, horizons=[100], widths=[10], max_offset=100, bins=20)
index = EventExposure(ExposurePlan(traces, 100))
records = index.actions("masked", "uniform-source-actions")
target = next(a for a in records if a["task"] == "clean_stains_off_tabletop"
              and a["episode"] == 7 and a["frame"] == 893)
print(target)
```

The API defaults to all seven horizons, three human filters and ordinary plus four objectives. Pass `objectives=[None]` for ordinary weights alone. Stream `actions()` for individual provenance, offsets, undefined singleton positions, multiplicities, aggregate mass, boundary labels and origin diagnostics. Nearest and farthest earlier gaps exclude both human endpoints. Multiple hand-backs refer to at least one contributing masked window containing two observed returns to policy anywhere in its extent. Unknowns and clock barriers do not count as observed returns. Stop and strict count only their active uninterrupted part.

| Output | Rows | How to use it |
|---|---:|---|
| `events.json` | Full study | Versioned configuration, task identities, revision, digests, case intervals, definitions and all five tables |
| `curves.csv` | 93,240 | Select alignment, cohort and offset or zero-based bin. Compare action and run means, p10, median, p90, counts and mass |
| `paired.csv` | 7,875 | Select group and width. Use `all` for the pooled result. Counts and assigned mass have separate ratios |
| `tasks.csv` | 4,725 | One paired comparison per task and width |
| `groups.csv` | 2,520 | Original support, retained actions and runs, occurrences, earlier counts and task or stratum mass |
| `cross.csv` | 105 | One filter, horizon and objective per row. Inspect affected units, onset shares, unsupported mass and concentration |

Always filter on horizon, strategy and objective before aggregating. A blank objective means ordinary occurrence weights. Undefined ratios use JSON null or an empty CSV cell. A supported action with no earlier origins has earlier fraction zero. With zero support this fraction is undefined. `mass` sums globally normalized coefficients, independent of how a group mean is formed. The dashboard divides each displayed curve mean by 1/N, including unsupported actions in N. The raw curve thus divides mean reuse by corpus-wide mean reuse. Floating-point sums can differ from one at machine precision.

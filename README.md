# ChunkBias

ChunkBias audits **how much each predicted robot action contributes to the training loss**. It compares the same predictions across weighting rules and batch schedules, and checks whether excluded actions still appear in overlapping chunks. The audit runs offline and never edits training weights.

In a controlled LeRobot 0.7.1 PI0 update, setting every sample weight to one changed the loss from **2.166667 to 2.0** with identical errors and padding masks. One window had two valid actions and the other had four. Pooling all six errors gave the shorter window one third of the weight. Averaging the two window means gave it half. Either objective can be intentional. Check the all-ones control before attributing a change to reward scores.

`main` contains the current release candidate, [v0.3.0rc1](https://github.com/jayjoshix/ChunkBias/releases/tag/v0.3.0rc1). See the [CI changes](CHANGELOG.md) and [integration limits](docs/limitations.md#training-objective-audits).

| Research article | Live interactive report |
|---|---|
| [When every weight is one](docs/objectives.md) | [Compare training objectives](https://jayjoshix.github.io/ChunkBias/docs/objectives.html) |
| [Which actions get repeated?](docs/training-exposure.md) | [Explore training exposure](https://jayjoshix.github.io/ChunkBias/docs/training-exposure.html) |
| [One frame early, one frame late](docs/stress.md) | [Test annotation timing](https://jayjoshix.github.io/ChunkBias/docs/stress.html) |

## Check a loss in five minutes

In a Python 3.12 virtual environment, run these commands from the repository root. The examples use synthetic errors and need only NumPy and PyArrow. No model or dataset download is required.

```sh
python -m pip install .
chunkbias audit examples/objectives/two-windows.json
chunkbias audit examples/objectives/masked.json --reference pooled --candidate provided --max-occurrence-tv 0 --json
```

The first audit reproduces the two losses above. The second intentionally exits **1**. An **occurrence** is one prediction in one window. Its weight for frame 1 rises from 1/4 to 1/3 while another prediction of that frame loses the same amount. A **source-level** check sums weights by original frame and misses this change. The occurrence-level report identifies the draw, group, starting frame and prediction slot.

| Decision | Command |
|---|---|
| Did the same predictions receive the intended coefficients? | `chunkbias audit` |
| Would batching, bucketing or accumulation change them? | `chunkbias partition` |
| Can start weights exclude targets without losing other actions? | `chunkbias exclude` |
| Which actions can appear under a proposed sampler or mask? | `chunkbias exposure`, `events`, `rebalance` |
| How sensitive is supervision to timing? | `chunkbias stress` |
| Are my labels and clips valid? | `chunkbias inspect`, `validate`, `extract` |

[Five-minute walkthrough](docs/quickstart.md) · [Trace format, math and PI0 integration](docs/audit.md)

**For CI**, choose both objectives in `audit`. A `partition` check uses the recorded reduction unless you specify `--reducer`. If the trace lacks `observed`, name the reducer for any threshold. The [three-draw regression](docs/audit.md#schedule-assumptions) shows how an accidental pooled comparison can otherwise pass. Exclusion residuals use equal-window interventions. Treat exit 2 as an unverifiable check.

The optional recorder supports LeRobot 0.7.1 PI0 with explicit padding masks and one local call per update. Verification used controlled PI0 error tensors and a separate small live ACT control on recorded data, all on a single CPU process. Distributed and mixed-precision training remain unverified. Direct loss coefficients cannot establish gradient magnitude, policy quality or task success. See [scope and limitations](docs/limitations.md).

## One frame early, one frame late

Moving human-control labels one frame in either direction replaced **412,341 supervision pairs**. The late shift gave policy actions **14.84×** as many target appearances as the early shift.

![At horizon 100 both shifts replaced 412,341 pairs. Most new pairs early started under policy control and targeted a human action. Most new pairs late did the reverse.](docs/stress.svg)

A pair links a window's starting observation to one target action. We moved both the start selector and target mask on the 2,954 episodes where either shift fit. The comparison uses 100-frame forward windows and original [BodenAI](https://huggingface.co/datasets/BodenAI/RW-RL-HIL-Dataset/tree/9290f5a96dc91ea58256e81d9ce2dd9621890b51) labels as the reference. The offsets are simulated. Policy context may be useful for learning a human recovery.

[Timing article](docs/stress.md) · [Interactive pair matrices](https://jayjoshix.github.io/ChunkBias/docs/stress.html) · [Timing API and denominators](docs/stress-api.md)

## Which actions get repeated?

Across 5,829 human corrections, the last ten actions appeared as targets **7.86×** as often as the first ten. Stopping at hand-back raised the ratio to **12.00×**.

We started one 100-action window at every human-controlled frame in [BodenAI’s RW-RL-HIL-Dataset](https://huggingface.co/datasets/BodenAI/RW-RL-HIL-Dataset/tree/9290f5a96dc91ea58256e81d9ce2dd9621890b51). Each window included its start and stopped at the episode boundary. We ignored padding and masked policy actions. The comparison uses corrections of at least 20 actions so the two groups never overlap.

![Mean target appearances per action at horizon 100. Masking policy actions gives 8.45 for the first ten and 66.42 for the last ten. Stopping at hand-back gives 5.50 and 66.03.](docs/first-last.svg)

[Read the technical article](docs/training-exposure.md) · [Explore training exposure](https://jayjoshix.github.io/ChunkBias/docs/training-exposure.html)

For offline use, open [objectives.html](docs/objectives.html), [stress.html](docs/stress.html) or [training-exposure.html](docs/training-exposure.html) from the checkout. On GitHub, use **Download raw file** for the standalone HTML.

## Why the start matters

A takeover can be a target in a window that started during a *different* correction. In tabletop episode 7, the operator handed back control after frame 840 and took over again at 893. Even with 52 policy actions in between, **47 earlier starts** (794–840) reach frame 893. Its own start brings the total to 48. Stopping at hand-back leaves one.

Inside a continuous correction each new human action adds one start and at most one expires. Under this sampler, counts can only stay level or rise. The size of the difference depends on the recordings.

| What changes at horizon 100? | Measured across nine tasks |
|---|---:|
| Windows with a policy majority before masking | 256,178 of 506,832 (50.54%) |
| Policy share of all valid targets before masking | 47.09% |
| Corrections shorter than 100 actions | 45.61% of human actions → 28.97% of masked targets |
| Two largest tasks by human action count | 36.42% originally → 46.15% masked → 65.06% strictly human |

Requiring a full human window makes the two ends symmetric but excludes 231,171 human actions. With masking, every human action remains reachable. Splitting equal mass per source action across its appearances restores the original task shares by construction. See [weighting, sampler probabilities and batch reduction](docs/training-exposure.md#allocating-the-same-mass-across-repeated-targets).

## Try it locally

From the [repository](https://github.com/jayjoshix/ChunkBias) root in an activated Python 3.12 virtual environment, install from source.

```sh
python -m pip install .
chunkbias --help
```

Three human actions and a horizon of two give windows `[A,B]`, `[B,C]` and `[C,pad]`. Run this in Python without downloading data.

```python
from chunkbias.exposure import Trace
from chunkbias.models import Control
from chunkbias.rebalance import ExposurePlan

clip = Trace.from_controls(0, [Control.HUMAN] * 3, dataset="demo")
weights = ExposurePlan([clip], horizon=2).weights()
print(weights.counts)        # [1 2 2]
print(weights.mass)          # [0.33333333 0.33333333 0.33333333]
print(weights.window(0, 2))  # [0.16666667 0.        ]
```

## Reproduce the exposure and timing studies

The first command downloads nine pinned episode summaries (1.10 MB), checks their SHA-256 digests and compares counts with literal windows. No video, model or action vectors are needed. For repeats omit `--download` and choose fresh output paths.

```sh
python examples/reproduce_exposure.py artifacts/exposure-summaries --download --output artifacts/study.json --manifest artifacts/weights.json.gz
python examples/reproduce_events.py artifacts/exposure-summaries --output artifacts/events-study
python examples/exposure_report.py artifacts/study.json artifacts/figures --events artifacts/events-study/events.json
chunkbias stress artifacts/exposure-summaries --summaries --horizon 100 --shifts=-1:1 --mode coupled mask starts
python examples/reproduce_stress.py artifacts/exposure-summaries --output artifacts/timing
python examples/stress_report.py artifacts/timing artifacts/timing/report.html --svg artifacts/timing/stress.svg
chunkbias exposure artifacts/exposure-summaries --summaries --compare --horizons 100
chunkbias events artifacts/exposure-summaries --summaries --horizons 100 --widths 10
```

Compare the generated figures with [the published files](docs). The [timing study](docs/stress.md#reproduction) explains the two populations, weighted overlap and exploratory checks. The [event data dictionary](docs/events.md) explains paired counts, contributing runs and cross-intervention targets.

## Inspect a LeRobot dataset

Use an ordered **v2.1 task folder** or **v3.0 root**. The following example downloads a pinned Franka sample with two cameras. Skip the fetch if you already have it. Substitute a local path for `samples/pick` to use your own recordings.

```sh
python examples/fetch.py pick
chunkbias inspect samples/pick
chunkbias validate samples/pick
chunkbias exposure samples/pick --horizons 8 100 --length-bias
chunkbias rebalance samples/pick --horizon 100 --objective uniform-source-actions
chunkbias extract samples/pick --pre 2 --post 3 --output artifacts/pick-context
```

Extraction writes a manifest and row mappings in a new directory. [Control mappings and interval rules](docs/semantics.md) cover Boolean flags, control strings and inclusive ranges. [Export and training notes](docs/training-semantics.md) cover the optional LeRobot writer and reader. A stock loader does not apply the correction mask automatically.

## Develop and test

```sh
python -m pip install -e ".[test]"
ruff check src tests examples benchmarks
ruff format --check src tests examples benchmarks
python -m pytest -q
```

Default tests run offline. The [integration instructions](docs/dataset-investigation.md) cover optional camera, ACT and real-data checks. See also [benchmarks](benchmarks/README.md) and [alignment checks](docs/alignment-verification.md).

## Interpretation and license

Human-only starts are an experimental choice. Other samplers, time offsets and loss reductions change exposure. Counts alone cannot establish gradient magnitude, model influence, independent information, behavioral diversity or policy quality. No policy was trained or evaluated on a robot. See [limitations](docs/limitations.md) and [related research](docs/training-exposure.md#related-work-and-limits).

Original code by Jay Joshi is [MIT licensed](LICENSE). The study adapts BodenAI’s human-intervention annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Data sources and attribution](DATA_SOURCES.md) lists the revision, transformations and separate terms for external material.

# When every weight is one

**A training-objective audit for action chunks** · [ChunkBias v0.3.0rc1](https://github.com/jayjoshix/ChunkBias/releases/tag/v0.3.0rc1) · 1 January 2027

[Explore the live report](https://jayjoshix.github.io/ChunkBias/docs/objectives.html) · [Offline report](objectives.html) · [Download all 270 metadata runs](objectives.csv) · [Run the audit](quickstart.md) · [Equations and input contract](audit.md)

A reward-weighting ablation often starts with a control. Set every weight to one and confirm that the existing loss is unchanged. With a short padded window and a full window, that control can change the training objective before the first reward score enters the calculation.

We measured three choices on fixed data. Which predictions divide by a shared count? Which windows share a batch? Can excluding a starting frame also exclude its action as a target? All three questions can be answered before evaluating a policy.

## One batch, two correct means

In LeRobot 0.7.1 the [trainer](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/scripts/lerobot_train.py#L226) uses the default scalar reduction without a weighter. When a weighter returns a tensor, it requests per-example losses, multiplies them by their weights and takes a mean. The [PI0 forward](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/policies/pi0/modeling_pi0.py#L1149) uses the final padding mask in both paths.

Give both windows errors [1, 2, 3, 4]. Mask the last two positions of the first window. The pooled loss is 13/6. The mean of window means is (1.5 + 2.5)/2 = 2. Either may be the intended contract. The risk is changing both the reduction and the reward model in one experiment.

| Active mask, 1 contributes | Pooled loss | Unit weights |
|---|---:|---:|
| 1100 and 1111 | 2.166667 | 2 |
| 1100 and 1100 | 1.5 | 1.5 |
| 0000 and 1111 | 2.5 | 1.25 |
| 0000 and 0000 | 0 | 0 |
| 0101 and 1011 | 2.8 | 2.833333 |

**Controlled PI0 experiment.** We bound the installed PI0 forward to a small module with deterministic error cells in place of neural inference. The real `update_policy` and uniform weighter ran on CPU. A single-process context provided ordinary backward and SGD. The observer saw the actual weighter output once. We compared the audit dot product with the scalar and every predicted c/D with the direct derivative of that scalar with respect to its error cell. Across the controlled cases and reader panel, maximum absolute errors were 8.89 × 10⁻¹⁶ for scalars and 2.17 × 10⁻¹⁹ for cells, below the 10⁻⁶ criterion.

We also tested double and zero weights, valid-count weights that recover the pooled mean and the missing-index early return of RA-BC. The last produced unit weights on the two-window control. We did not load a reward model or test learned scores. Paired runs consumed the same CPU Torch RNG state, returned identical losses and produced bitwise-identical updated error parameters with recording on and off. The stand-in consumed random noise and time samples. These checks leave full pretrained inference and distributed execution open.

A separate boundary-heavy panel used 15 real `pick_hil` anchors. The reader supplied episode IDs, frames, actions, human flags and 50-step padding grids. With controlled binary errors marking the last ten episode targets, pooled and unit-weight losses were 0.130919 and 0.547308. For human targets they were 0.022284 and 0.010667. Applying an additional human-only mask to unit errors produced 1 and 0.066667. Only one selected window contained human targets. This deliberately extreme panel cannot estimate corpus prevalence.

## How a source-level check can pass

Two predictions of the same recorded action can have different errors. In the [masked fixture](../examples/objectives/masked.json) the four active slots have these coefficients.

| Start | Slot | Frame | Error | Pooled | Window |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 1 | 1 | 1/4 | 1/3 |
| 1 | 0 | 1 | 0 | 1/4 | 1/6 |
| 1 | 1 | 2 | 0 | 1/4 | 1/6 |
| 2 | 0 | 2 | 1 | 1/4 | 1/3 |

Each frame retains half the total weight. Moving 1/12 in each pair shifts the loss by 1/6. The exact arithmetic review oracle and production audit agree on all five examples. We also replayed their masks, errors and weights through the installed PI0 trainer.

| Example | Source TV | Occurrence TV | Change in total | Loss, pooled → supplied |
|---|---:|---:|---:|---:|
| Masked prefix | 0 | 1/6 | 0 | 1/2 → 2/3 |
| Overlapping crops | 0 | 1/6 | 0 | 1/2 → 2/3 |
| Repeated draw, 0 and 2 | 0 | 1/2 | 0 | 1/2 → 1 |
| Double all weights | 0 | 0 | +1 | 1/2 → 1 |
| Equal control | 0 | 0 | 0 | 1/2 → 1/2 |

Source TV identifies redistribution across recorded actions. Occurrence TV detects changes within their different contexts. Scale catches common multipliers. The difference between the two TVs quantifies cancellation. Use the [exact failing example](audit-failure.json) to inspect the first changed prediction.

## Simulated episode boundaries

We replayed 120 episode lengths from [three pinned sources](../examples/objectives/lengths.json). For each dataset and Python `Random` seed 42–51 we shuffled every start once, retained complete batches and used offsets 0 through H−1. The final ten *targets* in each episode define the focus. Half and zero change only the final ten *start weights*. We averaged each seed's normalized share separately.

| H 50, batch 32 | Pooled | Window | Half | Zero | Zero absolute mass | Zero total |
|---|---:|---:|---:|---:|---:|---:|
| SO-101, 7,935 frames | 7.54266% | 16.75897% | 14.05189% | 11.16282% | 0.104596 | 0.937007 |
| ALOHA tape, 35,000 | 1.49971% | 3.80034% | 3.10820% | 2.40602% | 0.023717 | 0.985713 |
| Dual-arm packing, 27,406 | 0.75291% | 1.94131% | 1.58238% | 1.21159% | 0.011216 | 0.992706 |

The new replay computes remaining-length intersections and uses the production schedule kernel. We compared all ten original output fields across three datasets, three horizons (10, 30, 50), three batch sizes (1, 8, 32) and ten seeds. Maximum absolute difference from the supplied explicit-grid replay was 4.45 × 10⁻¹⁶ or less. The six supplementary ten-seed TV comparisons agreed to their nine displayed decimal places. On SO-101, pooled versus unit weights gave mean occurrence TV 0.128632, source TV 0.115117 and a hidden difference of 0.013515.

**SO-101 trainer check.** Seed 42 drops 31 starts, leaving 247 batches of 32. Binary error cells marked the last ten targets. Both training branches reproduced the replay, averaging 0.07536897253 and 0.16785909322. The maximum cell error was zero. Masks came from lengths, with no sensor data or pretrained model. The measured scalar depends on the chosen errors.

## Live ACT control

The [ACT control](../examples/verify_act.py) is a separate test of recording during real parameter updates. It uses 32 original `pick_hil` starts without replacement, Torch seed 19, H 50 and four groups of eight. Each clamped action was checked against Parquet. Two identical randomly initialized policies took four SGD steps at 0.001 on raw states and a dummy environment feature. Each had one encoder and decoder layer, width 16, no VAE, images or dropout.

The recorder retained detached predictions to recover the direct L1 scalar. Two loader passes produced identical orders, losses, final parameters and final Python, NumPy and CPU Torch RNG states. The largest scalar discrepancy was 1.24 × 10⁻⁷. We observed 1,049 of 1,863 source actions. The actual human share was **44.9061%**. Equal-window replay on these same draws gave **38.6875%**, source TV 0.129750 and occurrence TV 0.130946. The second rule was evaluated offline. There is no ACT sample-weight adapter in this experiment.

## Scheduling can move weight without changing starts

We used the nine [BodenAI summaries](../DATA_SOURCES.md), treating the complement of the declared intervention intervals as policy. H 100 starts at each human frame. Every human target within that forward horizon qualifies, including actions from a later intervention. We counted 506,832 starts and 26,470,975 eligible pairs before dropping draws. A short run has fewer than 100 contiguous human frames. The tail is the final ten frames or the entire run when shorter.

For each NumPy `default_rng` seed 42–51 we retained 506,816 shuffled draws and split each block of 32 into equal local groups. Every local valid mean received equal outer weight. A separate artificial schedule stably sorted the retained draws by valid count before grouping.

| Local size | Short, shuffled | Short, sorted | Tail, shuffled |
|---:|---:|---:|---:|
| 32 | 29.4262% | 45.4304% | 15.1215% |
| 16 | 29.8922% | 45.4304% | 15.3987% |
| 8 | 30.8829% | 45.4304% | 16.0115% |
| 4 | 33.0863% | 45.4305% | 17.5177% |
| 2 | 37.7773% | 45.4305% | 21.7114% |
| 1 | 45.4305% | 45.4305% | 32.2809% |

Splitting to singletons adds 16.0043 percentage points to short-run share. Equal-window averaging already gives 45.4305% across these equal-size schedules. Weighting each local valid mean by its fraction of the update's valid counts recovers the unsplit mean. All 120 schedule rows matched the supplied study within 2.78 × 10⁻¹⁶. Sorting changes update membership. No optimizer dynamics were simulated.

## A veto and its cost

Mark the final ten human frames of every run or the whole run if shorter. This artificial set of 63,601 targets tests an exclusion rule. It implies no recommendation about real corrections. Use all starts with no drop and equal window coefficients. Zero-weight samples stay in the denominator.

| Horizon | Marked share originally | After zeroing marked starts | Marked rows still hit | Safe starts | Other rows lost |
|---:|---:|---:|---:|---:|---:|
| 10 | 17.9984% | 6.2366% | 55,737 | 388,371 | 2,399 |
| 50 | 30.0900% | 20.2473% | 61,946 | 200,312 | 70,537 |
| 100 | 32.2808% | 23.5860% | 62,002 | 80,709 | 210,656 |

At H 100, zeroing marked starts leaves absolute unwanted mass 0.206263 and total 0.874513. Under nonnegative start weights, exact exclusion forces every overlapping start to zero. Even using all safe starts retains only **232,575 of 443,231** desired actions with scale 0.159242. Direct target masking retains all desired actions and 449,383 nonempty draws with scale 0.886651. At H 10 the collateral loss is below 1%. All integer counts in the 12 rule and horizon combinations matched the review inputs. The largest difference in floating-point measurements was below 1.2 × 10⁻¹⁵. See [the support proof](audit.md#exclusion-certificate).

## Why a smaller discrepancy is not a policy ranking

We repeated the exploratory ridge control on a separate 18-episode, 5,133-row SO-101 toy sample. Hold out episode number modulo six, standardize on the training fold, fit a linear map with intercept at each of 50 offsets and use ridge 10⁻⁶. Global valid and window objectives each have unit total coefficient. Mean standardized error over all valid test positions was 0.55458 versus 0.55372. Tail error fell from 0.50240 to 0.48810, while immediate error rose from 0.06827 to 0.06898. Predicting the current state as action gave tail error 0.50864. All 18 method and fold rows agreed with the supplied results within 1.2 × 10⁻¹⁶. These small, correlated, state-only comparisons provide no closed-loop evidence.

## Reproduction

Run from the checkout root with Python 3.12. Use fresh output directories. The first replay needs no external files beyond this checkout.

```sh
python -m pip install -e ".[test]"
python examples/reproduce_objectives.py artifacts/metadata
python -m pytest -q
```

The following commands fetch missing pinned summaries, verify their digests and generate the complete replay and offline report. Omit the first command if you already have those summaries.

```sh
python examples/reproduce_exposure.py artifacts/exposure-summaries --download --output artifacts/exposure-input-check.json
python examples/reproduce_objectives.py artifacts/objectives --summaries artifacts/exposure-summaries
python examples/objective_report.py artifacts/objectives artifacts/objectives/report.html
```

Open the generated file directly. Its measurements are embedded. To preserve the companion links, put it beside this article in `docs`. Compare `replay.csv` with [the reference table](objectives.csv). Its `ones` and `zero` TV columns compare each supplied rule against pooling. `results.json` contains the per-seed schedules, support certificates and controlled slot listings.

For framework checks, install `.[export,test]` in the isolated environment, adding `-c constraints-windows-py312.txt` on Windows. The PI0 command without `--pick` needs no recordings. For the other commands fetch missing samples once.

```sh
python examples/verify_pi0.py
python examples/fetch.py pick toys
python examples/verify_pi0.py --pick
python examples/verify_act.py
python examples/verify_ridge.py
```

The scripts assert agreement before printing results. Use ordinary Python with assertions enabled. See [real-data suite setup](dataset-investigation.md) for additional fixtures. Local verification used CPython 3.12.5, NumPy 2.2.6, PyArrow 26.0.1, Torch 2.11.0 and LeRobot 0.7.1 on Windows CPU. Five installed source hashes reported by the PI0 script matched the supplied package. [Performance notes](../benchmarks/README.md) include timing, memory and recorder overhead.

The original research and review results were available before this reproduction. These are engineering checks on selected examples. No new dataset collection, independent team deployment or robot rollout was performed. [Data credits and transformations](../DATA_SOURCES.md) · [Limitations](limitations.md)

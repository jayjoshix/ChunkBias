# Timing stress API and data dictionary

[Study and assumptions](stress.md) · [Offline report](stress.html) · [Engine](../src/chunkbias/stress.py)

## Inputs

```sh
chunkbias stress samples/pick --horizon 100 --shifts=-5:5
chunkbias stress artifacts/exposure-summaries --summaries --horizon 100 --shifts=-1,0,1 --mode coupled mask starts --json
chunkbias stress artifacts/exposure-summaries --summaries --mode coupled mask starts takeover handback resize jitter --thresholds 0.005 0.01 0.02 0.05 0.1 --seed 0 --output artifacts/my-grid
```

The command reads complete LeRobot episodes or Boden-style episode summaries. Use `--flag NAME` or `--ranges` as in [control mapping](semantics.md). The latter confirms inclusive ranges and a policy complement. With `--summaries` every summary is used, regardless of available frame shards. Only the [study reproducer](../examples/reproduce_stress.py) authenticates the nine pinned inputs and sets the portable dataset identifier and revision.

```python
from chunkbias.exposure_io import load_traces
from chunkbias.stress import analyze_stress, reverse_stress

episodes, provenance, warnings = load_traces(
    "artifacts/exposure-summaries", summaries=True, require_separated=True
)
study = analyze_stress(
    episodes, [1, 100], modes=["coupled", "mask", "starts"], shifts=[-1, 0, 1]
)
crossings = reverse_stress(study["rows"], thresholds=[0.01, 0.02])
```

Supply one `Trace` per original (dataset, revision, task, episode number) with a unique key and start offset zero. The analyst must ensure upstream completeness. Unknown authority, duplicates, fragments and explicit clock breaks raise errors. Use `require_separated=True` when loading inputs for stress so adjacent declared ranges fail before projection to a binary mask, including summaries without segment IDs. A bare binary trace only encodes maximal contiguous human runs. Numeric changes of row-level segment IDs do not define takeovers.

The default experiment moves both selectors, with horizons 1, 8, 16, 32, 64, 100 and 128. Both `--horizon` and `--horizons` accept one or more positive integers. Shifts default to −5 through +5 inclusive. Use an equals sign for negative ranges or comma lists. Units are integer frame offsets. Every episode contributes at most one window per chosen start. Only real frames inside the same episode contribute. A later intervention can be reached.

## Modes and population

For original human mask H and correction [a,b), construct changed mask C from the following half-open intervals. S selects starts and M selects targets. Zero always gives identity.

| Mode | Changed interval | S | M |
|---|---|---|---|
| `coupled` | [a+d,b+d) | C | C |
| `mask` | [a+d,b+d) | H | C |
| `starts` | [a+d,b+d) | C | H |
| `takeover` | [a+d,b) | C | C |
| `handback` | [a,b+d) | C | C |
| `resize` | [a−d,b+d) | C | C |
| `jitter` | [a+x,b+y) | C | C |

Jitter draws independent discrete offsets for the two boundaries of each run. With radius r=abs(d), a random quantile u gives floor((2r+1)u)−r, reflected in sign for negative d. The same quantiles are reused across radii. The negative arm is a reflected replicate, so interpreting signs as uniformly early or late would be misleading. Python's `random.Random` uses a JSON string of [seed, dataset, revision, task, episode] for each episode and draws two quantiles per run in order. Reordering inputs does not change draws. Relocating an unpinned local dataset can change its path-based identity. Change the seed for additional replicates and recheck the eligible population.

A boundary outside [0,n], a nonpositive length, or a stop meeting or passing the next start invalidates the **whole episode for every requested mode and shift**, including zero. This preserves a single comparable population. No wrapping, clipping of annotations, merging, removal of individual runs or redrawing occurs. One-frame runs are allowed if all changes preserve them. Episodes without original human runs have no eligible starts under these perturbations and are reported separately. If nothing remains, counts are zero and affected fractions undefined. Restrict the requested grid to study a less selected population. A zero-only call gives the unperturbed active population.

## Report and denominators

The Python result and `--json` contain settings, population, rows, paired and reverse. The CLI adds input provenance and warnings. `--csv` streams scenario rows. `--output` creates a new directory outside the input with `stress.json`, `population.csv`, `rows.csv`, `paired.csv` and `reverse.csv`. Use JSON for full configuration. Paths can appear in generic reports. Fractions run from 0 to 1. Undefined metrics use JSON null and blank CSV cells. Counts remain available even if no target is reachable.

Population tables have two distinct uses. Within one scope, sum `eligible` and `excluded` rows to recover the original totals. Each excluded episode appears once, with a combined reason such as `collapsed+collision`. The additional `invalid` rows diagnose failures for individual settings. They can repeat across settings and must be kept out of the partition sum. All include episodes, frames, human actions and original runs. Task scope groups by dataset, revision and task folder. Pooled values include each task once.

Each scenario row uses the unshifted reference on the same episodes even if zero was omitted. An occurrence is a (source episode, start, target) triple. Let B be the reference set and A the stressed set. Let c₀ and c count occurrences by target frame on the same original frame universe, with zeros for unsupported frames.

| Field | Meaning |
|---|---|
| `episodes`, `frames`, `human`, `runs` | Eligible episode count and original frame, human frame and correction counts |
| `selected`, `included`, `excluded` | Size of M, policy frames in M and human frames outside M, including unreachable actions |
| `windows`, `added`, `removed` | Size of S, starts in S outside H and original starts missing from S |
| `empty`, `empty_rate` | Starts with no retained target and their fraction of all stressed starts |
| `baseline`, `retained`, `shared` | Sizes of B, A and their intersection |
| `introduced`, `symmetric_difference` | retained − shared, and introduced + lost |
| `pair_retention`, `turnover`, `jaccard` | shared / baseline, symmetric_difference / (baseline + retained), and shared / (baseline + introduced). This symmetric turnover equals loss when the two totals match |
| `new_hh`, `new_hp`, `new_ph`, `new_pp` | Exclusive introduced pairs. First letter gives original control at the start, second at the target. H means human and P means policy. HH is zero since the baseline contains every eligible HH pair |
| `policy_start_pairs`, `incorrect` | PH + PP and HP + PP. These count occurrences. One policy start may contribute many pairs |
| `policy_start_share`, `policy_target_share`, `both_policy_share`, `either_policy_share` | Divide PH + PP, HP + PP, PP and PH + HP + PP respectively by introduced. Undefined if no new pairs |
| `lost_start_only`, `lost_target_only`, `lost_both` | Exclusive losses of eligibility at only the start, only the target, or both. Their sum is lost. There are no other changing constraints |
| `occurrence_overlap`, `window_overlap`, `source_overlap` | Sum over shared pairs of the lesser normalized objective weight in the two arms, comparing each with baseline. Undefined if either has zero mass |
| `incorrect`, `occurrence` | Policy occurrences in A and their fraction of retained pairs |
| `lost`, `loss` | Missing original human pairs, baseline − shared, and that count divided by baseline |
| `omitted`, `added_human` | Baseline occurrences whose target left M, and stressed human pairs absent from B. Retained = baseline − lost + added_human + incorrect |
| `exposed`, `policy_exposed`, `unreachable` | Distinct targets with c>0, policy subset of those, and selected − exposed |
| `source` | policy_exposed / exposed. Give each reachable selected action one unit split over its c appearances |
| `window_bad`, `window` | Sum of policy fractions within nonempty windows and this sum divided by windows − empty. Empty windows receive no mass |
| `covered`, `coverage`, `coverage_loss` | Original runs with at least one exposed original human action, covered / runs and (runs − covered) / runs |
| `action_coverage` | (exposed − policy_exposed) / human |
| `less`, `more` | Distinct frames with c below or above c₀ |
| `decrease`, `increase` | Sum of positive decreases and positive increases in counts by frame. Changes can cancel at a frame even when the contributing starts differ |
| `tv` | Half the sum of absolute differences between c₀/baseline and c/retained in that scope. Pooled TV uses pooled denominators |
| `before_share`, `after_share` | Scope's baseline and retained occurrence counts divided by the respective pooled totals |
| `task_tv` | Half the sum of absolute task share differences, a pooled value repeated on each row |

Paired rows compare +d with −d at matched magnitudes, reporting their ratio and the signed difference in the field's original units (counts or fractions). A zero denominator gives an undefined ratio. Reverse rows scan each direction separately over observed nonzero shifts. `tested` counts settings, `defined` counts valid denominators. A null shift/value means no observed strict exceedance. Reuse `reverse_stress` with rows from one study to test new fractional thresholds without rerunning the sampler. The thresholds are illustrative research choices.

## How the accounting works

Sorted frame coordinates preserve elapsed frame distances and both episode limits. A backward prefix difference counts starts that reach each target. A forward difference counts targets per start. Intersecting the two start masks and the two target masks counts shared pairs. The engine independently reconciles forward and backward totals. It also counts omitted targets from omitted starts to separate joint losses.

For equal windows let N be the number of nonempty starts, m the target count at a particular start and q the number shared there. Its contribution to overlap is q / max(N₀m₀, N₁m₁) when q is positive. For equal reachable sources use exposed action counts for N and multiplicities per target for m. For occurrences the overlap is shared / max(baseline, retained) when both are nonzero. The pooled calculation uses global normalization throughout.

Given F input frames, R original runs, D mode/shift combinations, K horizons and U frames in the union of original and perturbed masks, the initial eligibility pass takes O(F + DR). Each setting builds its grid in O(F + R), then takes O(U log(U+1)) per horizon for bounded searches and O(U) reductions. The engine holds inputs, one grid and horizon at a time, plus output tables. Working space excluding inputs and outputs is O(R + U + longest episode length). No pair matrix is required. The pinned reproducer also writes exploratory `boundary_groups` for the paired comparison to its JSON. Its separate interval check and literal oracle are outside the production benchmark.

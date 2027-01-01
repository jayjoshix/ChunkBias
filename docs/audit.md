# What the audit verifies

[Quickstart](quickstart.md) · [Interactive examples](objectives.html) · [Reproduction](objectives.md)

A trace records the final temporal loss inputs on a fixed sequence of draws. Replaying reductions on one trace holds contexts, masks and draw multiplicities fixed. A changed sampling law needs its own trace. Do not attribute differences between unpaired traces to a reducer.

## Input contract

The JSON form has one registry and a list of local reduction groups. Each group is a nonempty list of draws, in loader order. Here the intended per-slot coefficients are explicit and all sample weights are one.

```json
{
  "schema": "chunkbias.trace/1",
  "dimensions": 2,
  "lengths": {"a": 3},
  "origins": {"a": {"dataset": "demo", "revision": "snapshot-1", "task": "", "episode": 7}},
  "focus": [["a", 2]],
  "groups": [[
    {"source": "a", "start": 1, "ids": [1, 2], "mask": [true, true], "weight": 1, "errors": [1, 2], "explicit": [0.25, 0.25]},
    {"source": "a", "start": 2, "ids": [2, 2], "mask": [true, false], "weight": 1, "errors": [4, 0], "explicit": [0.5, 0]}
  ]]
}
```

* `lengths` maps a nonempty string to one positive original episode length. Use one key for all copies of an origin. An optional `origins` registry must cover every key with a unique dataset, immutable revision, task folder and original episode tuple. Local-only keys support small examples. `--require-provenance` rejects them. Identity and revision accuracy are caller assertions. ChunkBias rejects missing fields and obvious moving references but cannot authenticate a dataset snapshot.
* `start` and `ids` are original zero-based frames in the named episode. A repeated endpoint retains its ID. A genuinely unmapped inactive pad may have a null ID. No active ID may be null. The final `mask` has exactly one Boolean per ID, true for active. Optional integer `offsets` record requested lags, defaulting to slot indices. Never infer lag from a clamped frame ID. The draw ID is its zero-based global ordinal in the supplied stream, even for repeated starts. Within a draw, slot index is unique.
* `dimensions` is the fixed positive action dimension after truncation. Omitting it declares per-time means with unknown fixed D. No variable per-cell masks, continuous target mixtures or learned weight derivatives are modeled.
* Provide each optional field `weight`, `errors` or `explicit` on all draws or none. A weight is a detached finite nonnegative scalar actually used by the trainer. Omit it for the scalar branch. No supplied-weight comparison is created in that case. Errors are finite per-time means across D and enable direct scalar checks. Explicit coefficients are nonnegative, zero on inactive slots and applied locally before outer scaling. They receive no automatic normalization or extra sample weight.
* `focus` is an optional list of distinct [source, frame] pairs. Expand interval annotations into these exact frame IDs before recording. An omitted or empty region has zero mass. A focus gate requires a nonempty region.
* `scales` can supply one absolute finite nonnegative scalar per group. Otherwise each group has weight 1/G. Record actual reduction units and declare the outer multiplier. Do not infer accumulation factors from effective batch size. Unknown fields and duplicate JSON keys are errors.
* `observed` can name the reduction actually used. The PI0 recorder sets `pooled` or `provided` according to the branch observed. Imported or simulated examples with no recorded branch leave this field null in the report. Comparing two rules alone makes no claim about which ran.
* For `.ndjson` or `.jsonl` files, put the same header without `groups` on line one and add a positive `group_count`. Write one group array per subsequent line. A truncated or extended stream fails verification. JSON objects without a schema follow this same version for compatibility with the research fixtures.

## Direct coefficient arithmetic

In group g let B be its draw count, mᵢⱼ the final active bit, vᵢ = Σⱼ mᵢⱼ, V = Σᵢ vᵢ and a the declared outer scalar. Each cᵢⱼ multiplies one temporal error eᵢⱼ. The derivative with respect to each unreduced error cell is cᵢⱼ / D for an arithmetic dimension mean.

| Objective | cᵢⱼ |
|---|---|
| `pooled` | a mᵢⱼ / max(1,V) |
| `window` | a mᵢⱼ / (B max(1,vᵢ)) |
| `provided` | wᵢ times the window coefficient |
| `explicit` | a times the declared local coefficient |

An empty draw stays in B. An empty group of valid targets contributes zero. With V positive, supplying wᵢ = B vᵢ / V reproduces pooled coefficients. This is a mathematical control. The auditor never changes weights.

The scalar is Σ cᵢⱼ eᵢⱼ over all groups. Total scale C is Σ cᵢⱼ. A focus region receives its raw sum and its share of C. For each pair form p and q by dividing each occurrence coefficient by its own objective total. Let d = q − p and r(o) be the original source row for occurrence o.

```text
occurrence TV = ½ Σ_o |d_o|
source TV     = ½ Σ_t |Σ_{o with r(o)=t} d_o|
hidden TV     = occurrence TV − source TV
scale delta   = candidate total − reference total
```

The triangle inequality gives source TV ≤ occurrence TV. The gap is the normalized redistribution that cancels on aggregation. If either total vanishes, both TVs and the gap are null. A zero-total arm also has null focus share. Raw scale remains defined. TV bounds the change in normalized weighted mean error when every error lies in [0,1]. Choosing error one on positive differences and zero elsewhere attains the bound. There is no such bound for arbitrary unbounded errors.

With detached coefficients, a parameter gradient sums coefficient-weighted derivatives of occurrence errors. Those derivatives can vary by context, cancel or align. Even matching a particular scalar does not establish coefficient equality. Coefficient equality does not validate an auxiliary loss, model, optimizer or rollout.

## Reading and gating the output

```python
from pathlib import Path
from chunkbias.audit import audit, read_trace

with read_trace(Path("examples/objectives/masked.json")) as trace:
    report = audit(trace)
print(report["comparisons"]["pooled_to_provided"])
```

`chunkbias.audit/1` compares every available pair. The comparison key fixes the sign convention. Each reports the first changed raw slot and up to five source deltas ordered by absolute normalized change. `group_sha256` fingerprints the ordered group content and scales, excluding the registry. It is diagnostic only. Use `audit(trace, emit=callback)` or `--slots FILE` to inspect every occurrence. Slot records include the original source tuple if available, group, sample, draw, start, slot, offset, frame, active bit, sample weight, denominators and coefficients. Keep these files private when they contain sensitive identifiers.

Absent rows never appear in any slot. Inactive-only rows appear solely under a false mask. Active rows can receive zero total weight in a particular objective. These three categories form its unsupported rows on this trace. A source can have some zero-weight occurrences and still receive positive mass. This is why the report separately counts zero-weight active slots.

`--reference` and `--candidate` explicitly choose the contract. Use `--max-source-tv`, `--max-occurrence-tv`, `--max-scale-delta` and `--max-focus` independently. The scale gate compares absolute difference. The focus gate checks candidate share. Limits are inclusive. Floating-point operations can introduce roundoff. Choose a nonzero tolerance for near-equality. Exit codes are 0 for completed diagnostics or passed checks, 1 for a violated limit and 2 for a malformed or unverifiable request. A report with a null statistic is usable unless a requested check needs that statistic.

NDJSON auditing consumes one group at a time. For N slots, U encountered source rows and K distinct active coefficient tuples, time is O(N) for fixed objective count and memory is O(U + K + largest group + registry). Continuous weights or unique explicit coefficients can make K large. JSON input loads the full file. Partition comparisons materialize draws and exclusion stores active IDs. The interval certificate avoids materializing dense windows.

## Observe LeRobot 0.7.1 PI0

Install `.[export]` in an isolated environment. Use [the Windows constraints](../constraints-windows-py312.txt) on Windows. The following insertion assumes a single-process trainer using the stock PI0 forward, one local group per optimizer update, equal outer means and a loader configured to fetch `frame_index` on the same offsets as `action`. Keep the metadata out of model inputs if your preprocessor expects that.

```python
from chunkbias.audit import audit
from chunkbias.lerobot import PI0Recorder, SourceMap
from lerobot.scripts.lerobot_train import update_policy

mapping = SourceMap(dataset_root)
# For a v0.2 export use SourceMap(export_root, original=original_root).
recorder = PI0Recorder(mapping.lengths, origins=mapping.origins,
                       dimensions=policy.config.output_features["action"].shape[0])
for raw in loader:
    rows = mapping.rows(raw)
    batch = preprocess(raw)
    with recorder.observe(policy, rows, sample_weighter) as observed:
        update_policy(metrics, policy, batch, optimizer, grad_clip_norm,
                      accelerator, sample_weighter=observed)
report = audit(recorder.trace)
```

`SourceMap` uses v0.2 validation and lineage. It expects dense, chronological, unfiltered loader episode/index coordinates, a contiguous forward grid and aligned Boolean action and frame padding. It maps clip-local positions before aggregation. If preprocessing changes order or slot topology, apply the identical permutation and offsets to the parallel IDs. Refuse ambiguous maps. Verifying shapes alone cannot detect silent reordering.

The context installs one temporary forward pre-hook and wraps the existing weighter once. It accepts `None` for the scalar branch, snapshots the actual weights and final `action_is_pad` bits, and removes its hook even on exception. It rejects branch changes within one trace. It requires explicit padding, including an all-false mask for fully valid batches. A failure in recording can interrupt the caller. Use a short diagnostic run. For long runs pass `emit=write_group` to the recorder to consume one completed group at a time instead of retaining it. Write the header and true group count separately. The callback runs after the update, so a write failure does not undo that update.

See [the runnable PI0 verification](../examples/verify_pi0.py) and [live ACT control](../examples/verify_act.py). No PI05, RTC, newer padding conventions, distributed hooks, AMP or hidden mask reconstruction is supported. Use an explicit trace when all required inputs are available. Otherwise report the recipe as unverifiable.

## Schedule assumptions

The CLI and Python API select the same reducer for both schedules. The output keeps the original `observed` label, the tested rule in `schedule.reducer` and the choice in `schedule.reducer_source`. The CLI gate uses the tested rule as `check.reference`.

| Trace or request | Tested rule | CI behavior |
|---|---|---|
| Recorded `pooled`, `window` or `provided` | The recorded rule | Compare that rule against its regrouped coefficients |
| Missing `observed` | Pooled for API diagnostics and the ungated CLI | Supply `--reducer` for a threshold or receive exit 2 |
| Recorded `explicit` | No general regrouping formula | Automatic selection fails |
| Explicit `--reducer` or Python `reducer=` | The requested counterfactual on both schedules | Applies even when the recorded rule differs |

Only `pooled` supports `--outer valid`. A provided-weight replay needs a detached weight on every draw. An override cannot repair malformed recorded data. Use each contract option once. A CLI syntax error exits 2 and prints usage on stderr.

In the [three-draw regression](../examples/objectives/weighted-split.json), the active counts are 1, 1 and 2. A final partial update splits into local groups of two draws and one draw. With unit sample weights the four original coefficients are (1/3, 1/3, 1/6, 1/6). After the split they are all 1/4. Half the absolute differences sum to 1/6. Pooling gives 1/4 everywhere on both schedules and would pass the wrong check. See the [two commands](quickstart.md#3-change-the-schedule-on-the-same-draws).

`chunkbias partition` compares one reducer on the recorded groups and a schedule built from the same ordinals. Choose `--batch-size` draws per update and `--accumulation` local groups per full update. The former must divide evenly by the latter. Keep the final short update and any smaller local group. `--bucket` stably sorts all draws by valid count before grouping. The report retains original draw IDs and includes the changed group in its example.

Every update receives 1/U across U updates. `--outer mean` averages its actual local means. `sum` sums them. For pooled valid targets only, `valid` uses each local valid count divided by its update's valid count. This cancels the local denominator and recovers the update-wide pooled mean, including when some groups are empty. A completely empty update contributes zero. With equal local sizes, equal outer means and fixed update sizes, window averaging is invariant to regrouping. These are coefficient counterfactuals, with no predictions about future parameter states.

## Exclusion certificate

`chunkbias exclude TRACE ROWS` accepts a JSON array of source/frame pairs. It replaces sample weights with unit weights for the baseline and compares zeroing marked starts, keeping safe starts and masking marked targets directly. All arms use equal-window means with the original outer scales and sample counts. Direct masking recomputes vᵢ. The residual check uses the normalized marked share after zeroing marked starts.

The output names the recorded objective, the tested `window` reducer and whether sample weights or explicit coefficients were replaced. For `--max-residual`, add `--unit-windows` to confirm this replacement if the recorded rule differs from `window`, or if an unlabelled trace carries weights or explicit coefficients. Otherwise the CLI exits 2. For example, on the four-draw veto fixture, assigning weight 6 to start 0 and 1 elsewhere gives a weighted residual of 3/8. The unit-window experiment gives 1/6. The latter cannot certify that the former stays below 20%.

Let Aₜₛ be the nonnegative baseline coefficient on target t accumulated across every draw sharing original start s. For forbidden rows F and nonnegative start weights w, unwanted mass is Σₛ wₛ Σₜ∈F Aₜₛ. Every term is nonnegative. Zero mass therefore forces every start with a positive forbidden entry to zero. Assigning positive weights to all remaining starts attains the largest possible support. The desired rows outside this union but supported by direct masking are exactly the collateral loss. The trivial all-zero vector can always remove everything. Here `feasible` means removing all forbidden mass **while retaining every previously reachable desired row**. Previously unsupported rows are separate.

By default the result is conditional on the observed draws. `--complete` is your assertion of exhaustive sampler support and all relevant eligibility masks. It enables `--max-collateral`. The program cannot infer completeness from counts. `--max-residual` can also check a partial trace. The result says nothing about gradient flow through other tokens or losses.

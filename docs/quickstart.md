# Five minutes to check a training objective

Start in the repository root with an activated Python 3.12 environment. The examples use synthetic errors. No model or dataset download is needed.

## 1. Decide what should stay fixed

Suppose a reward-weighting experiment should reproduce the existing pooled valid-action loss whenever all weights are one.

```sh
python -m pip install .
chunkbias audit examples/objectives/two-windows.json
```

The first window contains errors 1 and 2. The second contains 1, 2, 3 and 4. Pooling gives 13/6. Averaging the two window means gives (1.5 + 2.5)/2 = 2. Both branches ignore the same padding. On this batch the two objectives differ before any reward scores enter.

## 2. Catch a difference that disappears by source

```sh
chunkbias audit examples/objectives/masked.json --reference pooled --candidate provided --max-source-tv 0
chunkbias audit examples/objectives/masked.json --reference pooled --candidate provided --max-occurrence-tv 0 --max-scale-delta 0 --json
```

The first check passes. The second intentionally exits 1. In [the failure report](audit-failure.json), look at `check.example`. Group 0, draw 0, start 0, slot 1 predicts original frame 1. That prediction gets 1/4 versus 1/3. A different prediction of frame 1 loses the same amount. Source TV is zero and occurrence TV is 1/6.

Run `chunkbias audit examples/objectives/scale.json` to see why absolute scale deserves its own check. Both TVs are zero while total weight doubles. Try `equal.json` for a passing control. For measured floating-point traces choose explicit tolerances that fit your precision.

## 3. Change the schedule on the same draws

```sh
chunkbias partition examples/objectives/two-windows.json --batch-size 2 --accumulation 2 --outer mean
chunkbias partition examples/objectives/two-windows.json --batch-size 2 --accumulation 2 --outer valid --reducer pooled --max-occurrence-tv 1e-12
```

The first command averages two local means equally. The second weights them by their valid counts to recover the original pooled objective. Neither command modifies a sampler or runs an optimizer.

This fixture has no recorded reduction, so the threshold check names one. For a trace recorded with weights, try the following commands. The first intentionally exits 1 and the second exits 0.

```sh
chunkbias partition examples/objectives/weighted-split.json --batch-size 4 --accumulation 2 --outer mean --max-occurrence-tv 0
chunkbias partition examples/objectives/weighted-split.json --batch-size 4 --accumulation 2 --outer mean --reducer pooled --max-occurrence-tv 0
```

The passing command asks a different question. It compares pooling on both schedules. Only the first tests the recorded weighted objective.

## 4. Try a target veto

```sh
chunkbias exclude examples/objectives/exclusion.json examples/objectives/forbidden.json --complete
```

This fixture enumerates every start. Frame 1 still gets 1/6 of the remaining weight when only start 1 is disabled. Exact exclusion forces starts 0 and 1 off, costing frame 0. Direct masking retains all three desired frames. Omit `--complete` for an ordinary sampled trace.

## 5. Take it to the trainer

Use the [trace and PI0 guide](audit.md) to record final masks and already-computed weights. Run `chunkbias audit trace.ndjson --require-provenance --slots predictions.ndjson --json` to keep a lossless slot listing in a new file. Output includes inactive copies. Check source IDs before sharing it.

For CI, exit 0 means a diagnostic completed or every requested limit passed, 1 means a numeric limit failed, and 2 means the request cannot be verified. On a zero-total trace a gated normalized TV is undefined and returns 2.

[Interactive examples](objectives.html) · [Measurements](objectives.md) · [Supported scope](limitations.md)

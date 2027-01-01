# Sequential CPU measurements

## Objective audit development measurements

These newer Windows CPU observations use Python 3.12.5, NumPy 2.2.6 and a fresh process per run. They include construction of each synthetic group, validation, fingerprinting and all three pairwise comparisons. They exclude interpreter startup, imports from the timer, optional slot emission and file I/O. Peak process working set includes imports. Other verification jobs ran concurrently, so the times are indicative.

| Batch 32, horizon 50, 1,024 possible source rows | Slots | Wall s | Peak MiB |
|---|---:|---:|---:|
| 256 groups, unit weights | 409,600 | 7.91 | 34.89 |
| 256 groups, distinct sample weights | 409,600 | 6.79 | 36.07 |
| 1,024 groups, unit weights | 1,638,400 | 37.58 | 34.82 |

```sh
python benchmarks/measure_audit.py
python benchmarks/measure_audit.py --unique
python benchmarks/measure_audit.py --groups 1024
```

The streaming path retains a coefficient histogram and source totals. Unique coefficients increase memory. Increasing repetition on a fixed registry does not require keeping past batches. The bulk [research replay](../docs/objectives.md#reproduction) uses count arrays and compressed target intervals. The metadata, 120 schedule rows and 12 exclusion scenarios together took 56.87 s with peak working set 141.98 MiB, including imports and writing the study files.

The [PI0 verification](../examples/verify_pi0.py) reports paired unrecorded and recorded seconds. Across 494 controlled CPU updates per arm (247 batches × two reductions), calls to the trainer took 1.22 s without the observer and 5.76 s with it. The timed region includes hook setup, metadata validation and capture, excluding model construction and subsequent offline auditing. The model returned controlled error tensors. Real device synchronization costs, pretrained inference time and distributed throughput remain unmeasured.

## Dataset processing

Two passes on Windows x64, Intel Core i5-8350U, CPython 3.12.5, local disk, LeRobot 0.7.1, PyAV 15.1.0. Each call ran in a new Python process. The order was inspect, validate with headers, manifest, export, verify on pick, then the same on takeover, repeated once. No benchmark jobs overlapped. Other system load and filesystem caching were uncontrolled. Two observations cannot establish sustained throughput.

[measure.py](measure.py) starts timing after ChunkBias imports. Lazy library loads, staging and finalization are included. Network downloads and CLI printing are excluded. Peak is process peak working set in MiB, including imports. These runs preceded the last data-shard reference check and failure-cleanup change.

| Sample | Operation | Seconds 1 / 2 | Peak MiB 1 / 2 | Bytes written to destination |
|---|---|---:|---:|---:|
| pick | Inspect | 0.516 / 0.855 | 88.4 / 88.7 | 0 |
| pick | Validate + video headers | 0.616 / 1.218 | 99.5 / 99.8 | 0 |
| pick | Manifest | 0.581 / 1.013 | 88.8 / 89.1 | 319,309 |
| pick | v3 export | 58.077 / 49.103 | 444.3 / 442.8 | 10,594,321 |
| pick | Verify | 14.272 / 12.850 | 392.1 / 393.1 | 0 |
| takeover | Inspect | 0.557 / 0.593 | 88.9 / 89.1 | 0 |
| takeover | Validate + video headers | 0.803 / 0.692 | 103.0 / 103.1 | 0 |
| takeover | Manifest | 0.769 / 0.669 | 89.6 / 89.1 | 78,551 |
| takeover | v3 export | 43.848 / 34.177 | 444.1 / 445.0 | 14,588,544 |
| takeover | Verify | 23.354 / 14.195 | 453.7 / 448.4 | 0 |

## Time inside the export

Instrumented synchronous calls in seconds. Decode includes seek and RGB conversion for selected frames. Encode covers the writer's PNG-to-MP4 call. Concat is MP4 concatenation. Statistics includes sampling PNGs. Metadata covers the official metadata save and finalize calls. Remaining time includes imports, frame preparation, PNG writes, data Parquet, sidecars, probing and instrumentation. These are components of the v3 export above. Only process-wide peak memory is measured.

| Sample | Decode | Encode | Concat | Statistics | Metadata | Largest simultaneous PNG payload |
|---|---:|---:|---:|---:|---:|---:|
| pick | 0.701 / 0.737 | 10.718 / 11.720 | 1.043 / 0.732 | 8.073 / 8.823 | 0.082 / 0.060 | 41,680,515 B |
| takeover | 2.118 / 1.981 | 10.018 / 8.128 | 0.519 / 0.433 | 8.743 / 6.141 | 0.043 / 0.040 | 139,804,416 B |

PNG totals were measured before computing each episode's statistics. Reserve additional space for the staged dataset, temporary MP4 files and caches. A large frame buffer or stream-copy optimization has little justification from these decode times. Profile PNG writes and sampling on larger recordings first.

## Inspection memory

In a separate sequential probe, each synthetic episode had ten rows at 10 Hz, one human flag at frame 4 and no cameras. One data shard held episode, local and global indices, timestamps and flags. One episode shard held IDs, lengths and offsets. Each size ran once in a new process.

| Episodes | Rows | Seconds | Peak MiB |
|---:|---:|---:|---:|
| 100 | 1,000 | 1.658 | 87.13 |
| 1,000 | 10,000 | 2.019 | 88.45 |
| 10,000 | 100,000 | 4.692 | 96.07 |

Inspection kept about 9 MiB more peak working memory across this range. Episode metadata and the set of seen IDs grow with episode count. This probe says little about long individual episodes, wide features or writer memory.

## Read-back in both passes

| Input | Source rows | Output episodes / rows | Camera pairs | Official reader samples | Worst mean RGB error | CPU batch |
|---|---:|---:|---:|---:|---:|---:|
| pick | 1,863 | 6 / 1,206 | 2,412 | 24 | 1.9277 | 2 |
| takeover | 667 | 3 / 236 | 708 | 11 | 1.7242 | 2 |

The mean absolute channel error is in 8-bit levels. See [alignment verification](../docs/alignment-verification.md) for independent identity tests. The 667 rows are a subset of tissue. Do not count them twice.

## Event-aligned exposure on all nine tasks

The [event benchmark](measure_events.py) starts after imports and verifies the nine local summary digests. It reconstructs the control labels, analyzes 4,440,155 frames and writes the complete JSON and five CSV files. The study covers seven horizons, three filters, five weight choices, five paired widths, offsets 0–100 and 20 position bins. It includes the available and fixed cohorts, length strata and task comparisons. Peak working set includes imports. The timer excludes downloads, independent enumeration, rendering and browser checks.

| Windows x64 · Python 3.12.5 · CPU | Read and analyze | Write | Total | Peak working set |
|---|---:|---:|---:|---:|
| Development environment, initial run | 65.166 s | 12.155 s | 77.321 s | 303.85 MiB |
| Final wheel, clean test environment | 104.439 s | 19.518 s | 123.957 s | 308.26 MiB |

Each observation used a new process, NumPy 2.2.6 and PyArrow 26.0.1. The first overlapped other validation work and preceded a correction to nearest-gap reporting for repeated clips with dropped starts. The second used the final installed wheel and public metadata fetched into the clean checkout. CPU load, power management and filesystem caches were uncontrolled. These timings cannot isolate a packaging or code effect.

Both runs produced the same **83,165,015 bytes**. JSON takes 58,968,466 bytes and repeats the tables in structured form. CSV sizes are 21,077,579 for curves, 1,390,321 for pairs, 1,403,090 for tasks, 301,082 for groups and 24,477 for cross-intervention results. The separately rendered standalone report is 2,361,182 bytes. For a smaller output choose fewer horizons, offsets and objectives with `chunkbias events`.

After [acquiring the summaries](../docs/events.md#how-to-reproduce-and-inspect), choose a fresh destination for each measurement.

```sh
python benchmarks/measure_events.py artifacts/exposure-summaries artifacts/events-benchmark
```

## Annotation timing

One fresh process per row on Windows, Intel Core i5-8350U, CPython 3.12.5. Both runs include reading and verifying nine pinned summaries, population selection, exposure calculations, paired comparisons and reverse thresholds. Timing begins after imports and excludes serialization, the independent oracle, bootstrap and rendering. Peak working set covers the entire process. Other validation ran concurrently during part of the grid measurement. These are single observations under uncontrolled CPU load.

| Study | Scenario rows including tasks | Load | Total wall | Process CPU | Peak |
|---|---:|---:|---:|---:|---:|
| Three selectors, K=100, shifts −1, 0, +1, before decomposition | 90 | 0.261 s | 2.349 s | 2.328 s | 85.08 MiB |
| Same with decomposition and weighted overlap | 90 | 0.299 s | 3.474 s | 3.422 s | 98.57 MiB |
| Seven modes, seven horizons, −5 through +5, before decomposition | 5,390 | 0.270 s | 76.699 s | 74.641 s | 102.54 MiB |
| Same with decomposition and weighted overlap | 5,390 | 0.320 s | 141.995 s | 132.812 s | 118.27 MiB |

Before refers to the unreleased timing engine retained locally for comparison. An earlier measurement on that engine was 108.359 CPU seconds and 101.37 MiB for the grid. Variation in load and power management limits direct performance attribution. The extended analysis keeps additional arrays of per-start and per-target counts to normalize pair overlap separately by task and across tasks.

Use the [pinned study instructions](../docs/stress.md#reproduction) to obtain the summaries.

```sh
python benchmarks/measure_stress.py artifacts/exposure-summaries
python benchmarks/measure_stress.py artifacts/exposure-summaries --grid
```

## Reproduce

With the export and test extras, after fetching the samples, use fresh destinations. Repeat the block for takeover and for a second run with new directory names.

```sh
python benchmarks/measure.py samples/pick
python benchmarks/measure.py samples/pick --check-videos
python benchmarks/measure.py samples/pick --output artifacts/pick-1-m
python benchmarks/measure.py samples/pick --lerobot --output artifacts/pick-1
python benchmarks/measure.py samples/pick --verify artifacts/pick-1
```

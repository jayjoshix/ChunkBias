# Camera alignment evidence

The strongest evidence comes from images with known identities. The real recordings support a narrower claim about consistency with their published clocks. No independent physical synchronization signal was available.

## A wrong frame that passed verification

With the original code, shift every local row timestamp of the first episode by one period at 15 Hz. Leave the shared MP4 and its camera offset unchanged. Select only human row 3. The action and provenance referenced frame 3, while both cameras showed frame 4. Verification reported success with a worst mean RGB error of **0.3933** levels. The export checked cadence relative to the start of the cut. Both reads then sought to the same incorrect absolute timestamp.

Camera checking and materialization now require zero-based local timestamps matching `frame_index / fps` to 1 ms. A decoded presentation timestamp must match `camera_start + frame_index / fps` within 1 ms. Full v3 references cover each referenced file consecutively from zero through its last frame. Partial sources can skip recordings, so the first offset and gaps are less constrained. V2.1 uses one file per camera and episode. A nonzero or irregular local clock remains usable for tabular manifests under the [time rules](semantics.md).

## Independent experiment

Run `python -m pytest -q tests/test_alignment.py` with the export extra. The [fixture and oracle](../tests/test_alignment.py) generate two 12-frame episodes sharing each of two camera streams. Six large black/white cells encode camera, episode and local frame on a static ramp. Reading cell centers survives the two lossy encodes. The test decodes the entire stream sequentially in presentation order without calling ChunkBias seek, segmentation or mapping code.

Human frame numbers are 0, 3, 4 and 9 in episode 0 and 2, 3 and 11 in episode 1. Two frames of context on each side give the following hand-computed cuts.

| Episode | Expected half-open cuts | Frames emitted |
|---|---|---:|
| 0 | [0,3), [1,7), [7,12) | 14 |
| 1 | [0,6), [9,12) | 9 |

This includes both recording ends, overlapping policy context, touching cuts, multiple takeovers, single-frame corrections, keyframe starts and cuts between keyframes. A separate zero-context retry test materializes one-frame clips. For every output position the test compares the decoded identity with the hand-written cut list, checks action values, source links and masks and checks time against the absolute output position. Camera offsets come from direct episode Parquet reads. The export is relocated before opening it again.

| Input | Rate | Source time base | Decoded output identities |
|---|---:|---|---:|
| H.264, B-frames confirmed | 15 Hz | 1/90000 | 46/46 |
| H.264, B-frames confirmed | 30 Hz | 1/90000 | 46/46 |
| AV1, libaom | 25 Hz | 1/90000 | 46/46 |

Output H.264 had a different time base in all three cases. The tests compare times in seconds. AV1 is skipped if the encoder is absent. All three ran locally.

## Fault injection

Each test changes a private copy of the 15 Hz output. For visual faults the replacement video retains the output time base and the usual timeline except where a frame is removed. The independent oracle rejected all seven mutations.

| Deliberate mutation | Original verifier | Revised verifier |
|---|---|---|
| Shift one camera by a frame, wrapping at the end | Rejected | Rejected |
| Replace the second image with the first | Missed | Rejected |
| Remove a frame | Rejected | Rejected |
| Exchange left and right identities | Missed | Rejected |
| Shift one episode's camera interval by one frame | Missed | Rejected |
| Exchange the first two images | Missed | Rejected |
| Change only a source frame number in the sidecar | Rejected | Rejected |

The verifier checks indices, complete ordered windows, stream coverage, presentation times and lossy appearance. It rejects whole-frame mean absolute RGB error at or above 12 or an aligned full 8×8 tile at or above 96 on a 0–255 scale. A single changed identity cell affects about 1.7% of the fixture. The tile test catches that local change. These are heuristic diagnostics. Compression artifacts can trigger them, small differences can escape them, and repeated identical pictures cannot distinguish neighboring times. The verifier shares source parsing and seeking with export. The test oracle supplies independent evidence for these specific cases.

[Real read-back](../benchmarks/README.md) compared 3,120 retained source/output image pairs plus representative official reader samples. In a separate [linear pass](../tests/test_real.py), raw flags, clocks and physical row counts determined the source positions. The test decodes every original MP4 from frame zero, including discarded pictures, and advances the corresponding output in order. It checks PTS against ordinal divided by 15, compares the retained pairs, and reuses the image for the repeated policy frame. Both samples passed. This extra check assumes the pinned one-file-per-camera layout and monotonically ordered source positions. It cannot exclude a camera swap or recording delay already present in the source. H.264 output is lossy. Preserve the originals for pixel-level work.

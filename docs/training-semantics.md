# Supervision in an extracted clip

**An ordinary LeRobot training run can learn the policy actions in these clips.** The export contains real policy context. ChunkBias writes a Boolean `correction` per output row in `frames.jsonl`. Passing a directory to LeRobot does not activate the sidecar.

Measure the difference with `chunkbias exposure samples/pick --horizons 100 --compare` and repeat on the verified export. The [training exposure investigation](training-exposure.md) checks the returned targets and ACT loss reduction and explains why action counts and batch loss weights can differ.

## Export and verify

After [installing the export extra and fetching the two video samples](dataset-investigation.md#reproduce), use fresh output directories.

~~~sh
chunkbias extract samples/pick --pre 2 --post 3 --format lerobot --output artifacts/demo-pick
python -m chunkbias.verify samples/pick artifacts/demo-pick
chunkbias extract samples/takeover --pre 2 --post 3 --format lerobot --output artifacts/demo-takeover
python -m chunkbias.verify samples/takeover artifacts/demo-takeover
~~~

## What was checked on CPU

* The official 0.7.1 writer produced v3 datasets. Direct Parquet reads checked every retained action and label. The official reader returned original feature names on sampled rows, including `human_intervention` for pick and `intervention` for takeover. With only episode ranges there may be no frame flag in the data file. Keep all three sidecars with the dataset.
* A PyTorch DataLoader returned batches of two for both real exports. This checks collation. Pick has `action` and `observation.state`. Boden has `action.qpos` and `observations.state.qpos`, so configure and test feature mapping before choosing a policy. Check camera dimensions, units, normalization and processor requirements too.
* In the installed [dataset factory](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/datasets/factory.py), `resolve_delta_timestamps` constructs action offsets from policy configuration. The [reader](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/datasets/dataset_reader.py) bounds queries by exported episode and sets per-key padding flags. Human/policy transitions inside the episode do not stop a chunk.
* The [training script](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/scripts/lerobot_train.py) uses a shuffled episode-aware sampler for map-style data. It does not read this sidecar. The [ACT implementation](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/policies/act/modeling_act.py) uses `action_is_pad` and divides summed absolute errors by the batch's valid action component count. A policy action following hand-back is a valid recorded action. It receives no automatic exclusion.

## One tested consumer

Run `python examples/masked_actions.py artifacts/demo-pick` after verifying the export. The [example](../examples/masked_actions.py) builds only the first batch using forward offsets 0 through horizon minus one. It uses the **global output index returned by the loader**, even if examples arrive out of order. It skips padded positions before indexing, so an adjacent episode cannot donate a target.

The [regression](../tests/test_integrity.py) uses a three-row policy, human, policy clip followed by two human rows. Starting at the middle row produces the following first action coordinates.

| Offset | Value | Padding | Human target |
|---:|---:|---|---|
| 0 | 2 | false | true |
| 1 | 3 | false | false |
| 2 | 3 | true | false |

Filtering only by the starting row includes the second target. Filtering only by padding does too. For a consumer with an unreduced error per action component, use the returned Boolean matrix on the first two dimensions.

```python
batch, mask = chunk_batch(root)
if mask.any():
    loss = (prediction - batch["action"]).abs()[mask].mean()
```

Skip all-masked batches. Build the mask with the exact offsets used for prediction. If you reorder or subset the dataset, preserve the original output index or regenerate the join. Repeated chunk targets can receive extra weight. Dataset statistics include context. Audit conditioning inputs, auxiliary losses and normalization separately. In particular, post-hoc weighting alone does not prevent an encoder from seeing policy actions.

No policy was trained. The example tests target selection, with no claim of pipeline-wide intervention-only supervision or improved task performance.

## Weighting a reconstruction loss

The [weighted L1 example](../examples/weighted_loss.py) joins eligible clip-local starts to normalized per-occurrence mass. The [sampling experiment](training-exposure.md#the-minibatch-denominator) explains why dividing by the sum of weights in each batch changes the objective. A reconstruction-only mask leaves ACT’s variational path exposed to unmasked actions.

## Split before sampling

Group by **dataset, source task folder, original episode** across exports. Retain the revision for traceability and check for duplicate recordings across revisions. Within a group, `source.frame_index` identifies a potentially repeated row. Output episode IDs and even task indices can change. Tissue episode 28 frame 80 occurs in two windows. Assigning those windows to opposite splits leaks the same observation. The test `test_split_leakage` demonstrates this with synthetic frames. Keep a whole group in one split even if two windows share no exact frame. No train/evaluation split is generated here.

For repeated extraction of a materialized export with a readable authority column, keep all sidecars. Frame records still refer to the immediate parent. The new manifest’s `lineage` records the earliest declared source and each parent clip’s original episode, starting frame, length and verified frame period when available. Add the parent frame index to this starting frame. Verify each generation against its parent. A stripped dataset or an older nested export without this chain cannot certify earlier identities.

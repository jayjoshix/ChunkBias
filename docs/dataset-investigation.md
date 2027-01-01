# Public dataset investigation

Checked 2026-12-19. The samples below resolved anonymously. All counts marked as observed come from actual files. The Hub can report storage including historical revisions. Sizes here distinguish current files, Hub storage and local selected payloads. No recordings are bundled. Retain the original credits and terms if you redistribute a derivative.

## Reproduce

Start in a fresh checkout with Python 3.12. The full suite uses the export extra. The constraints below cover Windows. On other platforms omit the constraints file. If you already downloaded any samples, omit their names from the fetch command. Run the [metadata study](../README.md#reproduce-the-exposure-and-timing-studies) first for the three event tests.

```sh
python -m pip install -c constraints-windows-py312.txt ".[export,test]"
python examples/fetch.py pick toys boden tissue takeover
chunkbias inspect samples/pick --json
chunkbias validate samples/toys --flag is_intervention --json
chunkbias validate samples/boden --json
chunkbias validate samples/tissue --json
chunkbias validate samples/takeover --check-videos --json
python -m pytest -q -m real
```

[fetch.py](../examples/fetch.py) records the exact revision and relative file selection. [hub.py](../src/chunkbias/hub.py) asks the Hub revision endpoint for file sizes before downloading and writes source.json beside the untouched files. Existing directories are refused. The sample roots contain 40,988,614 bytes of fetched payload in total, counting episode 28 twice. This is a reproducible payload budget. Exploratory requests, repeat downloads, HTTP overhead, installed wheels and caches are additional.

Discovery used GET /api/datasets?search=hil&filter=lerobot&sort=lastModified&limit=50 on huggingface.co, repeated for dagger and intervention. For each candidate inspect the card, GET /api/datasets/{owner}/{name}?blobs=true, then /datasets/{owner}/{name}/resolve/{sha}/meta/info.json and selected shards. For the multi-root release, insert the task folder before meta. Initial discovery at main was followed by pinned downloads. PyArrow reads the actual column types independently of info.json.

## BodenAI, R1Lite

[RW-RL-HIL-Dataset at 9290f5a96dc91ea58256e81d9ce2dd9621890b51](https://huggingface.co/datasets/BodenAI/RW-RL-HIL-Dataset/tree/9290f5a96dc91ea58256e81d9ce2dd9621890b51), CC BY 4.0. Hub usedStorage 188,613,276,357 bytes. Nine v2.1 task roots. Downloaded their meta/episodes.jsonl files for selection. Together they enumerate 3,347 episodes. Checked the [card](https://huggingface.co/datasets/BodenAI/RW-RL-HIL-Dataset/blob/9290f5a96dc91ea58256e81d9ce2dd9621890b51/README.md) and [analysis script](https://huggingface.co/datasets/BodenAI/RW-RL-HIL-Dataset/blob/9290f5a96dc91ea58256e81d9ce2dd9621890b51/scripts/analyze_lerobot_intervention.py). The published whole-corpus mismatch count was not independently recomputed.

Each sample takes meta/{info.json,tasks.jsonl,episodes.jsonl} and data/chunk-000/episode_NNNNNN.parquet from its task root.

| Local name | Root and selection | Payload bytes |
|---|---|---:|
| boden | clean_stains_off_tabletop, episodes 0, 36, 92, 96, 102, 112, 125, 129, 132, 135, 136, 150. Includes a short episode, boundaries, hand-backs and all eight four-run episodes in this root | 3,313,590 |
| tissue | replace_tissue_box_and_pull_out_first_tissue, episodes 28, 77, 117, 134, 167, 175, 276, 290, 302, 358. First ten metadata hits for a one-frame intervention or successive inclusive end/start difference under ten | 1,634,625 |
| takeover | Same tissue task, episode 28 with videos/chunk-000/observation.images.cam_{high,left_wrist,right_wrist}/episode_000028.mp4 | 25,937,755 |

The two roots declare 384 episodes / 551,566 frames and 509 / 325,038 respectively. Each has a single task. The files have observations.state.qpos and action.qpos as lists of doubles (14 elements), double timestamp and capture_time, int64 frame_index, index, episode_index, task_index and intervention_segment_index, Boolean intervention and string control_source. Retained time runs at 15 Hz. Human rows are flagged true and name intervention as the control source. Policy rows have false and policy. The release lacks episode success and reward fields. End-of-episode interventions are legitimate. Seven of the 39 sampled tabletop runs have no observed return at the boundary.

### A reproducible discrepancy

[Episode 28](https://huggingface.co/datasets/BodenAI/RW-RL-HIL-Dataset/blob/9290f5a96dc91ea58256e81d9ce2dd9621890b51/replace_tissue_box_and_pull_out_first_tissue/data/chunk-000/episode_000028.parquet) is a 667-frame trajectory. The metadata uses inclusive ends. The first two runs share ID 0 in the original Parquet.

| Frame | intervention | control_source | Source ID | Contiguous human run |
|---:|---|---|---:|---|
| 78 | false | policy | -1 | none |
| 79 | true | intervention | 0 | 0 |
| 80 | false | policy | -1 | none |
| 81 | true | intervention | 0 | 1 |
| 82 | true | intervention | 0 | 1 |

The Boolean runs [79,80), [81,98) and [251,317) agree with the inclusive metadata after conversion. 83 rows differ from the zero-based run numbering. Grouping by source ID would conceal the hand-back at 80. In the ten deliberately selected tissue episodes, 1,020 of 8,585 rows differ in numbering. There were no Boolean versus control_source conflicts there. The 12 tabletop episodes had no ID mismatches. The selection deliberately targets short gaps and cannot estimate corpus-wide prevalence.

```sh
python -c "import pyarrow.parquet as pq; t=pq.read_table('samples/tissue/data/chunk-000/episode_000028.parquet',columns=['frame_index','intervention','control_source','intervention_segment_index']); print(t.slice(78,5))"
```

## Zahardk, Franka

[pick_hil at 13597dfe3c74002913e1ce2096569e309be25852](https://huggingface.co/datasets/Zahardk/pick_hil/tree/13597dfe3c74002913e1ce2096569e309be25852), Apache-2.0. Current listed files total 9,664,295 bytes. Selected 9,639,188 bytes containing all five episodes, both videos, meta/info.json, meta/tasks.parquet and the data and episode shards. Each shard is chunk-000/file-000.parquet under data or meta/episodes. AV1 files use videos/observation.images.{exterior_1_left,wrist_left}/chunk-000/file-000.mp4. Both have 1,863 frames at 15 Hz, 320 by 180. V3.0 global offsets are [0,368), [368,653), [653,1102), [1102,1533), [1533,1863). One block-stacking task.

Fixed-size float32 vectors of length eight for observation.state, action and policy_action. Boolean human_intervention, float32 timestamp, int64 indices as above. Feature names explicitly identify the human flag. Every one of 1,107 negative rows has exactly matching action and policy_action. All 756 positive rows differ. This corroborates the mapping on this sample. The adapter never infers authority by comparing actions. Six runs have observed policy on both sides. No success label, control_source, processing script or independently verified collector command. The [card](https://huggingface.co/datasets/Zahardk/pick_hil/blob/13597dfe3c74002913e1ce2096569e309be25852/README.md) identifies LeRobot creation.

## TakuyaHiraoka, SO-101

[so101_pick_diverse_objects_hil_round1 at 9c6638fd71027d26b98524134436d7443030c48d](https://huggingface.co/datasets/TakuyaHiraoka/so101_pick_diverse_objects_hil_round1/tree/9c6638fd71027d26b98524134436d7443030c48d), MIT. Current files total 420,322,757 bytes. Selected 463,456 bytes. Same four v3 metadata/data paths as pick, limited to the first data file and first episode shard. No wrist video downloaded. Episodes 0–17 contain 5,133 rows. Timestamps are float32 at 30 Hz, the four indices are int64, action and observation.state are fixed-size float32 vectors of length six. The custom [collector](https://github.com/TakuyaHiraoka/LeRobot-Playground/blob/e56196c0afea029da212b6b518226eda3ddf8056/hil_record_act.py) uses a float32 is_intervention flag. Explicitly confirm it at the CLI. No second authority column or structured outcome in these shards. The sample includes 1,607 human frames across 13 interventions. All 13 reach an episode boundary. It supports pre-context, with no observed post-context for these runs.

The [card](https://huggingface.co/datasets/TakuyaHiraoka/so101_pick_diverse_objects_hil_round1/blob/9c6638fd71027d26b98524134436d7443030c48d/README.md) describes 51 episodes and imagefolder. The pinned [info.json](https://huggingface.co/datasets/TakuyaHiraoka/so101_pick_diverse_objects_hil_round1/blob/9c6638fd71027d26b98524134436d7443030c48d/meta/info.json) declares v3.0, 563 episodes, 164,795 frames and 30 tasks. The Parquet task strings include a toy-picking prompt. Treat this as documentation drift. The full 563 count was not independently scanned.

## Additional screening

* [TylerRen66/so101-dagger-colored-tubes at 9eb344e67afb4d8d2c51a470ad3617dbc89aeef9](https://huggingface.co/datasets/TylerRen66/so101-dagger-colored-tubes/tree/9eb344e67afb4d8d2c51a470ad3617dbc89aeef9) is public with no license specified. No derivative export or redistribution. V3.0, 1,327,359,311 listed bytes, 60 episodes, 144,183 rows declared. First data and episode shards at the same paths as pick. First data file has 18,642 rows across episodes 0–8, 3,789 positive Boolean intervention flags and context on both sides of takeovers. List<float32> action/state of length 12, float32 30 Hz clock, int64 indices, three cameras, no control_source. Task Parquet contains color-order prompts. dagger_recording_mode.json declares full_task_v1. meta/recap_episode_outcomes.jsonl has operator episode outcomes. No verified stock recorder invocation. An episode outcome does not label each hand-back.
* [AlvinAi/insert_carrot_into_the_hole_hil_v2_r1 at dcff17f44776ecba23a4cc88e7d8219cdb4e455f](https://huggingface.co/datasets/AlvinAi/insert_carrot_into_the_hole_hil_v2_r1/tree/dcff17f44776ecba23a4cc88e7d8219cdb4e455f) is public, Apache-2.0. V3.0, 800,899,907 listed bytes. Its single data file has 38,182 rows across 83 episodes. Same shard paths as pick. Float32 time at 30 Hz, int64 indices, six-element fixed float32 actions, state and complementary_info.policy_action, float32 complementary_info.state and string complementary_info.collector_policy_id. Every complementary_info.is_intervention value is 0.0. Episode metadata has episode_success and a carrot-insertion prompt. No observed takeover or hand-back to cut. Neither screened repo listed Python processing scripts.

The screening used read-only samples. No assumption that a dataset with HIL in its name was recorded by a specific upstream strategy.

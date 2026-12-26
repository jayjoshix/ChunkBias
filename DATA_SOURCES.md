# Data sources and attribution

The [MIT license](LICENSE) covers original ChunkBias code. External datasets, recordings, papers and software retain their own terms.

## Published measurements and adapted annotations

**BodenAI (2026), [RW-RL-HIL-Dataset](https://huggingface.co/datasets/BodenAI/RW-RL-HIL-Dataset/tree/9290f5a96dc91ea58256e81d9ce2dd9621890b51)**, revision `9290f5a96dc91ea58256e81d9ce2dd9621890b51`. The [dataset card at this revision](https://huggingface.co/datasets/BodenAI/RW-RL-HIL-Dataset/blob/9290f5a96dc91ea58256e81d9ce2dd9621890b51/README.md) specifies [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

This subset comes from [RW-RL Dataset](https://huggingface.co/datasets/MINT-SJTU/RW-RL-Dataset) by Boden Intelligence, Junpu Innovation Center and MINT Lab, Shanghai Jiao Tong University.

Jay Joshi converted inclusive human-control intervals to half-open ranges, treated their complement as policy, reconstructed contiguous runs and counted repeated targets in simulated forward windows. The article, tables, figures and offline report include derived statistics and selected timing examples from tabletop episode 7 and tissue-box episode 28. Adapted annotation material is available under CC BY 4.0. Keep this credit, source and license links, and indicate further changes when sharing adaptations. No endorsement is implied.

The [timing study](docs/stress.md), [figure](docs/stress.svg) and [offline report](docs/stress.html) also use these summaries. They simulate translated, resized and jittered annotations on a fixed action timeline, exclude episodes with invalid perturbations, and derive pair counts, endpoint composition and normalized weights. The four-action illustration and matrices are synthetic.

## Optional integration samples

[Acquisition code](examples/fetch.py) fetches selected files directly from the publishers. [Sample revisions, terms and selection](docs/dataset-investigation.md) cover BodenAI, Zahardk’s pick_hil and TakuyaHiraoka’s SO-101 recordings. Check the respective terms before reuse. No raw dataset, video, model weights or third-party implementation is bundled.

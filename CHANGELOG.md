# Changelog

## 0.3.0rc1 · [Release candidate](https://github.com/jayjoshix/ChunkBias/releases/tag/v0.3.0rc1)

- Added `audit` for matched loss coefficients, per-slot attribution and explicit CI limits.
- Added a version-gated, optional LeRobot 0.7.1 PI0 recorder and CPU verification examples.
- Added `partition` for local batch schedules and `exclude` for start-weight support certificates.
- Included reproducible training-objective experiments and a standalone interactive report.

### CI changes since the development build

- Fixed a false pass in `partition`. Both interfaces now select the recorded reduction by default and the gate checks that same rule. A three-draw split with unit weights has occurrence TV 1/6 even though pooling gives zero.
- For traces without `observed`, the API and ungated CLI still default to pooled. Name `--reducer` for a threshold check. Repartitioning an explicit objective requires a supported counterfactual. Only pooled reduction supports `--outer valid`.
- Exclusion reports identify the unit-weight baseline. Residual checks that would replace another recorded objective or ambiguous supplied coefficients require `--unit-windows`. The structural support test still requires `--complete` to gate collateral loss.
- Repeated contract options, nonfinite exclusion totals and coefficients that underflow to zero fail with exit 2. Diagnostic output distinguishes an ungated run from a passed check.
- The optional recorder is limited to LeRobot 0.7.1 PI0 on one local group per update. See [integration limits](docs/limitations.md#training-objective-audits).

## 0.2.0

- Added `chunkbias stress` and `chunkbias.stress.analyze_stress` for paired annotation perturbations, seven timing modes, supervision-pair decomposition and overlap under three weighting objectives.
- Added reverse threshold analysis, task and population tables, JSON and CSV output, a pinned study reproducer and standalone interactive report.
- Added opt-in rejection of adjacent declared ranges in `load_traces`. Existing commands and loader defaults are unchanged.

## 0.1.0

Initial ChunkBias release with dataset validation, context extraction, action exposure, reweighting and correction-aligned measurements.

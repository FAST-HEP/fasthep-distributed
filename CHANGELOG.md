# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). This project uses
calendar versioning (`YYYY.MM.N`) rather than semantic versioning.

Release sections are generated from the commit messages (`git-cliff`, rules in
[FAST-HEP/.github](https://github.com/FAST-HEP/.github/blob/main/docs/commit-convention.md)) when a
release is prepared. Do not edit them by hand, and do not add entries under `## [Unreleased]`: it
stays empty.

## [Unreleased]

## [2026.12.3] - 2026-12-16

### Added

- **dask**: Check for the packed archive before preparing a run (2026-12-16)

### Changed

- **Breaking**: **dask**: Rename the packed-pixi environment type to packed-env (2026-12-16)

## [2026.12.2] - 2026-12-16

### Added

- **persistence**: Keep observe hook results across workers and reused partitions (2026-12-15)

## [2026.12.1] - 2026-12-11

### Added

- **dask**: Persist boundary products on workers and reuse published sets (2026-11-26)
- **dask**: Report why a partition's reuse was skipped (2026-11-27)
- **Breaking**: **delivery**: Record delivered files by their destination URI and report per-file status (2026-11-25)
- **htcondor**: Carry the dataset units of a per-dataset plan in the compile bundle (2026-11-23)

### Changed

- **backends**: Import BackendSpec from hepflow.model.backend (2026-12-03)
- **dask**: Import the public names flow now provides (2026-11-27)
- **dask**: Merge partition results with Flow's ProductAccumulator (2026-12-01)
- **persistence**: Persist and reuse partitions through flow's PartitionPersistence (2026-12-10)
- **worker-env**: Hash files with fasthep-toolbench's file_sha256 (2026-12-10)

### Fixed

- **backend**: Register product bindings through the Flow products module (2026-11-25)
- **dask**: Validate persistence earlier and report reuse failures (2026-11-26)
- **dask**: Stamp products with the plan hash the client computed (2026-11-27)
- **probe**: Resolve the probe execution with resolve_workflow_config (2026-11-23)

## [2026.11.1] - 2026-11-02

### Added

- `execution.config.batch_name` names the HTCondor workers of a run, so their batch names in
  `condor_q` differ between concurrent runs (`<batch_name>-default-0`, ...). It defaults to the
  basename of the output directory.

## [2026.10.1] - 2026-10-26

### Added

- A probe tool to validate distributed-execution readiness at a site before submitting real jobs,
  covering CERN-specific HTCondor recommendations, XRootD reads, EOS writes, and output transfer
  verification.
- HTCondor site options and a CERN profile, plus a client context manager for the HTCondor
  scheduler.
- A `shared-prefix` worker environment mode: workers run directly from an existing Pixi prefix on a
  shared filesystem instead of packing and transferring one.
- Delivery of writer outputs directly to EOS from HTCondor workers (`output_destination` /
  `output_files`), verified against the writer manifests after the job exits.
- Graceful HTCondor worker shutdown: workers are retired and given time to finish in-flight jobs
  before the cluster closes.

### Changed

- Probe and worker execution now resolve through Flow's `CompileContext`, aligning with Flow's
  compile-time path resolution.
- Dask partition tasks now merge hook results and return only boundary products across the
  scheduler boundary.

### Fixed

- Workers holding task results now release them before being retired, preventing a shutdown hang.
- The shared-prefix bootstrap script now joins correctly when commands are combined with `;`.
- Worker probe reporting now reflects per-process job state instead of a single aggregate result.

## [2026.08.1] - 2026-08-28

### Added

- Initial Dask backend implementation for Flow execution plans, with local, pooled, and HTCondor
  worker strategies.
- A `dask` backend registry entry with a local-execution profile.

### Changed

- Backend policy moved into registry specifications rather than being hardcoded per backend.

### Fixed

- Packed worker environment extraction now filters correctly.

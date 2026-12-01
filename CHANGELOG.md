# Changelog

All notable changes to autofed will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Until 1.0.0 the public names of the package may change between releases; such changes are
listed under Changed.

## [Unreleased]

### Added

- `scripts/run_notebooks.sh` runs the numbered notebooks in order, each in a fresh kernel,
  and stops at the first failure. `scripts/watch_exhibits.py` is a local run monitor that
  shows the state of the run, the reward configuration, and every figure and table as it is
  written.
- Ruff configuration in `pyproject.toml`: 100-column formatting and the rule families `E`,
  `F`, `W`, `I`, `B`, `UP`, `SIM`, `RUF`, `ANN`, `D`, `BLE` and `C4`, with Google-style
  docstrings.
- Composable dependency groups (`types`, `test`, `lint`, `tools`, `dev`); `ruff` is now a
  declared development dependency.
- Pre-commit hooks for `bandit`, for `uv.lock` being in step with `pyproject.toml`, and for
  merge-conflict markers, JSON syntax, line endings, debug statements and private keys; the
  test suite runs as a push-stage hook.
- `codecov.yml`, and an XML coverage report from `pytest`.
- Root documents: `ACCESSIBILITY.md`, `AUTHORS.md`, `CODE_OF_CONDUCT.md`,
  `CONTRIBUTING.md`, `DCO.md`, `ROADMAP.md`, `SECURITY.md`, `TEST_COVERAGE.md` and this
  file.
- `autofed.data.SeriesOptions`, the typed form of the per-series FRED request options.

### Changed

- The reinforcement-learning defaults follow the updated version of Hinterlang and Tänzer:
  a stopping band of ±0.2, episodes of at most 12 quarters, 6,000 training frames per run,
  and no interest-rate smoothing in the reward unless `omega_di` is set.
- Trained cells are saved in format version 3 (version 1 in 0.0.2). Files written in an
  earlier format are refused; re-run notebooks 08 to 10.
- Notebook 07 records which economies pass the transmission check, and the agents train
  only in those.
- `torchrl`, and with it PyTorch, is a core dependency. In 0.0.2 it was installed only with
  the `rl` extra.
- The package version is read from `autofed.__version__` when the package is built.
- Project URLs point to the GitHub repository, its issues and this changelog.
- Source code is formatted at 100 columns.

### Fixed

- `LICENSE` holds the MIT License text. It held the AGPL-3.0 text while the package
  metadata and every source header declared MIT.
- `CITATION.cff` is complete: title, abstract, version, release date, licence and a
  preferred citation.
- `mypy src` reports no errors (43 before), without a change in results on valid input.
- `NARXEconomy.load` raises `ArtifactError`, as documented, for a file that does not hold
  exactly four scalers.
- A duplicated quarter in a data index raises a `DataError` that names the quarter.
- The spelling of Erotokritos Skordilis in the package metadata; Stefanos Delikouras is
  listed as an author there.

## [0.0.2] - 2026-10-08

First release of the research package. The `autofed` distribution contains the code the
notebooks share.

### Added

- `autofed.linear`: the restricted and unrestricted SVAR, rolling and expanding one-step
  forecasts, and the specification of a TVP-SVAR-SV frozen at one date.
- `autofed.nonlinear`: NARX networks trained by Levenberg-Marquardt with a hidden-size
  search, and a two-block neural state-space model.
- `autofed.rl`: the estimated economies as TorchRL environments, DDPG, SAC and tabular
  Q-learning agents, agent selection, evaluation and robustness checks.
- `autofed.rules`, `autofed.plots`, `autofed.report` and `autofed.export`: benchmark
  interest-rate rules, the house figure style, numbered exhibits, and notebook-to-PDF
  export.
- Optional dependency sets `nonlinear`, `rl` and `notebooks`.

### Changed

- Python 3.12 or later is required.
- Declared under the MIT License.

## [0.0.1] - 2026-08-05

Placeholder release that reserved the package name. It contained no usable code.

[Unreleased]: https://github.com/erskordi/Autonomous_Fed/commits/src
[0.0.2]: https://pypi.org/project/autofed/0.0.2/
[0.0.1]: https://pypi.org/project/autofed/0.0.1/

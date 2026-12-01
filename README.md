<div align="center">
    <img src="https://raw.githubusercontent.com/erskordi/Autonomous_Fed/src/assets/exported/autofed_banner.png"  alt="autofed Logo">
</div>

## Reinforcement learning for monetary policy: estimated economies, benchmark interest-rate rules, and learned reaction functions.

|                  |                                                                                                                                                                                                                                                                                                                             |
| ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Quality**      | [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)                                                                                                                                                                |
| **Packaging**    | [![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv) [![Hatch project](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/pypa/hatch/master/docs/assets/badge/v0.json)](https://github.com/pypa/hatch) |
| **Distribution** | [![PyPI](https://img.shields.io/pypi/v/autofed.svg?include_prereleases)](https://pypi.org/project/autofed/) [![Python Versions](https://img.shields.io/pypi/pyversions/autofed.svg)](https://pypi.org/project/autofed/)                                                                                                     |
| **License**      | [![License](https://img.shields.io/pypi/l/autofed.svg)](https://github.com/erskordi/Autonomous_Fed/blob/src/LICENSE)                                                                                                                                                                                                        |

> **Research in progress.** Autonomous Fed is ongoing research of the University of Miami, and `autofed` is at `0.0.2`. The numbers the notebooks produce are not final results, and names in the package may change between releases. This README describes the development version in this repository, which is ahead of the release on PyPI; [`CHANGELOG.md`](https://github.com/erskordi/Autonomous_Fed/blob/src/CHANGELOG.md) lists the differences.

## What it is

Autonomous Fed asks what interest-rate rule a reinforcement-learning agent finds when it is given a central bank's mandate and an estimated model of the economy to act in. It replicates and extends Hinterlang and Tänzer (2021), "Optimal Monetary Policy Using Reinforcement Learning".

The work has three stages, and the `autofed` package holds the code they share:

1. **Estimate the economy.** Four models of the output gap, inflation and the policy rate are fitted to quarterly United States data: two linear and two non-linear.
2. **Set the benchmarks.** Three published interest-rate rules are evaluated on the same economies.
3. **Train the agents.** DDPG, soft actor-critic and tabular Q-learning agents choose the policy rate in each economy. Their learned policies are reduced to Taylor-rule coefficients and compared with the benchmarks.

| Area                       | Module                                                               | Contents                                                                                                                                                                                          |
| -------------------------- | -------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Data**                   | `autofed.data`                                                       | The quarterly panel from FRED: GDP-deflator inflation, the output gap from real and potential GDP, and the federal funds rate                                                                     |
| **Linear economies**       | `autofed.linear`                                                     | The restricted recursive SVAR(2), rolling and expanding one-step forecasts, a TVP-SVAR with stochastic volatility frozen at one date, counterfactual simulation and closed-loop stability         |
| **Non-linear economies**   | `autofed.nonlinear`                                                  | NARX networks trained by Levenberg-Marquardt with a hidden-size search, and a two-block neural state-space model                                                                                  |
| **Benchmark rules**        | `autofed.rules`                                                      | The Taylor (1993) rule, the NPP rule and the balanced-approach rule, in the level form of Hinterlang and Tänzer (2021, Table 4)                                                                   |
| **Reinforcement learning** | `autofed.rl`                                                         | The economies as TorchRL environments, the mandate as a reward, the three agents, checkpoint selection, linearisation of a learned policy, and a robustness check in the Rudebusch-Svensson model |
| **Exhibits**               | `autofed.report`, `autofed.plots`, `autofed.style`, `autofed.export` | Numbered figures and tables with a manifest, a colour-blind-safe figure style, and notebook-to-PDF export                                                                                         |

Estimation of the linear models uses [`cultivars`](https://github.com/nikhilxsunder/cultivars), and the data come through [`fedfred`](https://github.com/nikhilxsunder/fedfred).

## Installation

Requires Python 3.12 or later. Installing `autofed` installs PyTorch and TorchRL.

To reproduce the research, clone the repository; the notebooks and the saved economies are not part of the package on PyPI:

```bash
git clone --branch src https://github.com/erskordi/Autonomous_Fed.git
cd Autonomous_Fed
uv sync --extra rl --extra notebooks
```

To use the released package alone:

```bash
pip install "autofed[rl]"
```

The `rl` extra pins the TorchRL and TensorDict versions the agents were trained with.

## Quick start

Run these from the root of a clone. They use the economies and the data vintage saved under `notebooks/artifacts`.

### The benchmark rules

```python
import autofed as af

tr93 = af.REFERENCE_RULES["TR93"]  # i = alpha0 + 1.5 * pi + 0.5 * y
print(tr93.alpha0)
print(tr93.prescribe(pi=3.0, y=-1.0))
```

```text
1.0
5.0
```

### The data and a linear economy

```python
from autofed import linear

panel = af.load_macro_panel("notebooks/artifacts/data")  # the vintage saved in this repository
# panel = af.fetch_macro_panel()                         # or a fresh one; needs FRED_API_KEY

fit = linear.fit_linear_svar(panel.train)  # restricted recursive SVAR(2), estimation window
spec = fit.to_spec()                       # the fitted economy as a portable specification

spec.series("y")                           # coefficients of the output-gap equation
linear.closed_loop_radius(spec, tr93)      # spectral radius under the rule; below 1 is stable
```

`panel.train`, `panel.oos` and `panel.full` are data frames with the columns `y` (output gap), `pi` (inflation) and `i` (policy rate), indexed by quarter.

### An agent

```python
from autofed import rl

lab = rl.PolicyLab.load("notebooks/artifacts")  # the saved economies and the settings of notebook 07
lab.env_names                                   # the economies that passed the transmission check
lab.transmission_table()                        # response to a sustained one-point rate increase

cell, log = rl.train_ddpg_cell(lab, "SVAR", "x1", "linear")  # takes a minute or two
rl.coefficient_table([cell])                    # the learned rule beside the three benchmarks

paths = lab.simulate_policies("SVAR", [cell], shocks="historical")
lab.loss_table({"SVAR": paths})                 # squared deviations under each policy
```

`train_ddpg_cell` searches the architectures in `lab.config`, trains each from the same seed, and returns the best one with a log of the search. `shocks="historical"` replays the economy's own estimated shocks, so every policy faces the history the Federal Reserve faced.

## Reproducing the research

The twelve notebooks in `notebooks/` run in order; each loads what earlier ones saved. [`notebooks/README.md`](https://github.com/erskordi/Autonomous_Fed/blob/src/notebooks/README.md) gives the order, the inputs and outputs of each, and the conventions.

```bash
export FRED_API_KEY=...          # only notebook 00, which downloads the data, needs it
scripts/run_notebooks.sh         # all notebooks, in order, each in a fresh kernel
scripts/run_notebooks.sh 07      # from notebook 07 on, after a change to the RL settings
```

The script stops at the first failure and opens a local run monitor in the browser. The monitor shows which notebook and cell is running, the reward configuration in force, and every figure and table as it is written.

Notebook 07 defines every reinforcement-learning setting and writes it to `notebooks/artifacts/rl/config.json`; notebooks 08 to 11 read it from there. Notebook 07 also checks each economy's transmission mechanism: a sustained rate increase has to lower inflation. Two of the four economies, the TVP-SVAR-SV and the neural state-space model, do not pass it at present and are left out of training.

## Repository layout

```text
src/autofed/     the package
notebooks/       the twelve research notebooks, their figures, and the artifacts passed between them
scripts/         the notebook runner and the run monitor
tests/           the test suite
paper/           the manuscript
references/      the bibliography and the papers the project builds on
assets/          the logo and banner
```

## Project documents

| Document                                                                                       | What it covers                                         |
| ---------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| [`ROADMAP.md`](https://github.com/erskordi/Autonomous_Fed/blob/src/ROADMAP.md)                 | What is planned, in order                              |
| [`CHANGELOG.md`](https://github.com/erskordi/Autonomous_Fed/blob/src/CHANGELOG.md)             | What has changed between releases                      |
| [`TEST_COVERAGE.md`](https://github.com/erskordi/Autonomous_Fed/blob/src/TEST_COVERAGE.md)     | What the tests reach and what they leave out           |
| [`ACCESSIBILITY.md`](https://github.com/erskordi/Autonomous_Fed/blob/src/ACCESSIBILITY.md)     | How the figures and tables are made readable, and gaps |
| [`SECURITY.md`](https://github.com/erskordi/Autonomous_Fed/blob/src/SECURITY.md)               | How to report a vulnerability                          |
| [`CODE_OF_CONDUCT.md`](https://github.com/erskordi/Autonomous_Fed/blob/src/CODE_OF_CONDUCT.md) | Conduct and research integrity                         |

## Contributing

This is official research of the University of Miami, and only its three authors change the code. Bug reports, reproducibility problems and questions are welcome as [issues](https://github.com/erskordi/Autonomous_Fed/issues); pull requests from outside the team are closed without review. [`CONTRIBUTING.md`](https://github.com/erskordi/Autonomous_Fed/blob/src/CONTRIBUTING.md) explains why and describes the workflow for the authors.

## Citing

Cite the software with the metadata in [`CITATION.cff`](https://github.com/erskordi/Autonomous_Fed/blob/src/CITATION.cff), or with:

```bibtex
@misc{autofed,
  author = {Sunder, Nikhil and Skordilis, Erotokritos and Delikouras, Stefanos},
  title  = {autofed: Reinforcement Learning for Monetary Policy},
  year   = {2026},
  note   = {Version 0.0.2},
  url    = {https://github.com/erskordi/Autonomous_Fed}
}
```

## Reference

Hinterlang, N. and Tänzer, A. (2021). "Optimal Monetary Policy Using Reinforcement Learning." Deutsche Bundesbank Discussion Paper No. 51/2021.

The full bibliography is in `references/bibliography`.

## Authors

Nikhil Sunder, Erotokritos Skordilis and Stefanos Delikouras, University of Miami. See [`AUTHORS.md`](https://github.com/erskordi/Autonomous_Fed/blob/src/AUTHORS.md).

## License

MIT. See [`LICENSE`](https://github.com/erskordi/Autonomous_Fed/blob/src/LICENSE).

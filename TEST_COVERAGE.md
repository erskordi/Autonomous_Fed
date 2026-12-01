# Test Coverage

How the package is tested, how much of it the tests reach, and what they leave out.

## Running the tests

```bash
uv sync --extra rl      # the tests need PyTorch, TorchRL and TensorDict
uv run pytest           # prints the coverage table; writes htmlcov/ and coverage.xml
```

Open `htmlcov/index.html` for a line-by-line view. `[tool.pytest.ini_options]` in
`pyproject.toml` holds the options, and `[tool.coverage.*]` the coverage settings.

## Snapshot

Measured on 1 December 2026 with the locked dependencies, on Linux with Python 3.13:
**25 tests, all passing, 76% of 3,111 statements.**

| Part of the package | Statements |  Missed | Coverage |
| ------------------- | ---------: | ------: | -------: |
| `autofed.rl`        |      1,120 |     118 |      89% |
| `autofed.nonlinear` |        832 |     159 |      81% |
| `autofed.linear`    |        379 |     119 |      69% |
| Top-level modules   |        780 |     337 |      57% |
| **Total**           |  **3,111** | **733** |  **76%** |

The three test files:

| File                      | Tests | What it exercises                                                   |
| ------------------------- | ----: | ------------------------------------------------------------------- |
| `tests/test_core.py`      |     6 | Data panel, benchmark rules, the restricted SVAR, exhibit numbering |
| `tests/test_nonlinear.py` |     3 | Scaler, NARX search and round trip, the neural state-space model    |
| `tests/test_rl.py`        |    16 | Environments, reward, agents, selection, evaluation, robustness     |

## Least-covered modules

| Module                       | Coverage | What is missing                                      |
| ---------------------------- | -------: | ---------------------------------------------------- |
| `autofed/plots.py`           |      14% | Almost every plotting function                       |
| `autofed/linear/tvp.py`      |      24% | The TVP anchor specification and the conditional fit |
| `autofed/linear/forecast.py` |      28% | The one-step, rolling and expanding forecasts        |
| `autofed/export.py`          |      28% | Notebook-to-PDF export                               |
| `autofed/artifacts.py`       |      35% | Saving and loading frames                            |
| `autofed/rl/transitions.py`  |      51% | The NARX and NSSM transitions                        |

## What the tests do not establish

- **The notebooks.** No test executes a notebook. `scripts/run_notebooks.sh` runs them end
  to end and stops at the first failure, which shows that they run, not that their numbers
  are right.
- **Trained policies.** The tests train on a small budget to exercise the code paths. They
  say nothing about the quality of a policy trained with the full settings.
- **Data download.** `fetch_macro_panel` needs a FRED key and the network, and is not
  called by the tests.
- **Figures.** Plotting code is checked only where a test happens to call it; no test looks
  at a rendered figure.

## Targets

- Coverage does not fall from one commit to the next (`codecov.yml`: project target
  `auto`).
- New and changed lines are at least 80% covered (`codecov.yml`: patch target).
- The modules in the table above are the first to bring up, starting with the forecasts
  and the TVP specification, whose numbers appear in the paper's tables.

These targets take effect once a CI job uploads coverage to Codecov; until then they are
checked by reading the table `pytest` prints.

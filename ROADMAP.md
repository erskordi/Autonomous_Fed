# Roadmap

Where the project is going, in the order the work is planned. It is a statement of intent
and carries no dates. `CHANGELOG.md` records what has been done.

## Now: settle the United States model

- **Reward specification.** Run the reinforcement-learning notebooks under the four
  combinations of the two optional reward terms, the fixed-cost penalty
  (`penalty_weight`) and interest-rate smoothing (`omega_di`), and compare the
  counterfactual policy-rate paths.
- **Environment validity.** Two of the four estimated economies, the TVP-SVAR-SV and the
  NSSM, currently fail the transmission check of notebook 07 (a sustained rate increase
  must lower inflation) and are left out of training. Re-anchor or restrict them so they
  pass, or document why they cannot serve as policy environments.
- **Network documentation.** Record the architecture of every actor and critic (layers,
  dimensions, parameter counts) in a form that can go into the paper.
- **Figures.** Calendar dates on the time axis of every counterfactual figure.

## Next: a second economy

- Estimate the same economies for Japan and train a single agent for the Bank of Japan
  with the method used for the United States, with matching tables and figures.

## Later: two central banks

- A sequential setting in which the Federal Reserve moves first and the Bank of Japan
  responds, each agent observing its own economy and the other's action.

## Package and repository

| Item                                                                        | State       |
| --------------------------------------------------------------------------- | ----------- |
| Lint and format with ruff, configuration in `pyproject.toml`                | Done        |
| Static types: `mypy src` clean                                              | Done        |
| Pre-commit hooks                                                            | Done        |
| Root documents (this file and its neighbours)                               | Done        |
| `LICENSE` text brought in line with the MIT declaration in `pyproject.toml` | Done        |
| `CITATION.cff` completed (title, version, licence, preferred citation)      | Done        |
| Tests: raise coverage from 76%; see `TEST_COVERAGE.md` for the weak modules | In progress |
| Continuous integration: lint, types and tests on every push                 | To do       |
| Coverage reporting through Codecov (needs the CI job)                       | To do       |
| Documentation site built with Sphinx                                        | To do       |
| Final drafts of the linear, non-linear and reinforcement-learning notebooks | In progress |
| GitHub repository set-up: issue templates and repository settings           | To do       |
| Final structure of the repository for publication                           | To do       |

## Publication

- The paper, with its bibliography and replication instructions.
- An archived release with a DOI, cited from `CITATION.cff`.

# Contributing

Autonomous Fed is official research of the University of Miami. Its results go into work
that carries the authors' names, so the set of people who may change the code is closed.

**Only three people contribute to this repository:** Nikhil Sunder, Erotokritos Skordilis
and Stefanos Delikouras.

## If you are not one of the three

You are welcome to read, run, fork and cite the project. The code is under the MIT License,
and `CITATION.cff` says how to cite it.

| You want to                                   | What to do                                                                              |
| --------------------------------------------- | --------------------------------------------------------------------------------------- |
| Report a bug or a result you cannot reproduce | Open an issue. See "A useful issue" below.                                              |
| Ask a question about the method or the code   | Open an issue.                                                                          |
| Report a security problem                     | Email the maintainers; see `SECURITY.md`. Do not open an issue.                         |
| Propose a change to the code                  | Describe it in an issue. Pull requests from outside the team are closed without review. |
| Build on the project                          | Fork it under the terms of the licence.                                                 |

Closing an outside pull request is not a judgement of its quality. The authors have to be
able to account for every line behind a published result, and that is not possible for code
they did not write or commission.

### A useful issue

- The `autofed` version, the Python version, and the operating system.
- The notebook or the function involved, and the full error message.
- For a result that differs: the number you expected, the number you got, and the data
  vintage (the date in `notebooks/artifacts/data/macro_panel.json`).

Everyone who takes part is expected to follow `CODE_OF_CONDUCT.md`.

## For the three contributors

### Setup

```bash
uv sync --extra rl --extra notebooks   # the `dev` group is installed by default
uvx pre-commit install                 # commit-stage and push-stage git hooks
export FRED_API_KEY=...                # only notebook 00 needs it
```

### Before you commit

1. **Sign off.** Commit with `git commit -s`. `DCO.md` explains what the sign-off certifies.
2. **Let the hooks pass.** They run `ruff check`, `ruff format`, `mypy src` and `bandit`,
   check that `uv.lock` matches `pyproject.toml`, and tidy whitespace, YAML, TOML, JSON and
   Markdown. Run them by hand with `uvx pre-commit run --all-files`.
3. **Run the tests.** `uv run pytest`. The push-stage hook runs them again.
4. **Record the change.** Add a line under "Unreleased" in `CHANGELOG.md` for anything a
   user of the package or a reader of the notebooks would notice.

### Code

- Lines wrap at 100 columns; the formatter decides the layout.
- Public functions, classes and methods have Google-style docstrings.
- `mypy src` reports no errors. Prefer a precise type to `# type: ignore`; when an ignore is
  unavoidable, give its error code and the reason.
- Every module starts with the MIT licence header.
- Raise the project's own exceptions from `autofed.exceptions` for bad data, bad
  configuration and unreadable artifacts.

### Notebooks

- Reusable code belongs in `src/autofed`; a notebook holds the narrative, the configuration
  and the exhibits. `notebooks/README.md` gives the run order and the conventions.
- Notebook 07 writes the reinforcement-learning configuration that 08 to 11 read. After a
  change to the reward, the environments or `autofed.rl`, re-run from 07.
- `scripts/run_notebooks.sh 07` runs the notebooks in order from 07 and opens the run
  monitor; with no argument it runs all of them.
- Only notebook 00 downloads data. Re-run it deliberately: a new vintage changes every
  number downstream.

### Never commit

- An API key, a token, or a `.env` file.
- Data the project may not redistribute.
- Results that were edited by hand.

### Branches

Day-to-day work happens on the `src` branch. `main` is the default branch.

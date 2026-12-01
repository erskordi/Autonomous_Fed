# Security Policy

`autofed` is research software maintained by three people at the University of Miami. It
has no dedicated security team, and reports are handled on a best-effort basis.

## Supported versions

Only the latest release receives fixes.

| Version           | Supported |
| ----------------- | --------- |
| 0.0.2 (latest)    | Yes       |
| 0.0.1 and earlier | No        |

## Reporting a vulnerability

Please do not open a public issue for a security problem. Email both maintainers instead:

- Nikhil Sunder, <nss106@miami.edu>
- Erotokritos Skordilis, <eskordilis@bus.miami.edu>

Include:

- the version of `autofed` (`python -c "import autofed; print(autofed.__version__)"`) and of
  Python;
- what you did, what happened, and what you expected;
- the smallest example that reproduces it, if you have one;
- whether the problem is already public.

We will acknowledge the report, tell you whether we can reproduce it, and credit you in the
changelog when a fix is released unless you prefer otherwise. There is no bug bounty.

## What is in scope

- **Loading saved models.** Trained economies and policies are read with
  `torch.load(..., weights_only=True)`. A way to make a saved `.pt` or `.json` artifact run
  code on load is in scope.
- **The FRED API key.** The key is read from the `FRED_API_KEY` environment variable or
  passed as an argument, and is never written to an artifact. A path that stores or prints
  it is in scope.
- **The run monitor.** `scripts/watch_exhibits.py` listens on `127.0.0.1` only and serves
  PNG files from under `notebooks/`. A way to read other files through it, or to reach it
  from another machine in its default configuration, is in scope.
- **Dependencies.** A vulnerable dependency that `autofed` cannot be used without.

Out of scope: results that differ from a published paper (open an ordinary issue), and
problems that need an attacker who already controls the machine or the Python environment.

## For the maintainers

- Never commit an API key, a token or a `.env` file. The `detect-private-key` hook catches
  only some of these.
- `uv run pip-audit` lists known vulnerabilities in the locked dependencies.
- `uv run bandit -c pyproject.toml -r src` scans the package. Bandit at medium severity and
  above also runs as a pre-commit hook.

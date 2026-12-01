# MIT License
# Copyright (c) 2026 Nikhil Sunder
# SPDX-License-Identifier: MIT
# The page's TeX table maps commands to Greek letters and mathematical symbols on purpose.
"""Run monitor for the Autonomous Fed notebook pipeline.

Serves a local page that shows, live, what ``scripts/run_notebooks.sh`` is doing: the state of
every notebook in the run, the cell the running notebook is on, the reward configuration the RL
notebooks train under, and every figure and table as it is written to ``notebooks/figures``.

The runner starts this module by itself; it can also be run alone to browse the exhibits on disk.
It reads files only and binds to the loopback interface.

Example:
    $ python scripts/watch_exhibits.py                 # http://127.0.0.1:8765
    $ python scripts/watch_exhibits.py --port 9000 --no-browser
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import threading
import time
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Final
from urllib.parse import quote, unquote, urlsplit

#: Line nbconvert writes, at debug level, immediately before the source of each cell it executes.
CELL_MARK: Final = "[NbConvertApp] Executing cell:"
#: ``fig_07_01_reward_function.png`` -> ("fig", "07", "01", "reward_function").
EXHIBIT_RE: Final = re.compile(r"^(fig|tab)_(\d+)_(\d+)_(.+)\.png$")
#: Keys of ``artifacts/rl/config.json`` shown on the page, in display order.
CONFIG_KEYS: Final = (
    "pi_star",
    "omega_pi",
    "omega_y",
    "omega_di",
    "penalty_weight",
    "penalty_band",
    "gamma",
    "t_max",
    "stop_pi_band",
    "stop_y_band",
    "action_high",
    "total_timesteps",
    "q_episodes",
    "economies",
    "seed",
)
#: Notebook that writes ``artifacts/rl/config.json``; until it has run, the file is the previous run's.
CONFIG_NOTEBOOK: Final = "07_rl_environments.ipynb"
#: Terminal colour codes, which IPython puts in the tracebacks nbconvert logs.
ANSI_RE: Final = re.compile(r"\x1b\[[0-9;]*m")
MAX_TABLE_ROWS: Final = 80
GIT_TTL: Final = 20.0
#: What reading and summarising the run's files can raise; the page reports these.
STATE_ERRORS: Final = (OSError, ValueError, LookupError, TypeError, AttributeError)


@dataclass(frozen=True, slots=True)
class Paths:
    """Locations the monitor reads.

    Attributes:
        root: Repository root.
        notebooks: ``notebooks`` directory; nothing outside it is ever served.
        figures: Exhibit tree, one folder per notebook.
        artifacts: Artifact tree written by the notebooks.
        logs: Runner logs, one per notebook, and the event file.
        events: Tab-separated event file appended to by the runner.
    """

    root: Path
    notebooks: Path
    figures: Path
    artifacts: Path
    logs: Path
    events: Path

    @classmethod
    def from_root(cls, root: Path) -> Paths:
        """Build the layout under ``root``.

        Raises:
            NotADirectoryError: If ``root`` has no ``notebooks`` directory.
        """
        root = root.resolve()
        notebooks = root / "notebooks"
        if not notebooks.is_dir():
            raise NotADirectoryError(f"no notebooks directory under {root}")
        logs = notebooks / "logs"
        return cls(
            root=root,
            notebooks=notebooks,
            figures=notebooks / "figures",
            artifacts=notebooks / "artifacts",
            logs=logs,
            events=logs / "run_events.tsv",
        )


@dataclass(frozen=True, slots=True)
class Event:
    """One line of the runner's event file.

    Attributes:
        time: Seconds since the epoch.
        run_id: Identifier shared by every event of one runner invocation.
        kind: ``begin``, ``plan``, ``start``, ``ok``, ``fail`` or ``end``.
        notebook: Notebook file name, empty for ``begin`` and ``end``.
        value: Runner PID for ``begin``, seconds for ``ok`` and ``fail``, final status for ``end``.
    """

    time: float
    run_id: str
    kind: str
    notebook: str
    value: str


_CACHE: dict[tuple[str, Path], tuple[float, int, Any]] = {}
_CACHE_LOCK = threading.Lock()


def cached[T](kind: str, path: Path, loader: Callable[[Path], T]) -> T | None:
    """Return ``loader(path)``, reloading only when the file's size or modification time changed.

    Returns ``None`` when the file is missing or unreadable, which is routine here: notebooks clear
    their exhibit folder when they start and rewrite files while this module is reading.
    """
    try:
        stat = path.stat()
    except OSError:
        return None
    key = (kind, path)
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
    if hit is not None and hit[0] == stat.st_mtime and hit[1] == stat.st_size:
        return hit[2]  # type: ignore[no-any-return]
    try:
        value = loader(path)
    except (OSError, ValueError, csv.Error):  # json.JSONDecodeError is a ValueError
        return None
    with _CACHE_LOCK:
        _CACHE[key] = (stat.st_mtime, stat.st_size, value)
    return value


def load_json(path: Path) -> Any:
    """Parse a JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def count_code_cells(path: Path) -> int:
    """Number of cells nbconvert will execute: code cells with a non-blank source."""
    cells = load_json(path).get("cells", [])
    return sum(
        1
        for cell in cells
        if cell.get("cell_type") == "code" and "".join(cell.get("source", "")).strip()
    )


def load_table(path: Path) -> dict[str, Any]:
    """Read a table exhibit's CSV as a header, at most ``MAX_TABLE_ROWS`` rows, and the full row count."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise ValueError(f"empty table: {path}")
    return {
        "header": rows[0],
        "rows": rows[1 : 1 + MAX_TABLE_ROWS],
        "total": len(rows) - 1,
    }


def scan_log(path: Path) -> dict[str, Any]:
    """Count the cells nbconvert has started and return the first line of the latest one."""
    started, current, expect_source = 0, "", False
    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.rstrip("\n")
            if line == CELL_MARK:
                started, current, expect_source = started + 1, "", True
            elif expect_source and line.strip():
                current, expect_source = line.strip()[:160], False
    return {"started": started, "current": current}


def tail(path: Path, lines: int) -> str:
    """Last ``lines`` lines of a text file without colour codes, or an empty string if it cannot be read."""
    try:
        return ANSI_RE.sub(
            "",
            "\n".join(
                path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
            ),
        )
    except OSError:
        return ""


def failure_excerpt(path: Path) -> str:
    """The failing cell and its traceback from a notebook's log, or the last 60 lines if it has none."""
    text = tail(path, 400)
    marker = text.rfind("An error occurred while executing the following cell:")
    return text[marker:] if marker >= 0 else "\n".join(text.splitlines()[-60:])


def read_events(path: Path) -> list[Event]:
    """Parse the event file, skipping lines that are malformed or half-written."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    events: list[Event] = []
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) != 5:
            continue
        try:
            stamp = float(parts[0])
        except ValueError:
            continue
        events.append(
            Event(
                time=stamp,
                run_id=parts[1],
                kind=parts[2],
                notebook=parts[3],
                value=parts[4],
            )
        )
    return events


def pid_alive(pid: int) -> bool:
    """Whether a process with this PID exists."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _seconds(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def build_run(events: list[Event], now: float) -> dict[str, Any] | None:
    """Summarise the most recent run: one step per planned notebook, overall status and an ETA.

    The ETA uses each notebook's duration in the latest earlier run in which it succeeded, and is
    ``None`` unless every unfinished notebook has one.
    """
    if not events:
        return None
    run_id = events[-1].run_id
    previous: dict[str, float] = {}
    for event in events:
        seconds = _seconds(event.value)
        if event.run_id != run_id and event.kind == "ok" and seconds is not None:
            previous[event.notebook] = seconds

    current = [event for event in events if event.run_id == run_id]
    steps: dict[str, dict[str, Any]] = {}
    pid: int | None = None
    status, ended = "running", None
    for event in current:
        step = steps.get(event.notebook)
        if event.kind == "begin":
            pid = int(event.value) if event.value.isdigit() else None
        elif event.kind == "plan":
            steps[event.notebook] = {
                "name": event.notebook,
                "state": "pending",
                "started": None,
                "seconds": None,
                "previous": previous.get(event.notebook),
            }
        elif event.kind == "start" and step is not None:
            step.update(state="running", started=event.time)
        elif event.kind in ("ok", "fail") and step is not None:
            step.update(
                state="ok" if event.kind == "ok" else "failed",
                seconds=_seconds(event.value),
            )
        elif event.kind == "end":
            status, ended = event.value or "ok", event.time
    if status == "running" and pid is not None and not pid_alive(pid):
        status = "interrupted"

    remaining: float | None = 0.0
    for step in steps.values():
        if step["state"] == "running" and status != "running":
            step["state"] = "interrupted"
        if step["state"] not in ("pending", "running") or remaining is None:
            continue
        if step["previous"] is None:
            remaining = None
        elif step["state"] == "pending":
            remaining += step["previous"]
        else:
            remaining += max(step["previous"] - (now - step["started"]), 0.0)
    return {
        "id": run_id,
        "status": status,
        "started": current[0].time,
        "ended": ended,
        "steps": list(steps.values()),
        "eta": remaining if status == "running" else None,
    }


def list_exhibits(paths: Paths, run_started: float) -> list[dict[str, Any]]:
    """Every PNG under the figure tree, grouped by notebook, with its manifest entry and table data.

    Labels, titles and notes come from the notebook's ``manifest.json`` when it lists the file and
    from the file name otherwise. An exhibit is ``fresh`` if it was written since the run started.
    """
    if not paths.figures.is_dir():
        return []
    groups: list[dict[str, Any]] = []
    for folder in sorted(entry for entry in paths.figures.iterdir() if entry.is_dir()):
        manifest = cached("json", folder / "manifest.json", load_json)
        listed: dict[str, dict[str, Any]] = {}
        if isinstance(manifest, dict):
            for item in manifest.get("exhibits", []):
                if isinstance(item, dict) and isinstance(item.get("file"), str):
                    listed[item["file"]] = item
        items: list[dict[str, Any]] = []
        for png in sorted(folder.glob("*.png")):
            try:
                mtime = png.stat().st_mtime
            except OSError:
                continue
            info, match = listed.get(png.name, {}), EXHIBIT_RE.match(png.name)
            kind = info.get("kind") or (
                "table" if png.name.startswith("tab_") else "figure"
            )
            label, title = png.stem, ""
            if match is not None:
                label = f"{'Figure' if match[1] == 'fig' else 'Table'} {int(match[2])}.{int(match[3])}"
                title = match[4].replace("_", " ")
            relative = png.relative_to(paths.notebooks).as_posix()
            items.append(
                {
                    "file": png.name,
                    "kind": kind,
                    "label": info.get("label") or label,
                    "title": info.get("title") or title,
                    "note": info.get("note") or "",
                    "mtime": mtime,
                    "fresh": mtime >= run_started,
                    "url": f"/files/{quote(relative)}?v={int(mtime)}",
                    "table": cached("csv", png.with_suffix(".csv"), load_table)
                    if kind == "table"
                    else None,
                }
            )
        heading = manifest.get("title") if isinstance(manifest, dict) else None
        groups.append(
            {"notebook": folder.name, "title": heading or "", "exhibits": items}
        )
    return groups


def recent_artifacts(
    paths: Paths, since: float, limit: int = 8
) -> list[dict[str, Any]]:
    """The ``limit`` most recently written artifact files modified at or after ``since``."""
    found: list[dict[str, Any]] = []
    if not paths.artifacts.is_dir():
        return found
    for path in paths.artifacts.rglob("*"):
        if any(
            part.startswith("_") for part in path.relative_to(paths.artifacts).parts
        ):
            continue
        try:
            if path.is_file() and path.stat().st_mtime >= since:
                found.append(
                    {
                        "path": path.relative_to(paths.artifacts).as_posix(),
                        "mtime": path.stat().st_mtime,
                    }
                )
        except OSError:
            continue
    return sorted(found, key=lambda item: item["mtime"], reverse=True)[:limit]


_GIT: dict[str, Any] = {"at": 0.0, "value": None}


def git_info(root: Path, now: float) -> dict[str, Any] | None:
    """Branch, short commit and number of uncommitted paths, refreshed every ``GIT_TTL`` seconds."""
    if now - _GIT["at"] < GIT_TTL:
        return _GIT["value"]  # type: ignore[no-any-return]

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return done.stdout

    try:
        value: dict[str, Any] | None = {
            "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
            "commit": git("rev-parse", "--short", "HEAD").strip(),
            "dirty": len(git("status", "--porcelain").splitlines()),
        }
    except (OSError, subprocess.SubprocessError):
        value = None
    _GIT.update(at=now, value=value)
    return value


def build_state(paths: Paths) -> dict[str, Any]:
    """Everything the page shows, as one JSON-serialisable mapping."""
    now = time.time()
    run = build_run(read_events(paths.events), now)
    run_started = run["started"] if run is not None else 0.0

    active: dict[str, Any] | None = None
    failure: dict[str, Any] | None = None
    for step in run["steps"] if run is not None else []:
        log = paths.logs / f"{Path(step['name']).stem}.log"
        if step["state"] == "running":
            scan = cached("log", log, scan_log) or {"started": 0, "current": ""}
            active = {
                "name": step["name"],
                "started": step["started"],
                "previous": step["previous"],
                "cells_total": cached(
                    "cells", paths.notebooks / step["name"], count_code_cells
                ),
                "cells_started": scan["started"],
                "current": scan["current"],
            }
        elif step["state"] == "failed":
            failure = {"name": step["name"], "log": failure_excerpt(log)}

    config_path = paths.artifacts / "rl" / "config.json"
    raw = cached("json", config_path, load_json)
    config: dict[str, Any] | None = None
    if isinstance(raw, dict):
        written = config_path.stat().st_mtime if config_path.exists() else 0.0
        awaited = any(
            step["name"] == CONFIG_NOTEBOOK and step["state"] in ("pending", "running")
            for step in (run["steps"] if run is not None else [])
        )
        config = {
            "values": {key: raw[key] for key in CONFIG_KEYS if key in raw},
            "written": written,
            "stale": awaited and written < run_started,
        }

    return {
        "now": now,
        "repo": paths.root.name,
        "git": git_info(paths.root, now),
        "run": run,
        "active": active,
        "failure": failure,
        "config": config,
        "groups": list_exhibits(paths, run_started),
        "artifacts": recent_artifacts(paths, run_started) if run is not None else [],
    }


def make_handler(paths: Paths) -> type[BaseHTTPRequestHandler]:
    """Request handler class bound to ``paths``."""
    served_root = paths.notebooks.resolve()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, content_type: str, body: bytes) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the tab was closed or reloaded mid-response

        def do_GET(self) -> None:
            route = unquote(urlsplit(self.path).path)
            if route == "/":
                self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
            elif route == "/api/ping":
                self._send(200, "application/json", b'{"ok": true}')
            elif route == "/api/state":
                try:
                    body = json.dumps(build_state(paths)).encode("utf-8")
                except STATE_ERRORS as error:  # report it on the page instead of killing the request thread
                    self._send(
                        500,
                        "application/json",
                        json.dumps({"error": repr(error)}).encode("utf-8"),
                    )
                    return
                self._send(200, "application/json", body)
            elif route.startswith("/files/"):
                target = (served_root / route.removeprefix("/files/")).resolve()
                if (
                    target.suffix != ".png"
                    or not target.is_relative_to(served_root)
                    or not target.is_file()
                ):
                    self._send(404, "text/plain; charset=utf-8", b"not found")
                    return
                try:
                    self._send(200, "image/png", target.read_bytes())
                except OSError:
                    self._send(404, "text/plain; charset=utf-8", b"not found")
            else:
                self._send(404, "text/plain; charset=utf-8", b"not found")

        def log_message(self, format: str, *args: Any) -> None:
            return  # one line per two-second poll would bury anything useful

    return Handler


PAGE: Final = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Autonomous Fed: run monitor</title>
<style>
:root{--bg:#f6f5f1;--card:#fff;--ink:#1c1c1a;--mute:#6b6a64;--line:#dedcd3;--accent:#1f4e79;--ok:#2e6b3a;--bad:#a12b2b;
--run:#b06a00;--code:#f1efe8}
@media (prefers-color-scheme:dark){:root{--bg:#161614;--card:#1f1f1c;--ink:#e9e7df;--mute:#9a988f;--line:#34332e;
--accent:#8db4dc;--ok:#7fc18c;--bad:#e58a8a;--run:#e0a653;--code:#2a2925}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 -apple-system,"Helvetica Neue",
sans-serif;font-variant-numeric:tabular-nums}
header{display:flex;gap:14px;align-items:baseline;flex-wrap:wrap;padding:14px 24px;border-bottom:1px solid var(--line);
position:sticky;top:0;background:var(--bg);z-index:5}
h1{font:600 17px Georgia,serif;margin:0}.mute{color:var(--mute)}.mono{font-family:ui-monospace,Menlo,monospace;font-size:12px}
.chip{border:1px solid var(--line);border-radius:3px;padding:1px 7px;font-size:12px;white-space:nowrap}
.s-running{color:var(--run);border-color:var(--run)}.s-ok{color:var(--ok);border-color:var(--ok)}
.s-failed,.s-interrupted,.s-aborted{color:var(--bad);border-color:var(--bad)}
#layout{display:grid;grid-template-columns:300px 1fr;gap:20px;padding:20px 24px;align-items:start}
aside{position:sticky;top:66px;display:grid;gap:14px;max-height:calc(100vh - 80px);overflow:auto;padding-right:2px}
.card{background:var(--card);border:1px solid var(--line);border-radius:4px;padding:12px 14px}
.card h2{font:600 11px sans-serif;letter-spacing:.07em;text-transform:uppercase;color:var(--mute);margin:0 0 8px}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin:6px 0}.bar i{display:block;height:100%;
background:var(--accent)}
.step{display:grid;grid-template-columns:14px 1fr auto;gap:6px;padding:3px 0;align-items:baseline}
.dot{width:8px;height:8px;border-radius:50%;background:var(--line);display:inline-block}
.d-ok{background:var(--ok)}.d-failed,.d-interrupted{background:var(--bad)}.d-running{background:var(--run);
animation:pulse 1.2s infinite}@keyframes pulse{50%{opacity:.3}}
.kv{display:grid;grid-template-columns:auto 1fr;gap:2px 12px}.kv dt{color:var(--mute)}.kv dd{margin:0;text-align:right}
.flag{display:flex;justify-content:space-between;padding:2px 0}.on{color:var(--ok);font-weight:600}.off{color:var(--mute)}
.warn{color:var(--run);font-size:12px;margin-top:6px}
pre{background:var(--code);padding:10px;border-radius:3px;overflow:auto;max-height:340px;margin:8px 0 0;font-size:12px}
#tools{display:flex;gap:14px;align-items:center;margin-bottom:12px}#q{flex:1;max-width:320px;padding:5px 8px;
border:1px solid var(--line);border-radius:3px;background:var(--card);color:var(--ink)}
details{background:var(--card);border:1px solid var(--line);border-radius:4px;margin-bottom:12px}
summary{cursor:pointer;padding:10px 14px;display:flex;gap:10px;align-items:baseline}summary b{font:600 15px Georgia,serif}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(440px,1fr));gap:14px;padding:4px 14px 14px}
figure{margin:0;border:1px solid var(--line);border-radius:3px;padding:10px;min-width:0}
figure.fresh{border-color:var(--accent)}figcaption{margin-bottom:8px}figcaption b{margin-right:6px}
.new{color:var(--accent);font-size:11px;text-transform:uppercase;letter-spacing:.06em;margin-left:6px}
figure img{max-width:100%;height:auto;display:block;cursor:zoom-in;background:#fff}
.note{color:var(--mute);font-size:12px;margin-top:8px}.tw{overflow:auto;max-height:420px}
table{border-collapse:collapse;font-size:12.5px;width:100%}th,td{padding:3px 8px;border-bottom:1px solid var(--line);
text-align:left;white-space:nowrap}th{position:sticky;top:0;background:var(--card);border-bottom:2px solid var(--ink)}
td.n,th.n{text-align:right}
#box{position:fixed;inset:0;background:rgba(0,0,0,.85);display:none;align-items:center;justify-content:center;z-index:9;
cursor:zoom-out}#box img{max-width:96vw;max-height:96vh;background:#fff}
#lost{display:none;background:var(--bad);color:#fff;padding:6px 24px}a{color:var(--accent)}
@media (max-width:900px){#layout{grid-template-columns:1fr}aside{position:static;max-height:none}}
#layout{grid-template-columns:300px minmax(0,1fr)}
aside{grid-template-columns:minmax(0,1fr);overflow-x:hidden}.card{min-width:0}
aside pre{white-space:pre-wrap;overflow-wrap:anywhere}.kv dd,.warn,.flag span{min-width:0;overflow-wrap:anywhere}
.step span{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.tex{font-family:"STIX Two Math","Cambria Math","Latin Modern Math",Georgia,serif;font-size:1.15em;white-space:nowrap}
.tex sub,.tex sup{font-size:.72em;line-height:0}
.tex .ss{display:inline-flex;flex-direction:column;vertical-align:middle;font-size:.72em;line-height:1.05;margin-left:.05em}
.tex .ss sub,.tex .ss sup{font-size:1em;line-height:inherit;vertical-align:baseline}
code.raw{font-size:.9em;color:var(--mute)}
</style></head><body>
<div id="lost">Monitor process not reachable. The page shows the last state it received.</div>
<header><h1>Autonomous Fed: run monitor</h1><span id="git" class="mute mono"></span><span id="status"></span>
<span id="tick" class="mute" style="margin-left:auto"></span></header>
<div id="layout"><aside>
<div class="card"><h2>Run</h2><div id="run"></div></div>
<div class="card"><h2>Running now</h2><div id="active"></div></div>
<div class="card"><h2>Pipeline</h2><div id="steps"></div></div>
<div class="card"><h2>Reward configuration</h2><div id="config"></div></div>
<div class="card"><h2>Latest artifacts</h2><div id="artifacts"></div></div>
</aside><main>
<div id="failure"></div>
<div id="tools"><input id="q" placeholder="Filter exhibits by label, title or file">
<label><input type="checkbox" id="fresh"> This run only</label><span id="count" class="mute"></span></div>
<div id="groups"></div></main></div>
<div id="box"><img alt=""></div>
<script>
"use strict";
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const clock = (t) => t ? new Date(t * 1000).toLocaleTimeString([], {hour12: false}) : "-";
const dur = (s) => {
  if (s == null) return "-";
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), x = s % 60, p = (v) => String(v).padStart(2, "0");
  return h ? `${h}h ${p(m)}m` : m ? `${m}m ${p(x)}s` : `${x}s`;
};
const seen = new Map();
const put = (el, html) => { if (seen.get(el) !== html) { el.innerHTML = html; seen.set(el, html); } };
const bar = (f) => `<div class="bar"><i style="width:${Math.max(0, Math.min(1, f)) * 100}%"></i></div>`;
const kv = (pairs) => `<dl class="kv">${pairs.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>`;
const opened = new Map();
let state = null;

const SYMBOL = {alpha: "<i>α</i>", beta: "<i>β</i>", gamma: "<i>γ</i>", delta: "<i>δ</i>", epsilon: "<i>ϵ</i>", varepsilon: "<i>ε</i>",
  zeta: "<i>ζ</i>", eta: "<i>η</i>", theta: "<i>θ</i>", kappa: "<i>κ</i>", lambda: "<i>λ</i>", mu: "<i>μ</i>", nu: "<i>ν</i>", xi: "<i>ξ</i>",
  pi: "<i>π</i>", rho: "<i>ρ</i>", sigma: "<i>σ</i>", tau: "<i>τ</i>", phi: "<i>ϕ</i>", varphi: "<i>φ</i>", chi: "<i>χ</i>", psi: "<i>ψ</i>",
  omega: "<i>ω</i>", Gamma: "Γ", Delta: "Δ", Theta: "Θ", Lambda: "Λ", Pi: "Π", Sigma: "Σ", Phi: "Φ", Psi: "Ψ", Omega: "Ω", ell: "ℓ",
  times: "×", cdot: "·", pm: "±", le: "≤", leq: "≤", ge: "≥", geq: "≥", neq: "≠", approx: "≈", infty: "∞", partial: "∂", sum: "∑",
  ldots: "…", dots: "…", to: "→", in: "∈", quad: "\u2003"};
const ACCENT = {hat: "\u0302", bar: "\u0304", tilde: "\u0303", dot: "\u0307"};

// A small TeX-to-HTML converter for exhibit labels: Greek letters, sub- and superscripts, accents and
// spacing. It throws on a command it does not know, and rich() then shows that expression as source.
function tex(src) {
  let i = 0;
  const atom = () => {
    const c = src[i++];
    if (c === undefined) return "";
    if (c === "{") { const inner = seq("}"); i++; return inner; }
    if (c !== "\\") return /[A-Za-z]/.test(c) ? `<i>${c}</i>` : c === "-" ? "−" : esc(c);
    const word = /^[A-Za-z]+/.exec(src.slice(i));
    if (!word) { const s = src[i++]; return s === "," ? "\u2009" : " ;:".includes(s) ? " " : s === "!" ? "" : esc(s ?? ""); }
    i += word[0].length;
    while (src[i] === " ") i++;
    const name = word[0];
    if (name in SYMBOL) return SYMBOL[name];
    if (name in ACCENT) return atom().replace(/(<\/i>)?$/, `${ACCENT[name]}$1`);
    if (name === "mathrm" || name === "text") return atom().replace(/<\/?i>/g, "");
    throw new Error(`unsupported TeX command: ${name}`);
  };
  const seq = (end) => {
    let out = "";
    while (i < src.length && src[i] !== end) {
      if (src[i] === " ") { i++; continue; }
      let base = "", sup = "", sub = "";
      if (src[i] !== "^" && src[i] !== "_") base = atom();
      while (src[i] === "^" || src[i] === "_") { if (src[i++] === "^") sup += atom(); else sub += atom(); }
      if (end === undefined && out && ["−", "+", "="].includes(base)) base = `\u2009${base}\u2009`;
      if (end === undefined && base === ",") base = ",\u2009";
      out += base + (sup && sub ? `<span class="ss"><sup>${sup}</sup><sub>${sub}</sub></span>` : sup ? `<sup>${sup}</sup>` : sub ? `<sub>${sub}</sub>` : "");
    }
    return out;
  };
  return seq(undefined);
}

// Escape text and render each $...$ span in it as mathematics.
function rich(text) {
  return String(text ?? "").split(/\$(\S(?:[^$]*\S)?)\$/).map((part, k) => {
    if (k % 2 === 0) return esc(part);
    try { return `<span class="tex">${tex(part)}</span>`; } catch (error) { return `<code class="raw">$${esc(part)}$</code>`; }
  }).join("");
}

function cell(v) {
  const n = Number(v);
  if (v.trim() === "" || !Number.isFinite(n)) return [rich(v), false];
  if (/^[+-]?\d+$/.test(v.trim())) return [esc(v), true];
  const a = Math.abs(n);
  const t = a >= 1000 ? n.toLocaleString("en-US", {maximumFractionDigits: 1}) : a >= 0.001 || a === 0 ? n.toFixed(3) : n.toExponential(2);
  return [`<span title="${esc(v)}">${t}</span>`, true];
}

function tableHtml(t) {
  const body = t.rows.map((r) => r.map(cell));
  const numeric = t.header.map((_, j) => body.length > 0 && body.every((r) => !r[j] || r[j][1] || r[j][0] === ""));
  const head = t.header.map((h, j) => `<th class="${numeric[j] ? "n" : ""}">${rich(h)}</th>`).join("");
  const rows = body.map((r) => `<tr>${r.map((c, j) => `<td class="${numeric[j] ? "n" : ""}">${c[0]}</td>`).join("")}</tr>`).join("");
  const more = t.total > t.rows.length ? `<div class="note">Showing ${t.rows.length} of ${t.total} rows.</div>` : "";
  return `<div class="tw"><table><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table></div>${more}`;
}

function exhibitHtml(e) {
  const body = e.table ? tableHtml(e.table) : `<img class="zoom" loading="lazy" src="${esc(e.url)}" alt="${esc(e.label)}">`;
  const image = e.table ? ` <a href="#" class="zoom" data-src="${esc(e.url)}">rendered image</a>` : "";
  return `<figure class="${e.fresh ? "fresh" : ""}"><figcaption><b>${esc(e.label)}</b>${rich(e.title)}${e.fresh ? '<span class="new">new</span>' : ""}</figcaption>
    ${body}${e.note ? `<div class="note">${rich(e.note)}</div>` : ""}
    <div class="note mono">${esc(e.file)} &middot; written ${clock(e.mtime)}${image}</div></figure>`;
}

function render() {
  const s = state, run = s.run, now = Date.now() / 1000;
  $("tick").textContent = `updated ${clock(s.now)}`;
  put($("git"), s.git ? `${esc(s.repo)} @ ${esc(s.git.branch)} ${esc(s.git.commit)}${s.git.dirty ? ` &middot; ${s.git.dirty} uncommitted` : ""}` : esc(s.repo));
  put($("status"), run ? `<span class="chip s-${esc(run.status)}">${esc(run.status)}</span>` : "");

  if (!run) {
    put($("run"), '<span class="mute">No run recorded yet. Start <span class="mono">scripts/run_notebooks.sh</span>.</span>');
    put($("steps"), ""); put($("active"), '<span class="mute">Idle.</span>');
  } else {
    const done = run.steps.filter((x) => x.state === "ok").length;
    const elapsed = (run.ended ?? now) - run.started;
    put($("run"), bar(run.steps.length ? done / run.steps.length : 0) + kv([
      ["Notebooks", `${done} of ${run.steps.length} done`], ["Started", clock(run.started)], ["Elapsed", dur(elapsed)],
      ["Estimated left", run.status === "running" ? (run.eta == null ? "no earlier run to estimate from" : dur(run.eta)) : "-"],
      ["Run id", `<span class="mono">${esc(run.id)}</span>`]]));
    put($("steps"), run.steps.map((x) => {
      const time = x.state === "running" ? dur(now - x.started) : x.state === "pending" ? (x.previous == null ? "" : `~${dur(x.previous)}`) : dur(x.seconds);
      return `<div class="step"><span class="dot d-${esc(x.state)}"></span><span>${esc(x.name.replace(/\.ipynb$/, ""))}</span><span class="mute">${time}</span></div>`;
    }).join(""));
    const a = s.active;
    if (!a) put($("active"), `<span class="mute">${run.status === "running" ? "Between notebooks." : "Nothing is running."}</span>`);
    else {
      const k = Math.max(a.cells_started - 1, 0), n = a.cells_total;
      const newest = Math.max(0, ...s.artifacts.map((x) => x.mtime), ...s.groups.flatMap((g) => g.exhibits.map((e) => e.mtime)));
      put($("active"), `<b>${esc(a.name.replace(/\.ipynb$/, ""))}</b>` + bar(n ? k / n : 0) + kv([
        ["Cell", n ? `${Math.min(a.cells_started, n)} of ${n}` : `${a.cells_started}`],
        ["Elapsed", dur(now - a.started) + (a.previous == null ? "" : ` of ~${dur(a.previous)}`)],
        ["Last file written", newest >= run.started ? `${dur(now - newest)} ago` : "none yet"]]) +
        (a.current ? `<pre class="mono" title="First line of the cell being executed">${esc(a.current)}</pre>` : ""));
    }
  }

  const c = s.config;
  if (!c) put($("config"), '<span class="mute">No artifacts/rl/config.json yet (notebook 07 writes it).</span>');
  else {
    const v = c.values, fixed = Number(v.penalty_weight) > 0, smooth = Number(v.omega_di) > 0;
    const show = (x) => Array.isArray(x) ? esc(x.join(", ")) : esc(x);
    put($("config"), `<div class="flag"><span>Fixed costs</span><span class="${fixed ? "on" : "off"}">${fixed ? `on: ${show(v.penalty_weight)} &middot; dev&sup2; beyond ${show(v.penalty_band)} pp` : "off"}</span></div>
      <div class="flag"><span>Smoothing</span><span class="${smooth ? "on" : "off"}">${smooth ? `on: &omega;<sub>&Delta;i</sub> = ${show(v.omega_di)}` : "off"}</span></div>
      <hr style="border:0;border-top:1px solid var(--line)">` + kv(Object.entries(v).map(([k, x]) => [`<span class="mono">${esc(k)}</span>`, show(x)])) +
      `<div class="note">config.json written ${clock(c.written)}</div>` +
      (c.stale ? '<div class="warn">Written before this run started: these are the previous settings until notebook 07 rewrites the file.</div>' : ""));
  }
  put($("artifacts"), s.artifacts.length ? s.artifacts.map((x) => `<div class="step"><span></span><span class="mono">${esc(x.path)}</span><span class="mute">${clock(x.mtime)}</span></div>`).join("") : '<span class="mute">None written in this run yet.</span>');
  put($("failure"), s.failure ? `<div class="card" style="border-color:var(--bad);margin-bottom:14px"><h2 style="color:var(--bad)">Failed: ${esc(s.failure.name)}</h2><pre class="mono">${esc(s.failure.log)}</pre></div>` : "");

  const q = $("q").value.trim().toLowerCase(), only = $("fresh").checked, states = new Map((run ? run.steps : []).map((x) => [x.name.replace(/\.ipynb$/, ""), x.state]));
  let shown = 0, total = 0;
  const wanted = new Set();
  for (const g of s.groups) {
    total += g.exhibits.length;
    const list = g.exhibits.filter((e) => (!only || e.fresh) && (!q || `${e.label} ${e.title} ${e.file}`.toLowerCase().includes(q)));
    if (!list.length && (q || only || !states.has(g.notebook))) continue;
    shown += list.length; wanted.add(g.notebook);
    let d = document.getElementById(`g-${g.notebook}`);
    if (!d) {
      d = document.createElement("details"); d.id = `g-${g.notebook}`; d.innerHTML = '<summary></summary><div class="grid"></div>';
      d.addEventListener("toggle", () => { if (!d.dataset.auto) opened.set(g.notebook, d.open); delete d.dataset.auto; });
      const next = [...$("groups").children].find((x) => x.id > d.id);
      $("groups").insertBefore(d, next ?? null);
    }
    const st = states.get(g.notebook), fresh = list.filter((e) => e.fresh).length;
    const open = opened.has(g.notebook) ? opened.get(g.notebook) : (st === "running" || fresh > 0 || !run || Boolean(q));
    if (d.open !== open) { d.dataset.auto = "1"; d.open = open; }
    put(d.firstElementChild, `${st ? `<span class="dot d-${esc(st)}"></span>` : ""}<b>${esc(g.notebook)}</b><span class="mute">${rich(g.title)}</span>
      <span class="mute" style="margin-left:auto">${list.length} exhibit${list.length === 1 ? "" : "s"}${fresh ? `, ${fresh} new` : ""}</span>`);
    put(d.lastElementChild, list.length ? list.map(exhibitHtml).join("") : '<span class="mute">No exhibits written yet.</span>');
  }
  for (const d of [...$("groups").children]) if (!wanted.has(d.id.slice(2))) { seen.delete(d.firstElementChild); seen.delete(d.lastElementChild); d.remove(); }
  $("count").textContent = `${shown} of ${total} exhibits shown`;
}

async function poll() {
  try {
    const response = await fetch("/api/state", {cache: "no-store"});
    const next = await response.json();
    if (next.error) throw new Error(next.error);
    state = next; $("lost").style.display = "none"; render();
  } catch (error) { $("lost").style.display = "block"; console.error(error); }
}
$("q").addEventListener("input", () => state && render());
$("fresh").addEventListener("change", () => state && render());
document.addEventListener("click", (event) => {
  const zoom = event.target.closest(".zoom");
  if (zoom) { event.preventDefault(); $("box").firstElementChild.src = zoom.dataset.src || zoom.src; $("box").style.display = "flex"; }
  else if (event.target.closest("#box")) $("box").style.display = "none";
});
document.addEventListener("keydown", (event) => { if (event.key === "Escape") $("box").style.display = "none"; });
poll(); setInterval(poll, 2000); setInterval(() => state && render(), 1000);
</script></body></html>
"""


def main() -> None:
    """Serve the monitor until interrupted."""
    parser = argparse.ArgumentParser(
        description="Live run monitor for the notebook pipeline."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="repository root",
    )
    parser.add_argument(
        "--port", type=int, default=8765, help="loopback port to serve on"
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="do not open a browser tab"
    )
    args = parser.parse_args()

    try:
        paths = Paths.from_root(args.root)
    except NotADirectoryError as error:
        raise SystemExit(str(error)) from error
    if not 1024 <= args.port <= 65535:
        raise SystemExit(f"--port must be between 1024 and 65535, got {args.port}")
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(paths))
    except OSError as error:
        raise SystemExit(
            f"cannot bind 127.0.0.1:{args.port} ({error}); is a monitor already running?"
        ) from error

    url = f"http://127.0.0.1:{args.port}/"
    print(f"monitoring {paths.notebooks}\nserving    {url}\nCtrl-C to stop", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

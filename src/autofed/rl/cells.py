# MIT License
#
# Copyright (c) 2026 Nikhil Sunder
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Persistence of trained cells, so each algorithm notebook hands its policies to the comparison."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch

from ..exceptions import ArtifactError
from .policies import (
    DeterministicPolicy,
    TabularQPolicy,
    TrainedCell,
    make_ddpg_actor,
    make_sac_actor,
    obs_dim,
)

__all__ = ["load_cell", "load_cells", "save_cell", "save_cells"]

#: Version 3: the DDPG actors hold their parameters in policy-rate units. A version-2 state would load
#: into them without error and describe a different policy, so older files are refused.
_FORMAT_VERSION = 3


def save_cell(
    cell: TrainedCell,
    path: str | os.PathLike[str],
    *,
    sac_hidden: tuple[int, ...] = (64, 64),
) -> Path:
    """Write a trained cell to one file readable with ``weights_only=True``; returns the path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    module = (
        cell.policy
        if isinstance(cell.policy, TabularQPolicy)
        else cell.policy.get_submodule("actor")
    )
    payload: dict[str, Any] = {
        "kind": "cell",
        "version": _FORMAT_VERSION,
        "algo": cell.algo,
        "env_name": cell.env_name,
        "obs_spec": cell.obs_spec,
        "policy_variant": cell.policy_variant,
        "critic_nodes": cell.critic_nodes,
        "actor_nodes": cell.actor_nodes,
        "steady_state_reward": float(cell.steady_state_reward),
        "action_high": float(cell.action_high),
        "training_rewards": [float(r) for r in cell.training_rewards],
        "lagged_rate": bool(cell.lagged_rate),
        "eval_reward": float(cell.eval_reward),
        "sac_hidden": list(sac_hidden),
        "state": {k: v.detach().cpu() for k, v in module.state_dict().items()},
    }
    torch.save(payload, target)
    return target


def _read_payload(source: Path) -> dict[str, Any]:
    """The raw content of a cell file, checked only for being a cell of some format version.

    Raises:
        ArtifactError: If the file is missing, damaged, or not a trained cell.
    """
    if not source.is_file():
        raise ArtifactError(
            f"{source} not found; run the notebook that trains this cell first"
        )
    try:
        payload = torch.load(source, map_location="cpu", weights_only=True)
    except Exception as exc:  # torch raises several unrelated types for a damaged file
        raise ArtifactError(f"{source} could not be read: {exc}") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("kind") != "cell"
        or "env_name" not in payload
    ):
        raise ArtifactError(
            f"{source} is not a trained cell; re-run the algorithm notebook that trains it"
        )
    return payload


def _build_cell(payload: dict[str, Any], source: Path) -> TrainedCell:
    """Rebuild the policy module of a payload of the current format version.

    Raises:
        ArtifactError: If the payload is of another format version or lacks a field.
    """
    if payload.get("version") != _FORMAT_VERSION:
        raise ArtifactError(
            f"{source} is not a trained cell of format version {_FORMAT_VERSION}; "
            "re-run the algorithm notebook that trains it"
        )
    try:
        algo, state, lagged_rate = (
            payload["algo"],
            payload["state"],
            bool(payload["lagged_rate"]),
        )
        if algo == "Q-learning":
            policy: torch.nn.Module = TabularQPolicy(
                payload["action_high"],
                action_grid=state["action_grid"].tolist(),
                y_edges=state["y_edges"].tolist(),
                pi_edges=state["pi_edges"].tolist(),
            )
            policy.load_state_dict(state)
        else:
            width = obs_dim(payload["obs_spec"], lagged_rate)
            actor = (
                make_ddpg_actor(
                    width,
                    payload["policy_variant"],
                    int(payload["actor_nodes"]),
                    float(payload["action_high"]),
                )
                if algo == "DDPG"
                else make_sac_actor(width, payload["sac_hidden"])
            )
            actor.load_state_dict(state)
            policy = DeterministicPolicy(actor)
        return TrainedCell(
            algo,
            payload["env_name"],
            payload["obs_spec"],
            payload["policy_variant"],
            payload["critic_nodes"],
            payload["actor_nodes"],
            payload["steady_state_reward"],
            policy.eval(),
            payload["action_high"],
            list(payload["training_rewards"]),
            lagged_rate,
            float(payload.get("eval_reward", float("nan"))),
        )
    except (
        KeyError,
        RuntimeError,
    ) as exc:  # a missing field, or a state that does not fit the rebuilt module
        raise ArtifactError(
            f"{source} does not hold a complete trained cell ({exc}); "
            "re-run the algorithm notebook that trains it"
        ) from exc


def load_cell(path: str | os.PathLike[str]) -> TrainedCell:
    """Read a cell written by :func:`save_cell` and rebuild its policy module.

    Raises:
        ArtifactError: If the file is missing, damaged, or not a trained cell of the current format.
    """
    source = Path(path)
    return _build_cell(_read_payload(source), source)


def save_cells(
    cells: Iterable[TrainedCell],
    directory: str | os.PathLike[str],
    *,
    sac_hidden: tuple[int, ...] = (64, 64),
) -> list[Path]:
    """Write every cell to ``<directory>/<cell.key>.pt``; returns the paths."""
    return [
        save_cell(cell, Path(directory) / f"{cell.key}.pt", sac_hidden=sac_hidden)
        for cell in cells
    ]


def load_cells(
    directory: str | os.PathLike[str],
    *,
    algo: str | None = None,
    economies: Iterable[str] | None = None,
) -> list[TrainedCell]:
    """Load every cell saved in ``directory``, optionally only those of one algorithm or of some economies.

    Args:
        directory: Folder of ``*.pt`` cell files.
        algo: Keep only cells of this algorithm.
        economies: Keep only cells trained in these economies. Files of other economies are skipped
            before their format is checked, so cells left behind by an economy that is no longer
            trained do not stop the load.

    Raises:
        ArtifactError: If a file that is not skipped cannot be loaded, or no cell matches.
    """
    source = Path(directory)
    wanted = None if economies is None else {str(name) for name in economies}
    cells = []
    for path in sorted(source.glob("*.pt")) if source.is_dir() else []:
        payload = _read_payload(path)
        if wanted is not None and payload["env_name"] not in wanted:
            continue
        cells.append(_build_cell(payload, path))
    if algo is not None:
        cells = [cell for cell in cells if cell.algo == algo]
    if not cells:
        raise ArtifactError(
            f"no trained {algo or 'RL'} cells in {source}; run the algorithm notebooks first"
        )
    return cells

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

"""Policies: reference rules, actor networks, the tabular policy, and trained-cell records."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final

import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torch import nn
from torchrl.data import Bounded
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import MLP, NormalParamExtractor, ProbabilisticActor, TanhNormal

from ..rules import TR93, PolicyRule
from .config import normalised_to_rate, rate_to_normalised

__all__ = [
    "ACTION_SPEC",
    "CRITIC_MIX_NODES",
    "INPUT_SCALE",
    "OBS_DIM",
    "PI_EDGES",
    "TANH_SPAN",
    "Y_EDGES",
    "DeterministicPolicy",
    "LinearActorNet",
    "NonlinearActorNet",
    "PathCritic",
    "ReferenceRule",
    "TabularQPolicy",
    "TrainedCell",
    "as_env_policy",
    "input_centre",
    "make_ddpg_actor",
    "make_sac_actor",
    "obs_dim",
    "rule_weights",
]

#: Macro width of each observation specification: x1 = (y, pi), x2 = (y, y_lag, pi, pi_lag).
OBS_DIM: Final[dict[str, int]] = {"x1": 2, "x2": 4}
#: Unbatched action spec handed to exploration and actor modules.
ACTION_SPEC: Final = Bounded(low=-1.0, high=1.0, shape=(1,), dtype=torch.float32)


def obs_dim(obs_spec: str, lagged_rate: bool) -> int:
    """Width of a policy observation: the macro block of ``obs_spec`` plus ``i_{t-1}`` if observed.

    Raises:
        ValueError: If ``obs_spec`` is not ``"x1"`` or ``"x2"``.
    """
    if obs_spec not in OBS_DIM:
        raise ValueError(f"obs_spec must be one of {sorted(OBS_DIM)}, got {obs_spec!r}")
    return OBS_DIM[obs_spec] + (1 if lagged_rate else 0)


def _macro(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(y, pi)`` of an observation of any width (x1 or x2, with or without the lagged rate)."""
    return obs[..., 0], (obs[..., 1] if obs.shape[-1] in (2, 3) else obs[..., 2])


class ReferenceRule(nn.Module):
    """A benchmark rule as a policy module: ``i = max(0, alpha0 + beta_pi * pi + beta_y * y)``."""

    def __init__(self, rule: PolicyRule, action_high: float) -> None:
        super().__init__()
        self.rule = rule
        self.action_high = float(action_high)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Normalised action of the rule at ``obs``, with the rate floored at zero."""
        y, pi = _macro(obs)
        rate = (self.rule.alpha0 + self.rule.beta_pi * pi + self.rule.beta_y * y).clamp_min(0.0)
        return rate_to_normalised(rate, self.action_high).unsqueeze(-1).to(torch.float32)


#: Scale, in percentage points, by which the non-linear actor and the critic divide their centred
#: inputs. A fixed affine map of the inputs is absorbed by the first-layer weights, so the function
#: class of H&T's eq. 11 is unchanged; it only keeps the tanh units away from saturation.
INPUT_SCALE: Final = 2.0
#: Output weight, in percentage points, of the tanh unit that carries the starting rule of a new
#: non-linear actor: the rule is reproduced closely within about half this distance of the neutral
#: rate and flattens beyond it.
TANH_SPAN: Final = 12.0
#: Width of the critic layer that mixes the observation and action paths.
CRITIC_MIX_NODES: Final = 16


def _layout(obs_dim: int) -> tuple[int, bool]:
    """``(macro width, observes the lagged rate)`` of an observation of width ``obs_dim``.

    Raises:
        ValueError: If ``obs_dim`` is not the width of ``x1`` or ``x2``, with or without ``i_{t-1}``.
    """
    if obs_dim not in (2, 3, 4, 5):
        raise ValueError(
            f"obs_dim must be 2, 3, 4 or 5 (x1 or x2, with or without the lagged rate), got {obs_dim!r}"
        )
    return (2 if obs_dim in (2, 3) else 4), obs_dim in (3, 5)


def rule_weights(obs_dim: int, rule: PolicyRule = TR93) -> torch.Tensor:
    """Slopes of ``rule`` in the layout of an observation, percentage points per percentage point.

    Under ``x1 = (y, pi)`` the slopes are ``(beta_y, beta_pi)``. Under ``x2 = (y, y_lag, pi, pi_lag)``
    each response is split equally between the current value and its lag, so the cumulative response
    is the rule's. A lagged rate, if observed, gets zero.

    Example:
        >>> rule_weights(2).tolist()
        [0.5, 1.5]
        >>> rule_weights(5).tolist()
        [0.25, 0.25, 0.75, 0.75, 0.0]
    """
    macro, has_rate = _layout(obs_dim)
    slopes = (
        [rule.beta_y, rule.beta_pi]
        if macro == 2
        else [rule.beta_y / 2, rule.beta_y / 2, rule.beta_pi / 2, rule.beta_pi / 2]
    )
    return torch.tensor(slopes + ([0.0] if has_rate else []), dtype=torch.float32)


def input_centre(obs_dim: int, rule: PolicyRule = TR93) -> torch.Tensor:
    """Target values of an observation: a closed gap, ``pi*``, and the neutral rate ``r* + pi*``.

    Example:
        >>> input_centre(3).tolist()
        [0.0, 2.0, 4.0]
    """
    macro, has_rate = _layout(obs_dim)
    centre = [0.0, rule.pi_star] if macro == 2 else [0.0, 0.0, rule.pi_star, rule.pi_star]
    return torch.tensor(
        centre + ([rule.r_star + rule.pi_star] if has_rate else []), dtype=torch.float32
    )


class _RateActor(nn.Module):
    """Base of the DDPG actors: a policy rate in percent, returned as a normalised action.

    The parameters are in policy-rate units, so a learning rate is a step in percentage points, as in
    H&T. The rate is not bounded inside the actor (H&T's eq. 11 has no bound); the environment clips
    it to ``[0, action_high]``, and the map to the action spec is affine, so the gradient is never cut.
    """

    def __init__(self, action_high: float) -> None:
        super().__init__()
        if not (math.isfinite(action_high) and action_high > 0.0):
            raise ValueError(f"action_high must be finite and positive, got {action_high!r}")
        self.action_high = float(action_high)

    def rate(self, obs: torch.Tensor) -> torch.Tensor:
        """Unclipped policy rate in percent, ``(..., obs_dim) -> (..., 1)``."""
        raise NotImplementedError

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.rate(obs) * (2.0 / self.action_high) - 1.0


class LinearActorNet(_RateActor):
    """H&T linear actor (eq. 11 with ``q = 1``): ``i = alpha_0 + beta' x`` on the raw observation.

    ``mu.bias`` is ``alpha_0`` and ``mu.weight`` holds the response coefficients, directly comparable
    to H&T's Table 3. A new actor starts at ``rule`` (see :func:`rule_weights`), so that training
    begins from a stabilising policy in the interior of the action range.

    Args:
        obs_dim: Width of the observation.
        action_high: Upper bound of the policy rate the action is scaled by.
        rule: Starting rule; TR93 by default.

    Example:
        >>> actor = LinearActorNet(2, 15.0)
        >>> round(actor.rate(torch.tensor([[0.0, 2.0]])).item(), 6)   # TR93 at a closed gap and pi = 2
        4.0
    """

    def __init__(self, obs_dim: int, action_high: float, *, rule: PolicyRule = TR93) -> None:
        super().__init__(action_high)
        self.mu = nn.Linear(obs_dim, 1)
        with torch.no_grad():
            self.mu.weight.copy_(rule_weights(obs_dim, rule).unsqueeze(0))
            self.mu.bias.fill_(rule.alpha0)

    def rate(self, obs: torch.Tensor) -> torch.Tensor:
        """Policy rate in percent, affine in the observation."""
        return self.mu(obs)


class NonlinearActorNet(_RateActor):
    """H&T non-linear actor (eq. 11): ``i = alpha_0 + sum_j delta_j tanh(beta_j' x + alpha_j)``.

    The tanh units read the observation centred on the targets and divided by :data:`INPUT_SCALE`. A
    new actor reproduces ``rule`` around the targets: the first unit carries the rule's slopes with
    output weight :data:`TANH_SPAN`, the other units start with a zero output weight, and ``alpha_0``
    is the neutral rate ``r* + pi*``.

    Args:
        obs_dim: Width of the observation.
        hidden_nodes: Number of tanh units ``q``.
        action_high: Upper bound of the policy rate the action is scaled by.
        rule: Starting rule; TR93 by default.

    Raises:
        ValueError: If ``hidden_nodes`` is not positive.
    """

    centre: torch.Tensor

    def __init__(
        self,
        obs_dim: int,
        hidden_nodes: int,
        action_high: float,
        *,
        rule: PolicyRule = TR93,
    ) -> None:
        super().__init__(action_high)
        if hidden_nodes < 1:
            raise ValueError(f"hidden_nodes must be positive, got {hidden_nodes}")
        self.hidden = nn.Linear(obs_dim, hidden_nodes)
        self.out = nn.Linear(hidden_nodes, 1)
        self.register_buffer("centre", input_centre(obs_dim, rule))
        with torch.no_grad():
            self.hidden.weight[0].copy_(rule_weights(obs_dim, rule) * (INPUT_SCALE / TANH_SPAN))
            self.hidden.bias[0].zero_()
            self.out.weight.zero_()
            self.out.weight[0, 0] = TANH_SPAN
            self.out.bias.fill_(rule.r_star + rule.pi_star)

    def rate(self, obs: torch.Tensor) -> torch.Tensor:
        """Policy rate in percent from the tanh layer on the centred, scaled observation."""
        return self.out(torch.tanh(self.hidden((obs - self.centre) / INPUT_SCALE)))


class PathCritic(nn.Module):
    """DDPG critic in the layout of H&T's Table A.2, with a mixing layer after the two paths.

    The observation and the action each pass through ``Linear(nodes) -> tanh -> Linear(nodes)``. H&T's
    table joins the two paths with a single linear unit, which would make ``Q`` additively separable in
    state and action, so that the action maximising it could not depend on the state. Here the joined
    paths pass through ``Linear(mix_nodes) -> tanh -> Linear(1)`` instead. Weights are Glorot-initialised
    as in H&T, and the observation is centred and scaled as in :class:`NonlinearActorNet`.

    Args:
        obs_dim: Width of the observation.
        nodes: Nodes per path, the quantity H&T search over.
        mix_nodes: Width of the mixing layer.
        rule: Rule whose targets centre the observation.

    Raises:
        ValueError: If ``nodes`` or ``mix_nodes`` is not positive.
    """

    centre: torch.Tensor

    def __init__(
        self,
        obs_dim: int,
        nodes: int,
        *,
        mix_nodes: int = CRITIC_MIX_NODES,
        rule: PolicyRule = TR93,
    ) -> None:
        super().__init__()
        if nodes < 1 or mix_nodes < 1:
            raise ValueError(
                f"nodes and mix_nodes must be positive, got {nodes!r} and {mix_nodes!r}"
            )
        self.observation_path = nn.Sequential(
            nn.Linear(obs_dim, nodes), nn.Tanh(), nn.Linear(nodes, nodes)
        )
        self.action_path = nn.Sequential(nn.Linear(1, nodes), nn.Tanh(), nn.Linear(nodes, nodes))
        self.common_path = nn.Sequential(
            nn.Linear(2 * nodes, mix_nodes), nn.Tanh(), nn.Linear(mix_nodes, 1)
        )
        self.register_buffer("centre", input_centre(obs_dim, rule))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """State-action value of ``(observation, action)``."""
        joined = torch.cat(
            [
                self.observation_path((observation - self.centre) / INPUT_SCALE),
                self.action_path(action),
            ],
            dim=-1,
        )
        return self.common_path(joined)


def make_ddpg_actor(
    obs_dim: int,
    policy_variant: str,
    actor_nodes: int,
    action_high: float,
    *,
    rule: PolicyRule = TR93,
) -> TensorDictModule:
    """Deterministic actor of the requested variant, reading ``observation`` and writing ``action``.

    Args:
        obs_dim: Width of the observation.
        policy_variant: ``"linear"`` or ``"nonlinear"``.
        actor_nodes: Tanh units of the non-linear actor; ignored by the linear one.
        action_high: Upper bound of the policy rate the action is scaled by.
        rule: Rule the actor starts from.

    Raises:
        ValueError: If ``policy_variant`` is neither ``"linear"`` nor ``"nonlinear"``.
    """
    if policy_variant not in ("linear", "nonlinear"):
        raise ValueError(f"policy_variant must be 'linear' or 'nonlinear', got {policy_variant!r}")
    net = (
        LinearActorNet(obs_dim, action_high, rule=rule)
        if policy_variant == "linear"
        else NonlinearActorNet(obs_dim, actor_nodes, action_high, rule=rule)
    )
    return TensorDictModule(net, in_keys=["observation"], out_keys=["action"])


def make_sac_actor(obs_dim: int, hidden: Sequence[int]) -> ProbabilisticActor:
    """Tanh-Gaussian actor on a ReLU network."""
    net = nn.Sequential(
        MLP(
            in_features=obs_dim,
            out_features=2,
            num_cells=list(hidden),
            activation_class=nn.ReLU,
        ),
        NormalParamExtractor(),
    )
    return ProbabilisticActor(
        module=TensorDictModule(net, in_keys=["observation"], out_keys=["loc", "scale"]),
        in_keys=["loc", "scale"],
        spec=ACTION_SPEC,
        distribution_class=TanhNormal,
        distribution_kwargs={"low": -1.0, "high": 1.0},
        default_interaction_type=ExplorationType.RANDOM,
        return_log_prob=False,
    )


class DeterministicPolicy(nn.Module):
    """Evaluation view of a TorchRL actor: observations to normalised actions, no exploration.

    For a deterministic actor this is the actor itself; for a stochastic one it is the distribution's
    deterministic sample. Outputs are clipped to the action spec, as the environment does.
    """

    def __init__(self, actor: nn.Module) -> None:
        super().__init__()
        self.actor = actor

    @torch.no_grad()
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Normalised action at ``obs`` without exploration, clipped to ``[-1, 1]``."""
        td = TensorDict({"observation": obs.to(torch.float32)}, batch_size=obs.shape[:-1])
        with set_exploration_type(ExplorationType.DETERMINISTIC):
            return self.actor(td)["action"].clamp(-1.0, 1.0)


#: Interior bin edges of the output gap, percent: finer around the closed gap and the stopping band.
Y_EDGES: Final[tuple[float, ...]] = (-4.0, -2.0, -1.0, -0.2, 0.2, 1.0, 2.0, 4.0)
#: Interior bin edges of inflation, percent: finer around the 2 percent target and its stopping band.
PI_EDGES: Final[tuple[float, ...]] = (0.0, 1.0, 1.8, 2.2, 3.0, 4.0, 6.0)


class TabularQPolicy(nn.Module):
    """Q-table over a binned ``(y, pi)`` state and a discrete rate grid; ``forward`` is greedy.

    Bins are defined by their interior edges, so they can be fine around the target and coarse in the
    tails; observations beyond the outer edges fall in the outer bins. Only the first two columns of an
    observation (``y``, ``pi``) are used. The table also counts visits, and the greedy choice is taken
    over visited actions only: every reward is non-positive, so an unvisited action's initial value of
    zero would otherwise beat every visited one. A state the agent never visited falls back to
    ``fallback``, the TR93 rule by default.

    Args:
        action_high: Upper bound of the policy rate used by the environment.
        action_grid: Candidate policy rates in percent; ``0`` to ``action_high`` in steps of ``0.5``
            when omitted.
        y_edges: Interior bin edges of the output gap, increasing.
        pi_edges: Interior bin edges of inflation, increasing.
        fallback: Rule applied in states without any visit.

    Raises:
        ValueError: If the action grid or the bin edges are malformed.
    """

    action_grid: torch.Tensor
    y_edges: torch.Tensor
    pi_edges: torch.Tensor
    Q: torch.Tensor
    N: torch.Tensor

    def __init__(
        self,
        action_high: float,
        action_grid: Sequence[float] | None = None,
        y_edges: Sequence[float] = Y_EDGES,
        pi_edges: Sequence[float] = PI_EDGES,
        fallback: PolicyRule = TR93,
    ) -> None:
        super().__init__()
        grid = (
            torch.arange(0.0, float(action_high) + 0.25, 0.5, dtype=torch.float64)
            if action_grid is None
            else torch.as_tensor(action_grid, dtype=torch.float64)
        )
        if grid.ndim != 1 or grid.numel() < 2:
            raise ValueError("action_grid must be one-dimensional with at least two rates")
        y_e = torch.as_tensor(list(y_edges), dtype=torch.float64)
        pi_e = torch.as_tensor(list(pi_edges), dtype=torch.float64)
        for label, edges in (("y_edges", y_e), ("pi_edges", pi_e)):
            if edges.ndim != 1 or edges.numel() < 1 or bool((edges[1:] <= edges[:-1]).any()):
                raise ValueError(f"{label} must be a non-empty increasing sequence")
        self.action_high = float(action_high)
        self.fallback = fallback
        self.register_buffer("action_grid", grid)
        self.register_buffer("y_edges", y_e)
        self.register_buffer("pi_edges", pi_e)
        self.register_buffer(
            "Q",
            torch.zeros(y_e.numel() + 1, pi_e.numel() + 1, grid.numel(), dtype=torch.float64),
        )
        self.register_buffer(
            "N",
            torch.zeros(y_e.numel() + 1, pi_e.numel() + 1, grid.numel(), dtype=torch.long),
        )

    @property
    def bins(self) -> tuple[int, int]:
        """Number of bins along ``(y, pi)``."""
        return int(self.Q.shape[0]), int(self.Q.shape[1])

    def discretise(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Bin indices of ``(y, pi)`` for a batch of observations."""
        y, pi = obs[..., 0].to(torch.float64), obs[..., 1].to(torch.float64)
        return torch.bucketize(y, self.y_edges), torch.bucketize(pi, self.pi_edges)

    def greedy_index(self, obs: torch.Tensor) -> torch.Tensor:
        """Index of the value-maximising visited rate; the fallback rule's nearest rate in unvisited states."""
        iy, ipi = self.discretise(obs)
        q, n = self.Q[iy, ipi], self.N[iy, ipi]
        greedy = q.masked_fill(n == 0, -math.inf).argmax(dim=-1)
        y, pi = obs[..., 0].to(torch.float64), obs[..., 1].to(torch.float64)
        fallback_rate = (
            self.fallback.alpha0 + self.fallback.beta_pi * pi + self.fallback.beta_y * y
        ).clamp_min(0.0)
        fallback = (fallback_rate.unsqueeze(-1) - self.action_grid).abs().argmin(dim=-1)
        return torch.where(n.sum(dim=-1) > 0, greedy, fallback)

    def action_for(self, index: torch.Tensor) -> torch.Tensor:
        """Normalised action of a rate-grid index, shaped for the environment."""
        return (
            rate_to_normalised(self.action_grid[index], self.action_high)
            .unsqueeze(-1)
            .to(torch.float32)
        )

    @torch.no_grad()
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Greedy normalised action at ``obs``."""
        return self.action_for(self.greedy_index(obs))


def as_env_policy(policy: nn.Module) -> TensorDictModule:
    """Wrap an observation-to-action module so TorchRL rollouts can call it."""
    return TensorDictModule(policy, in_keys=["observation"], out_keys=["action"])


@dataclass
class TrainedCell:
    """One trained (algorithm, economy, observation specification, policy variant) cell.

    Attributes:
        algo: ``"DDPG"``, ``"SAC"`` or ``"Q-learning"``.
        env_name: Economy the policy was trained in.
        obs_spec: ``"x1"`` or ``"x2"``.
        policy_variant: ``"linear"``, ``"nonlinear"`` or ``None`` for the tabular policy.
        critic_nodes: Hidden size of the selected critic.
        actor_nodes: Hidden size of the selected actor.
        steady_state_reward: Selection statistic of the winning agent: the reward at the deterministic
            closed-loop steady state (H&T), ``-inf`` if the closed loop has none.
        policy: Deterministic observation-to-normalised-action module of the selected agent.
        action_high: Upper bound of the policy rate the action is scaled by.
        training_rewards: Undiscounted return of every training episode, in order.
        lagged_rate: Whether the policy observes ``i_{t-1}`` after the macro block.
        eval_reward: Mean per-step reward of the selected agent over the stochastic evaluation
            episodes; ``nan`` if not evaluated.
    """

    algo: str
    env_name: str
    obs_spec: str
    policy_variant: str | None
    critic_nodes: int | None
    actor_nodes: int | None
    steady_state_reward: float
    policy: nn.Module
    action_high: float
    training_rewards: list[float] = field(default_factory=list)
    lagged_rate: bool = False
    eval_reward: float = math.nan

    @property
    def obs_dim(self) -> int:
        """Width of the observation the policy reads."""
        return obs_dim(self.obs_spec, self.lagged_rate)

    @torch.no_grad()
    def rate(self, obs: torch.Tensor) -> torch.Tensor:
        """Policy rate in percent for a batch of observations, ``(..., obs_dim) -> (...)``."""
        return normalised_to_rate(
            self.policy(obs.to(torch.float32))[..., 0].to(torch.float64),
            self.action_high,
        )

    @property
    def variant(self) -> str:
        """Policy variant as a label; ``"tabular"`` for the Q-learning policy."""
        return self.policy_variant if self.policy_variant else "tabular"

    @property
    def label(self) -> str:
        """Short label within one economy, e.g. ``"DDPG x1 linear"``."""
        return f"{self.algo} {self.obs_spec} {self.variant}"

    @property
    def key(self) -> str:
        """File-safe identifier, e.g. ``"ddpg_svar_x1_linear"``."""
        return f"{self.algo}_{self.env_name}_{self.obs_spec}_{self.variant}".lower().replace(
            "-", "_"
        )

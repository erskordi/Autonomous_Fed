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

"""Training: the shared off-policy loop, DDPG and SAC agents, tabular Q-learning, agent selection."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Final

import pandas as pd
import torch
from tensordict import TensorDictBase
from tensordict.nn import TensorDictSequential
from torch import nn
from torchrl.collectors import Collector
from torchrl.data import LazyTensorStorage, RandomSampler, TensorDictReplayBuffer
from torchrl.envs import EnvBase
from torchrl.modules import MLP, OrnsteinUhlenbeckProcessModule, ValueOperator
from torchrl.objectives import DDPGLoss, SACLoss, SoftUpdate, ValueEstimators

from .config import RLConfig
from .lab import PolicyLab
from .policies import (
    ACTION_SPEC,
    OBS_DIM,
    DeterministicPolicy,
    PathCritic,
    TabularQPolicy,
    TrainedCell,
    make_ddpg_actor,
    make_sac_actor,
    obs_dim,
)
from .transitions import ENV_DEVICE

__all__ = [
    "GRADIENT_THRESHOLD",
    "OU_MEAN_ATTRACTION",
    "SATURATION_LIMIT",
    "AgentCandidate",
    "EpisodeTracker",
    "OffPolicyAgent",
    "build_ddpg_agent",
    "build_sac_agent",
    "select_best_candidate",
    "train_ddpg_cell",
    "train_off_policy",
    "train_q_cell",
    "train_sac_cell",
]

#: Mean-attraction constant of the Ornstein-Uhlenbeck exploration noise per quarter (the default of the
#: toolbox H&T use; they change only the noise variance).
OU_MEAN_ATTRACTION: Final = 0.15
#: Largest gradient norm of the DDPG actor and of the critic per update (H&T, Table A.2).
GRADIENT_THRESHOLD: Final = 1.0
#: A saved agent is not eligible for selection if it sets the rate at a bound in more than this share of
#: the training quarters: such a policy does not react to the states the economy visited.
SATURATION_LIMIT: Final = 0.5

_REPLAY_KEYS: Final = (
    "observation",
    "action",
    ("next", "observation"),
    ("next", "reward"),
    ("next", "done"),
    ("next", "terminated"),
)


@dataclass
class AgentCandidate:
    """Checkpoint of an actor taken when a training episode passed the selection filter."""

    state_dict: dict[str, torch.Tensor]
    episode: int
    ER: float
    ES: int


class EpisodeTracker:
    """H&T (Appendix A, agent selection criteria) bookkeeping over a stream of collected frames.

    Reads the episode return and length that the ``RewardSum`` and ``StepCounter`` transforms attach
    to every frame, and checkpoints the actor on every n-th episode that (i) ended in the stopping
    band after more than one step, ``1 < ES <= t_max`` (H&T's ``1 < ES < 13`` with ``T = 12``), and
    (ii) had a reward per step above the selection threshold, ``ER / ES > select_er_es_min``. An
    episode cut off at ``t_max`` outside the band never qualifies. Episodes collected before learning
    starts are counted but never checkpointed: the actor has not been updated yet.

    Args:
        actor: Module whose ``state_dict`` is checkpointed.
        config: Thresholds and the checkpoint cadence.
    """

    def __init__(self, actor: nn.Module, config: RLConfig) -> None:
        self.actor = actor
        self.config = config
        self.candidates: list[AgentCandidate] = []
        self.episode_rewards: list[float] = []
        self._qualifying_seen = 0

    def observe(self, frames: TensorDictBase, *, checkpoint: bool = True) -> None:
        """Record the episodes that ended in ``frames``; checkpoint the qualifying ones if ``checkpoint``."""
        done = frames["next", "done"].reshape(-1)
        if not bool(done.any()):
            return
        cfg = self.config
        returns = frames["next", "episode_reward"].reshape(-1)[done].tolist()
        lengths = frames["next", "step_count"].reshape(-1)[done].tolist()
        terminated = frames["next", "terminated"].reshape(-1)[done].tolist()
        for ER, ES, reached_band in zip(returns, lengths, terminated):
            self.episode_rewards.append(float(ER))
            if (
                not checkpoint
                or not reached_band
                or not (1 < ES <= cfg.t_max)
                or ER / ES <= cfg.select_er_es_min
            ):
                continue
            self._qualifying_seen += 1
            if self._qualifying_seen % cfg.candidate_save_every == 0:
                self.candidates.append(
                    AgentCandidate(
                        {
                            k: v.detach().cpu().clone()
                            for k, v in self.actor.state_dict().items()
                        },
                        len(self.episode_rewards),
                        float(ER),
                        int(ES),
                    )
                )


@dataclass
class OffPolicyAgent:
    """Everything :func:`train_off_policy` needs.

    Attributes:
        actor: The TorchRL actor (checkpointed, and evaluated through ``DeterministicPolicy``).
        behaviour: Exploration policy handed to the collector.
        loss_module: TorchRL loss returning one tensor per entry of ``loss_keys``.
        loss_keys: Loss terms to sum and back-propagate.
        optimisers: One optimiser per parameter group.
        target_updater: Polyak updater of the target networks.
        max_grad_norm: Gradient-norm threshold applied to each parameter group; ``None`` for no clipping.
    """

    actor: nn.Module
    behaviour: nn.Module
    loss_module: nn.Module
    loss_keys: tuple[str, ...]
    optimisers: list[torch.optim.Optimizer]
    target_updater: SoftUpdate
    max_grad_norm: float | None = None


def build_ddpg_agent(
    obs_dim: int,
    policy_variant: str,
    actor_nodes: int,
    critic_nodes: int,
    config: RLConfig,
) -> OffPolicyAgent:
    """DDPG in H&T's set-up: a rate-unit actor started at TR93, a two-path tanh critic, target copies of both.

    Exploration adds Ornstein-Uhlenbeck noise to the actor's rate: ``n_t = (1 - theta) n_{t-1} + sigma e_t``
    with ``theta`` = :data:`OU_MEAN_ATTRACTION` and ``sigma = config.ddpg_noise_sigma`` percentage points,
    restarted at zero with every episode and without annealing. The noisy rate is projected onto the
    action range. Both networks are updated with Adam at ``config.ddpg_lr`` under the gradient threshold
    :data:`GRADIENT_THRESHOLD`.
    """
    actor = make_ddpg_actor(obs_dim, policy_variant, actor_nodes, config.action_high)
    critic = ValueOperator(
        PathCritic(obs_dim, critic_nodes), in_keys=["observation", "action"]
    )
    loss_module = DDPGLoss(
        actor_network=actor,
        value_network=critic,
        loss_function="l2",
        delay_actor=True,
        delay_value=True,
    )
    loss_module.make_value_estimator(ValueEstimators.TD0, gamma=config.gamma)
    sigma = (
        config.ddpg_noise_sigma * 2.0 / config.action_high
    )  # percentage points to action units
    noise = OrnsteinUhlenbeckProcessModule(
        spec=ACTION_SPEC,
        eps_init=1.0,
        eps_end=1.0,
        annealing_num_steps=1,
        theta=OU_MEAN_ATTRACTION,
        mu=0.0,
        sigma=sigma,
        dt=1.0,
        sigma_min=None,
    )
    return OffPolicyAgent(
        actor=actor,
        behaviour=TensorDictSequential(actor, noise),
        loss_module=loss_module,
        loss_keys=("loss_actor", "loss_value"),
        optimisers=[
            torch.optim.Adam(
                list(loss_module.actor_network_params.flatten_keys().values()),
                lr=config.ddpg_lr,
            ),
            torch.optim.Adam(
                list(loss_module.value_network_params.flatten_keys().values()),
                lr=config.ddpg_lr,
            ),
        ],
        target_updater=SoftUpdate(loss_module, tau=config.tau),
        max_grad_norm=GRADIENT_THRESHOLD,
    )


def build_sac_agent(obs_dim: int, config: RLConfig) -> OffPolicyAgent:
    """SAC: tanh-Gaussian actor, twin Q critics, learned entropy coefficient, target entropy -1."""
    actor = make_sac_actor(obs_dim, config.sac_hidden)
    qvalue = ValueOperator(
        MLP(
            in_features=obs_dim + 1,
            out_features=1,
            num_cells=list(config.sac_hidden),
            activation_class=nn.ReLU,
        ),
        in_keys=["observation", "action"],
    )
    loss_module = SACLoss(
        actor_network=actor,
        qvalue_network=qvalue,
        num_qvalue_nets=2,
        loss_function="l2",
        alpha_init=1.0,
        target_entropy=-1.0,
        delay_qvalue=True,
    )
    loss_module.make_value_estimator(ValueEstimators.TD0, gamma=config.gamma)
    return OffPolicyAgent(
        actor=actor,
        behaviour=actor,
        loss_module=loss_module,
        loss_keys=("loss_actor", "loss_qvalue", "loss_alpha"),
        optimisers=[
            torch.optim.Adam(
                list(loss_module.actor_network_params.flatten_keys().values()),
                lr=config.sac_lr,
            ),
            torch.optim.Adam(
                list(loss_module.qvalue_network_params.flatten_keys().values()),
                lr=config.sac_lr,
            ),
            torch.optim.Adam([loss_module.log_alpha], lr=config.sac_lr),
        ],
        target_updater=SoftUpdate(loss_module, tau=config.tau),
    )


def train_off_policy(
    agent: OffPolicyAgent, env: EnvBase, config: RLConfig
) -> EpisodeTracker:
    """Collect, store and update for ``total_timesteps`` frames; return the episode bookkeeping.

    A TorchRL ``Collector`` steps the environment with the behaviour policy from the first frame;
    there are no uniformly random actions. Every frame goes into a replay buffer, and once
    ``learning_starts`` frames are in it each collected frame is followed by one gradient step on a
    uniformly sampled minibatch (clipped to ``agent.max_grad_norm`` per parameter group, if set) and
    one Polyak update of the target networks.
    """
    tracker = EpisodeTracker(agent.actor, config)
    num_envs = int(env.batch_size.numel())
    collector = Collector(
        env,
        agent.behaviour,
        frames_per_batch=num_envs,
        total_frames=config.total_timesteps,
        init_random_frames=0,
        device=ENV_DEVICE,
    )
    buffer = TensorDictReplayBuffer(
        storage=LazyTensorStorage(config.total_timesteps + num_envs),
        sampler=RandomSampler(),
        batch_size=config.batch_size,
    )
    collected = 0
    try:
        for batch in collector:
            frames = batch.reshape(-1)
            buffer.extend(frames.select(*_REPLAY_KEYS))
            collected += frames.numel()
            tracker.observe(frames, checkpoint=collected > config.learning_starts)
            if collected <= config.learning_starts:
                continue
            for _ in range(frames.numel()):  # one gradient step per collected frame
                losses = agent.loss_module(buffer.sample())
                for optimiser in agent.optimisers:
                    optimiser.zero_grad(set_to_none=True)
                sum(losses[key] for key in agent.loss_keys).backward()
                for optimiser in agent.optimisers:
                    if agent.max_grad_norm is not None:
                        for group in optimiser.param_groups:
                            nn.utils.clip_grad_norm_(
                                group["params"], agent.max_grad_norm
                            )
                    optimiser.step()
                agent.target_updater.step()
    finally:
        collector.shutdown()
    return tracker


def select_best_candidate(
    lab: PolicyLab,
    actor: nn.Module,
    policy: nn.Module,
    candidates: list[AgentCandidate],
    env_name: str,
    *,
    observation_lag: bool,
) -> tuple[AgentCandidate | None, float]:
    """Load the eligible candidate with the highest steady-state reward (H&T) into ``actor``.

    A candidate that sets the rate at a bound in more than :data:`SATURATION_LIMIT` of the training
    quarters is not eligible: a policy pinned at zero can have a steady state, but it is not a reaction
    function.

    Returns:
        ``(candidate, reward)``; ``(None, -inf)`` if there were no eligible candidates or none has a
        closed-loop steady state, in which case the actor keeps its final weights.
    """
    final_state = copy.deepcopy(actor.state_dict())
    best_reward, best = -math.inf, None
    for candidate in candidates:
        actor.load_state_dict(candidate.state_dict)
        if lab.saturation(policy, observation_lag=observation_lag) > SATURATION_LIMIT:
            continue
        reward = lab.steady_state_reward(
            policy, env_name, observation_lag=observation_lag
        )
        if reward > best_reward:
            best_reward, best = reward, candidate
    actor.load_state_dict(best.state_dict if best is not None else final_state)
    return best, best_reward


def _obs_lag(obs_spec: str) -> bool:
    if obs_spec not in OBS_DIM:
        raise ValueError(f"obs_spec must be one of {sorted(OBS_DIM)}, got {obs_spec!r}")
    return obs_spec == "x2"


def train_ddpg_cell(
    lab: PolicyLab, env_name: str, obs_spec: str, policy_variant: str
) -> tuple[TrainedCell, pd.DataFrame]:
    """Architecture search for one DDPG cell.

    Trains one agent per (critic size, actor size) pair, each from the same seed, picks the best
    checkpoint of each by steady-state reward, and keeps the best architecture.

    Returns:
        ``(cell, log)``: the winning cell and one row per architecture with its steady-state reward,
        its stochastic evaluation reward and the number of candidate checkpoints.
    """
    cfg, obs_lag, lagged_rate = lab.config, _obs_lag(obs_spec), lab.config.observes_rate
    actor_grid = (1,) if policy_variant == "linear" else cfg.actor_node_grid
    best: TrainedCell | None = None
    rows = []
    for critic_nodes in cfg.critic_node_grid:
        for actor_nodes in actor_grid:
            torch.manual_seed(cfg.seed)
            agent = build_ddpg_agent(
                obs_dim(obs_spec, lagged_rate),
                policy_variant,
                actor_nodes,
                critic_nodes,
                cfg,
            )
            tracker = train_off_policy(
                agent,
                lab.make_env(env_name, observation_lag=obs_lag, num_envs=cfg.num_envs),
                cfg,
            )
            policy = DeterministicPolicy(agent.actor)
            _, reward = select_best_candidate(
                lab,
                agent.actor,
                policy,
                tracker.candidates,
                env_name,
                observation_lag=obs_lag,
            )
            evaluated = lab.evaluation_reward(policy, env_name, observation_lag=obs_lag)
            rows.append(
                {
                    "Critic nodes": critic_nodes,
                    "Actor nodes": actor_nodes,
                    "SS reward": reward,
                    "Eval reward": evaluated,
                    "Candidates": len(tracker.candidates),
                    "Episodes": len(tracker.episode_rewards),
                }
            )
            if best is None or reward > best.steady_state_reward:
                best = TrainedCell(
                    "DDPG",
                    env_name,
                    obs_spec,
                    policy_variant,
                    critic_nodes,
                    actor_nodes,
                    reward,
                    policy,
                    cfg.action_high,
                    list(tracker.episode_rewards),
                    lagged_rate,
                    evaluated,
                )
    assert best is not None
    return best, pd.DataFrame(rows)


def train_sac_cell(lab: PolicyLab, env_name: str, obs_spec: str) -> TrainedCell:
    """Train one SAC cell and select its best checkpoint by steady-state reward."""
    cfg, obs_lag, lagged_rate = lab.config, _obs_lag(obs_spec), lab.config.observes_rate
    torch.manual_seed(cfg.seed)
    agent = build_sac_agent(obs_dim(obs_spec, lagged_rate), cfg)
    tracker = train_off_policy(
        agent,
        lab.make_env(env_name, observation_lag=obs_lag, num_envs=cfg.num_envs),
        cfg,
    )
    policy = DeterministicPolicy(agent.actor)
    _, reward = select_best_candidate(
        lab, agent.actor, policy, tracker.candidates, env_name, observation_lag=obs_lag
    )
    evaluated = lab.evaluation_reward(policy, env_name, observation_lag=obs_lag)
    return TrainedCell(
        "SAC",
        env_name,
        obs_spec,
        "nonlinear",
        cfg.sac_hidden[0],
        cfg.sac_hidden[0],
        reward,
        policy,
        cfg.action_high,
        list(tracker.episode_rewards),
        lagged_rate,
        evaluated,
    )


@torch.no_grad()
def train_q_cell(lab: PolicyLab, env_name: str) -> TrainedCell:
    """Tabular Q-learning (Watkins, 1989) on the no-lag observation ``(y, pi)``.

    Epsilon-greedy exploration with per-episode decay and a visit-count step size
    ``q_alpha / n ** q_alpha_decay``. The target bootstraps through truncation at ``t_max`` and not
    through termination in the band, as the TD(0) targets of DDPG and SAC do. The policy does not read
    ``i_{t-1}``: the table is over ``(y, pi)`` only. The selection statistic is the same steady-state
    reward as for the other algorithms, so the three are comparable.
    """
    cfg = lab.config
    env = lab.make_env(env_name, observation_lag=False, observe_rate=False)
    policy = TabularQPolicy(cfg.action_high)
    rng = torch.Generator().manual_seed(cfg.seed)
    n_actions = policy.action_grid.numel()
    epsilon = cfg.q_epsilon
    rewards: list[float] = []

    td = env.reset()
    for _ in range(cfg.q_episodes):
        total = 0.0
        while True:
            obs = td["observation"]
            if float(torch.rand((), generator=rng)) < epsilon:
                a_idx = torch.randint(n_actions, obs.shape[:-1], generator=rng)
            else:
                a_idx = policy.greedy_index(obs)
            td.set("action", policy.action_for(a_idx))
            stepped, td = env.step_and_maybe_reset(td)

            reward = stepped["next", "reward"][..., 0].to(torch.float64)
            done = stepped["next", "done"][..., 0]
            terminated = stepped["next", "terminated"][..., 0]
            iy, ipi = policy.discretise(obs)
            iy2, ipi2 = policy.discretise(stepped["next", "observation"])
            target = reward + cfg.gamma * policy.Q[iy2, ipi2].max(dim=-1).values * (
                ~terminated
            )
            policy.N[iy, ipi, a_idx] += 1
            alpha = (
                cfg.q_alpha
                / policy.N[iy, ipi, a_idx].to(torch.float64) ** cfg.q_alpha_decay
            )
            policy.Q[iy, ipi, a_idx] += alpha * (target - policy.Q[iy, ipi, a_idx])

            total += float(reward)
            if bool(done):
                break
        epsilon = max(cfg.q_epsilon_min, epsilon * cfg.q_epsilon_decay)
        rewards.append(total)
    reward = lab.steady_state_reward(
        policy, env_name, observation_lag=False, observe_rate=False
    )
    evaluated = lab.evaluation_reward(
        policy, env_name, observation_lag=False, observe_rate=False
    )
    return TrainedCell(
        "Q-learning",
        env_name,
        "x1",
        None,
        None,
        None,
        reward,
        policy,
        cfg.action_high,
        rewards,
        False,
        evaluated,
    )

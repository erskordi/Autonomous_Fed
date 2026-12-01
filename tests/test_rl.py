"""Offline tests of the reinforcement-learning layer on a linear economy with published coefficients."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchrl")

from autofed import exceptions as rl_errors
from autofed import linear as lin
from autofed import rl


@pytest.fixture(scope="module")
def lab() -> rl.PolicyLab:
    rng = np.random.default_rng(3)
    index = pd.period_range("1987Q3", "2007Q2", freq="Q", name="quarter")
    train = pd.DataFrame(
        {
            "y": rng.normal(0.0, 1.0, len(index)),
            "pi": rng.normal(2.5, 0.8, len(index)),
            "i": rng.uniform(1.0, 8.0, len(index)),
        },
        index=index,
    )
    config = rl.RLConfig(
        total_timesteps=300,
        learning_starts=100,
        eval_episodes=3,
        q_episodes=10,
        economies=("SVAR",),
    )
    return rl.PolicyLab(
        config, {"SVAR": rl.RecursiveLinearTransition(lin.PAPER_TABLE9)}, train
    )


def test_config_round_trip(tmp_path) -> None:
    config = rl.RLConfig(
        macro_clamp_pi=float("inf"), actor_node_grid=(2, 3), economies=["SVAR", "NARX"]
    )
    assert rl.RLConfig.load(config.save(tmp_path / "config.json")) == config
    # H&T's reward has no smoothing term, so by default the policy does not observe the lagged rate
    assert (
        config.economies == ("SVAR", "NARX")
        and config.omega_di == 0.0
        and not config.observes_rate
    )
    assert (
        rl.RLConfig(omega_di=0.5).observes_rate
        and not rl.RLConfig(omega_di=0.5, observe_lagged_rate=False).observes_rate
    )
    assert config.with_full_grid().critic_node_grid == tuple(range(1, 11))
    # the episode design and the DDPG settings of H&T (updated version)
    assert (
        config.t_max,
        config.stop_pi_band,
        config.stop_y_band,
        config.total_timesteps,
    ) == (12, 0.2, 0.2, 6_000)
    assert (config.ddpg_lr, config.tau, config.ddpg_noise_sigma, config.batch_size) == (
        2.5e-5,
        0.001,
        1.0,
        64,
    )
    for bad in (
        {"gamma": 1.5},
        {"tau": 0.0},
        {"ddpg_lr": 0.0},
        {"stop_pi_band": 0.0},
        {"omega_di": -0.1},
        {"learning_starts": -1},
    ):
        with pytest.raises(ValueError):
            rl.RLConfig(**bad)


def test_reward_matches_formula(lab: rl.PolicyLab) -> None:
    cfg = lab.config
    t = lambda v: torch.tensor([v], dtype=torch.float64)
    # H&T eq. 14: a rate change costs nothing
    assert float(rl.cb_reward(cfg, t(3.0), t(1.0), t(4.0), t(3.0))) == pytest.approx(
        -(0.5 + 0.5)
    )
    assert float(rl.cb_reward(cfg, t(3.0), t(1.0), t(9.0), t(3.0))) == pytest.approx(
        -(0.5 + 0.5)
    )
    # the smoothing extension adds omega_di times the squared change
    assert float(
        rl.cb_reward(replace(cfg, omega_di=0.5), t(3.0), t(1.0), t(4.0), t(3.0))
    ) == pytest.approx(-(0.5 + 0.5 + 0.5))
    # beyond the 2 pp band the penalty adds 10 x the squared deviation; exactly at the band it does not
    assert float(rl.cb_reward(cfg, t(5.0), t(0.0), t(0.0), t(0.0))) == pytest.approx(
        -(0.5 * 9 + 10 * 9)
    )
    assert float(rl.cb_penalty(cfg, t(5.0), t(0.0))) == pytest.approx(90.0)
    assert float(rl.cb_penalty(cfg, t(4.0), t(2.0))) == 0.0
    # the stopping band is 0.2 pp on both targets, open at the edges
    assert bool(rl.is_terminal(cfg, t(2.19), t(-0.19))) and not bool(
        rl.is_terminal(cfg, t(2.21), t(0.0))
    )


def test_environment_and_common_shocks(lab: rl.PolicyLab) -> None:
    lab.check("SVAR")
    assert (
        lab.make_env("SVAR", observation_lag=True)
        .observation_spec["observation"]
        .shape[-1]
        == 4
    )  # x2 as in H&T
    smoothing = rl.PolicyLab(
        replace(lab.config, omega_di=0.5), lab.transitions, lab.train
    )
    env = smoothing.make_env("SVAR", observation_lag=True)
    assert env.observation_spec["observation"].shape[-1] == 5  # x2 plus i_{t-1}
    td = env.reset()
    assert float(td["observation"][0, 4]) == pytest.approx(float(td["lags"][0, 4]))
    rules = lab.reference_rules()
    a = lab.counterfactual("SVAR", rules["TR93"], observation_lag=False)
    b = lab.counterfactual("SVAR", rules["BA"], observation_lag=True)
    assert a.index.equals(lab.train.index) and np.allclose(
        a[["y", "pi"]].iloc[:2], lab.train[["y", "pi"]].iloc[:2]
    )
    assert a["i"].iloc[0] == lab.train["i"].iloc[0]
    # data timing: the rate of each quarter is the rule applied to that quarter's inflation and output gap
    assert np.allclose(
        a["i"].iloc[1:],
        np.clip(1.0 + 1.5 * a["pi"].iloc[1:] + 0.5 * a["y"].iloc[1:], 0.0, 15.0),
        atol=1e-4,
    )
    # both policies face the same shocks: the output-gap residuals implied by the two paths coincide
    shock = lambda p: lin.structural_residuals(p, lin.PAPER_TABLE9)["y"].to_numpy()[2:]
    assert np.allclose(shock(a), shock(b), atol=1e-9) and not np.allclose(
        a["i"].iloc[2:], b["i"].iloc[2:]
    )
    assert set(lab.loss(a)) == {"dev2 pi", "dev2 y", "dev2 di", "Loss", "penalty"}
    table = lab.loss_table({"SVAR": lab.simulate_policies("SVAR")})
    assert list(table.index.get_level_values("Policy")) == [
        "Actual",
        "TR93",
        "NPP",
        "BA",
    ]


def test_reset_lags_follow_the_data(lab: rl.PolicyLab) -> None:
    env = lab.make_env("SVAR", observation_lag=False, with_episodes=False, num_envs=64)
    lags = env.reset()["lags"].numpy()
    data = lab.data.numpy()
    for row in lags:  # (y_t, y_{t-1}, pi_t, pi_{t-1}, i_{t-1}, i_{t-2})
        t = int(np.argmin(np.abs(data[:, 0] - row[0])))
        assert t >= 2
        assert np.allclose(
            row,
            [
                data[t, 0],
                data[t - 1, 0],
                data[t, 1],
                data[t - 1, 1],
                data[t - 1, 2],
                data[t - 2, 2],
            ],
        )


def test_transmission_check(lab: rl.PolicyLab) -> None:
    response = lab.transmission("SVAR", horizon=8)
    assert list(response.columns) == ["dy", "dpi", "cum_dpi"] and len(response) == 8
    # H&T Table 9: the first-lag rate coefficient in the output-gap equation is positive, inflation falls
    assert response.loc[1, "dy"] == pytest.approx(
        lin.PAPER_TABLE9.coef_y["i_lag1"], abs=1e-9
    )
    assert response.loc[8, "dpi"] < 0.0
    table = lab.transmission_table(horizons=(1, 8))
    assert bool(table.loc["SVAR", "Passes"]) and lab.passing_economies() == ("SVAR",)
    lab.require_transmission()


def test_steady_state_reward_is_evaluated_at_the_fixed_point(lab: rl.PolicyLab) -> None:
    rule = lab.reference_rules()["TR93"]
    ss = lab.steady_state(rule, "SVAR", observation_lag=False, observe_rate=False)
    assert ss is not None
    pi, y, i = ss
    assert i == pytest.approx(max(0.0, 1.0 + 1.5 * pi + 0.5 * y), abs=1e-6)
    reward = lab.steady_state_reward(
        rule, "SVAR", observation_lag=False, observe_rate=False
    )
    expected = float(
        rl.cb_reward(
            lab.config,
            torch.tensor(pi),
            torch.tensor(y),
            torch.tensor(i),
            torch.tensor(i),
        )
    )
    assert reward == pytest.approx(expected)
    assert math.isfinite(
        lab.evaluation_reward(
            rule, "SVAR", observation_lag=False, observe_rate=False, episodes=2
        )
    )

    class Explosive(
        torch.nn.Module
    ):  # i = 15 whenever pi > 2, 0 otherwise: no fixed point
        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            return torch.where(obs[..., 1:2] > 2.0, 1.0, -1.0).to(torch.float32)

    assert (
        lab.steady_state_reward(
            Explosive(), "SVAR", observation_lag=False, observe_rate=False
        )
        == -math.inf
    )


def test_actors_start_at_tr93_in_rate_units() -> None:
    tr93 = lambda y, pi: 1.0 + 1.5 * pi + 0.5 * y
    x1 = torch.tensor([[0.0, 2.0], [1.0, 4.0], [-2.0, 1.0]])
    linear = rl.LinearActorNet(2, 15.0)
    # the parameters are H&T's Table 3 coefficients: (beta_y, beta_pi) and alpha_0
    assert linear.mu.weight.tolist() == [[0.5, 1.5]] and linear.mu.bias.tolist() == [
        1.0
    ]
    assert torch.allclose(linear.rate(x1)[:, 0], tr93(x1[:, 0], x1[:, 1]))
    assert torch.allclose(
        rl.normalised_to_rate(linear(x1)[:, 0].double(), 15.0).float(),
        tr93(x1[:, 0], x1[:, 1]),
        atol=1e-5,
    )
    # x2: each response split equally over the current value and its lag; a lagged rate gets no weight
    lagged = rl.LinearActorNet(5, 15.0)
    assert lagged.mu.weight.tolist() == [[0.25, 0.25, 0.75, 0.75, 0.0]]
    assert lagged.rate(
        torch.tensor([[1.0, 1.0, 4.0, 4.0, 9.0]])
    ).item() == pytest.approx(7.5)
    # the non-linear actor reproduces the rule around the targets, whatever the number of tanh units
    for nodes in (1, 4, 10):
        nonlinear = rl.NonlinearActorNet(2, nodes, 15.0)
        assert nonlinear.rate(torch.tensor([[0.0, 2.0]])).item() == pytest.approx(4.0)
        assert torch.allclose(
            nonlinear.rate(x1)[:, 0], tr93(x1[:, 0], x1[:, 1]), atol=0.15
        )
    with pytest.raises(ValueError):
        rl.NonlinearActorNet(2, 0, 15.0)
    with pytest.raises(ValueError):
        rl.LinearActorNet(6, 15.0)


def test_actor_is_unbounded_and_keeps_its_gradient() -> None:
    actor = rl.LinearActorNet(2, 15.0)
    obs = torch.tensor([[-8.0, -3.0]])  # TR93 prescribes -7.5 percent here
    assert actor.rate(obs).item() == pytest.approx(-7.5) and actor(
        obs
    ).item() == pytest.approx(-2.0)
    # the environment's clip makes the realised rate zero, and the gradient is not cut inside the actor
    assert float(rl.normalised_to_rate(actor(obs)[0].double(), 15.0)) == 0.0
    actor(obs).sum().backward()
    assert actor.mu.bias.grad.item() == pytest.approx(2.0 / 15.0)


def test_critic_mixes_state_and_action() -> None:
    torch.manual_seed(0)
    critic = rl.PathCritic(2, 1)
    assert (
        len(critic.common_path) == 3
        and critic.common_path[0].out_features == rl.CRITIC_MIX_NODES
    )
    obs = torch.tensor([[0.0, 2.0], [2.0, 5.0]])
    action = torch.tensor([[-0.5], [0.5]])
    q = lambda s, a: float(critic(obs[s : s + 1], action[a : a + 1]))
    # an additively separable Q would have a zero cross difference; with one node per path this one does not
    assert abs(q(0, 0) - q(0, 1) - q(1, 0) + q(1, 1)) > 1e-4
    assert critic(torch.randn(7, 2), torch.randn(7, 1)).shape == (7, 1)
    with pytest.raises(ValueError):
        rl.PathCritic(2, 0)


def test_episode_tracker_filter(lab: rl.PolicyLab) -> None:
    from tensordict import TensorDict

    actor = rl.LinearActorNet(2, lab.config.action_high)
    tracker = rl.EpisodeTracker(actor, lab.config)

    def frames(ER: float, ES: int, terminated: bool) -> TensorDict:
        return TensorDict(
            {
                "next": TensorDict(
                    {
                        "done": torch.tensor([[True]]),
                        "terminated": torch.tensor([[terminated]]),
                        "episode_reward": torch.tensor([[ER]]),
                        "step_count": torch.tensor([[ES]]),
                    },
                    batch_size=[1],
                )
            },
            batch_size=[1],
        )

    tracker.observe(
        frames(-10.0, 5, True), checkpoint=False
    )  # warm-up: counted, never checkpointed
    tracker.observe(
        frames(-10.0, 5, True)
    )  # qualifies: ER/ES = -2 > -4, in band before T
    tracker.observe(
        frames(-10.0, lab.config.t_max, False)
    )  # truncated outside the band: excluded
    tracker.observe(frames(-30.0, 5, True))  # ER/ES = -6: excluded
    tracker.observe(frames(-1.0, 1, True))  # one step: excluded
    assert len(tracker.episode_rewards) == 5 and len(tracker.candidates) == 1
    assert tracker.candidates[0].episode == 2
    tracker.observe(
        frames(-10.0, lab.config.t_max, True)
    )  # band reached in the last quarter: H&T's ES < 13
    assert [c.episode for c in tracker.candidates] == [2, 6] and lab.config.t_max == 12


def test_tabular_policy_bins_and_fallback() -> None:
    policy = rl.TabularQPolicy(15.0)
    assert (
        policy.bins == (len(rl.Y_EDGES) + 1, len(rl.PI_EDGES) + 1)
        and policy.action_grid.numel() == 31
    )
    iy, ipi = policy.discretise(torch.tensor([[0.0, 2.0], [-10.0, 10.0]]))
    assert iy.tolist() == [4, 0] and ipi.tolist() == [3, 7]
    # unvisited state: the fallback rule's nearest grid rate (TR93 at pi = 2, y = 0 is 4 percent)
    rate = rl.normalised_to_rate(policy(torch.tensor([[0.0, 2.0]])).double(), 15.0)
    assert float(rate) == pytest.approx(4.0)
    # a visited state picks the best visited action even if an unvisited one still has Q = 0
    policy.Q[4, 3, 10], policy.N[4, 3, 10] = -1.0, 1
    policy.Q[4, 3, 12], policy.N[4, 3, 12] = -3.0, 1
    assert int(policy.greedy_index(torch.tensor([[0.0, 2.0]]))) == 10


def test_training_and_cell_round_trip(lab: rl.PolicyLab, tmp_path) -> None:
    ddpg, log = rl.train_ddpg_cell(lab, "SVAR", "x1", "linear")
    assert (
        len(log) == len(lab.config.critic_node_grid) and ddpg.label == "DDPG x1 linear"
    )
    assert set(log.columns) == {
        "Critic nodes",
        "Actor nodes",
        "SS reward",
        "Eval reward",
        "Candidates",
        "Episodes",
    }
    cells = [ddpg, rl.train_sac_cell(lab, "SVAR", "x2"), rl.train_q_cell(lab, "SVAR")]
    assert [c.obs_dim for c in cells] == [2, 4, 2] and cells[2].policy.N.sum() > 0
    assert not any(cell.lagged_rate for cell in cells)
    rl.save_cells(cells, tmp_path)
    loaded = {cell.algo: cell for cell in rl.load_cells(tmp_path)}
    for cell in cells:
        obs = torch.randn(9, cell.obs_dim)
        rate = cell.rate(obs)
        assert (
            torch.allclose(rate, loaded[cell.algo].rate(obs))
            and float(rate.min()) >= 0.0
        )
        assert float(rate.max()) <= lab.config.action_high
        assert loaded[cell.algo].lagged_rate == cell.lagged_rate
    fit = rl.linearise_policy(ddpg)
    assert (
        set(fit) == {"alpha0", "beta_pi", "beta_pi_1", "beta_y", "beta_y_1", "R2"}
        and fit["beta_pi_1"] == 0.0
    )
    assert rl.linearise_policy(cells[1])["R2"] <= 1.0
    table = rl.coefficient_table(cells)
    assert (
        table.index.get_level_values("Economy")[0] == "Reference rules"
        and r"$\beta_\pi^1$" in table.columns
    )
    assert lab.loss_table({"SVAR": lab.simulate_policies("SVAR", cells)}).shape[0] == 7
    assert (
        lab.loss_table(
            {"SVAR": lab.simulate_policies("SVAR", cells, shocks="historical")}
        ).shape[0]
        == 7
    )

    # a cell of an economy that is no longer trained, in an older format, does not stop a filtered load
    stale = torch.load(tmp_path / f"{ddpg.key}.pt", weights_only=True)
    stale.update(version=2, env_name="NSSM")
    torch.save(stale, tmp_path / "ddpg_nssm_x1_linear.pt")
    assert len(rl.load_cells(tmp_path, economies=["SVAR"])) == 3
    with pytest.raises(rl_errors.ArtifactError, match="format version 3"):
        rl.load_cells(tmp_path)
    with pytest.raises(rl_errors.ArtifactError):
        rl.load_cells(tmp_path, economies=["NARX"])


def test_smoothing_extension_trains_with_the_lagged_rate(lab: rl.PolicyLab) -> None:
    smoothing = rl.PolicyLab(
        replace(lab.config, omega_di=0.5, critic_node_grid=(1,)),
        lab.transitions,
        lab.train,
    )
    cell, _ = rl.train_ddpg_cell(smoothing, "SVAR", "x1", "linear")
    assert cell.obs_dim == 3 and cell.lagged_rate
    assert math.isfinite(
        smoothing.loss(
            smoothing.counterfactual("SVAR", cell.policy, observation_lag=False)
        )["Loss"]
    )


def test_historical_shocks_reproduce_the_data(lab: rl.PolicyLab) -> None:
    shocks = lab.structural_shocks("SVAR")
    data = lab.data
    assert shocks.shape == (len(lab.train), 2) and bool(
        (shocks[: rl.N_INIT] == 0).all()
    )
    # they are the structural residuals of the linear module, in innovation standard deviations
    residuals = lin.structural_residuals(lab.train, lin.PAPER_TABLE9)[
        ["y", "pi"]
    ].to_numpy()[rl.N_INIT :]
    sigma = lab.transitions["SVAR"].sigma.numpy()
    assert np.allclose(shocks[rl.N_INIT :].numpy() * sigma, residuals, atol=1e-9)

    class Realised(torch.nn.Module):  # the realised rate, quarter by quarter
        def __init__(self) -> None:
            super().__init__()
            self.t = 1

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            rate = data[min(self.t, data.shape[0] - 1), 2].reshape(1, 1)
            self.t += 1
            return rl.rate_to_normalised(rate, lab.config.action_high).to(torch.float32)

    replayed = lab.counterfactual(
        "SVAR",
        Realised(),
        observation_lag=False,
        observe_rate=False,
        shocks="historical",
    )
    assert np.allclose(
        replayed[["y", "pi"]].to_numpy(), lab.train[["y", "pi"]].to_numpy(), atol=1e-5
    )

    # under a rule, the path is the economy run forward on the same residuals
    rule = lab.reference_rules()["TR93"]
    path = lab.counterfactual(
        "SVAR", rule, observation_lag=False, observe_rate=False, shocks="historical"
    )
    cy, cp = lin.PAPER_TABLE9.coef_y, lin.PAPER_TABLE9.coef_pi
    y, pi, i = (lab.train[c].to_numpy(dtype=float).copy() for c in ("y", "pi", "i"))
    i[1] = np.clip(1.0 + 1.5 * pi[1] + 0.5 * y[1], 0.0, 15.0)
    for t in range(2, len(y)):
        y[t] = (
            cy["const"]
            + cy["y_lag1"] * y[t - 1]
            + cy["y_lag2"] * y[t - 2]
            + cy["pi_lag1"] * pi[t - 1]
            + cy["pi_lag2"] * pi[t - 2]
            + cy["i_lag1"] * i[t - 1]
            + cy["i_lag2"] * i[t - 2]
            + residuals[t - 2, 0]
        )
        pi[t] = (
            cp["const"]
            + cp["y"] * y[t]
            + cp["y_lag1"] * y[t - 1]
            + cp["y_lag2"] * y[t - 2]
            + cp["pi_lag1"] * pi[t - 1]
            + cp["pi_lag2"] * pi[t - 2]
            + cp["i_lag1"] * i[t - 1]
            + cp["i_lag2"] * i[t - 2]
            + residuals[t - 2, 1]
        )
        i[t] = np.clip(1.0 + 1.5 * pi[t] + 0.5 * y[t], 0.0, 15.0)
    assert np.allclose(
        path[["y", "pi", "i"]].to_numpy(), np.column_stack([y, pi, i]), atol=1e-4
    )
    # drawn and historical shocks give different paths, and an unknown kind is refused
    assert not np.allclose(
        path["y"],
        lab.counterfactual("SVAR", rule, observation_lag=False, observe_rate=False)[
            "y"
        ],
    )
    with pytest.raises(ValueError):
        lab.counterfactual("SVAR", rule, observation_lag=False, shocks="bootstrap")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        lab.make_env(
            "SVAR", observation_lag=False, shock_path=torch.zeros(4, 2)
        )  # no init_state to replay from


def test_saturated_candidates_are_not_selected(lab: rl.PolicyLab) -> None:
    actor = rl.make_ddpg_actor(2, "linear", 1, lab.config.action_high)
    policy = rl.DeterministicPolicy(actor)
    assert (
        lab.saturation(policy, observation_lag=False) < 0.1
    )  # TR93 on data with rates of 1 to 8 percent
    tr93 = {k: v.clone() for k, v in actor.state_dict().items()}
    pinned = {k: v.clone() for k, v in tr93.items()}
    pinned["module.mu.weight"] = torch.zeros(1, 2)
    pinned["module.mu.bias"] = torch.tensor([-5.0])  # the rate is zero in every state
    actor.load_state_dict(pinned)
    assert lab.saturation(policy, observation_lag=False) == 1.0
    assert (
        lab.saturation(
            lab.reference_rules()["TR93"], observation_lag=True, observe_rate=False
        )
        < 0.1
    )
    candidates = [
        rl.AgentCandidate(pinned, 1, -1.0, 5),
        rl.AgentCandidate(tr93, 2, -1.0, 5),
    ]
    best, reward = rl.select_best_candidate(
        lab, actor, policy, candidates, "SVAR", observation_lag=False
    )
    assert best is candidates[1] and math.isfinite(reward)
    assert torch.equal(actor.state_dict()["module.mu.bias"], tr93["module.mu.bias"])
    # with only saturated candidates nothing is selected and the actor keeps the weights it had
    best, reward = rl.select_best_candidate(
        lab, actor, policy, candidates[:1], "SVAR", observation_lag=False
    )
    assert (
        best is None
        and reward == -math.inf
        and torch.equal(actor.state_dict()["module.mu.bias"], tr93["module.mu.bias"])
    )


def test_rs99_published_model() -> None:
    table = rl.rs99_table(
        {"TR93": {"beta_pi_0": 1.5, "beta_y_0": 0.5}, "passive": {"beta_pi_0": 0.2}}
    )
    assert table.loc[
        "TR93", ["var(pi)", "var(y)", "var(Delta i)", "Mean"]
    ].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert np.isinf(table.loc["passive", "Mean"]) and table.loc["passive", "rho"] >= 1.0
    F = rl.build_rs99_F({"beta_pi_0": 1.5, "beta_y_0": 0.5})
    assert F.shape == (9, 9) and torch.allclose(
        F[2, 2:6], torch.tensor([0.70, -0.10, 0.28, 0.12], dtype=torch.float64)
    )
    # the four-quarter average rate: one quarter of i_t = K z_t plus one quarter of each stored lag
    assert F[0, 6] == pytest.approx(-0.10 / 4) and F[0, 0] == pytest.approx(
        1.16 - 0.10 * 0.5 / 4
    )
    assert F[0, 2] == pytest.approx(-0.10 * 1.5 / 4 + 0.10 / 4)
    Q = torch.eye(9, dtype=torch.float64)
    V = rl.solve_discrete_lyapunov(F, Q)
    assert torch.allclose(V, F @ V @ F.T + Q, atol=1e-9)
    # the Taylor principle: with a unit-root Phillips curve a rule with beta_pi < 1 is unstable
    assert rl.rs99_variances({"beta_pi_0": 0.9, "beta_y_0": 0.5}) is None
    assert rl.rs99_variances({"beta_pi_0": 1.1, "beta_y_0": 0.5}) is not None

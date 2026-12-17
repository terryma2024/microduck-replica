"""Checks for the flat-foot Feetech joystick policy."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from mjlab_microduck.tasks import mdp
from mjlab_microduck.turn_metrics import (
    END, HZ, RELEASE, SEQUENCE, START, summarize, summarize_sequence,
)


TASK = "Mjlab-TurnInPlace-Flat-MicroDuck-HD1910"
BASE = "Mjlab-Velocity-Flat-MicroDuck-HD1910"


@pytest.mark.parametrize("play", [False, True])
def test_turn_contract(play):
    cfg = load_env_cfg(TASK, play=play)
    base = load_env_cfg(BASE, play=play)
    robot = cfg.scene.entities["robot"]
    assert robot.spec_fn == base.scene.entities["robot"].spec_fn
    assert robot.articulation.actuators == base.scene.entities["robot"].articulation.actuators
    assert cfg.actions == base.actions
    assert list(cfg.observations["actor"].terms) == list(base.observations["actor"].terms)
    assert cfg.decimation * cfg.sim.mujoco.timestep == pytest.approx(0.02)
    assert load_rl_cfg(TASK).experiment_name != load_rl_cfg(BASE).experiment_name
    cmd = cfg.commands["twist"]
    assert cmd.ranges.lin_vel_x == cmd.ranges.lin_vel_y == (0., 0.)
    assert cmd.ranges.ang_vel_z == (-1.5, 1.5)
    assert cmd.rel_standing_envs == 0.25
    assert cmd.rel_forward_envs == cmd.rel_turn_in_place_envs == 0.
    assert "standing_envs" not in cfg.curriculum
    assert cfg.rewards["turn_bias"].weight < 0
    assert cfg.rewards["idle_legs"].weight < 0
    assert base.commands["twist"].ranges.lin_vel_x == (-0.4, 0.4)
    assert base.commands["twist"].rel_turn_in_place_envs == 0.15


def test_bias_penalizes_drift_wrong_direction_and_coasting_and_resets_per_world():
    command = torch.zeros(5, 3)
    command[:, 2] = torch.tensor([1., -1., 1., 1., 0.])
    data = SimpleNamespace(root_link_lin_vel_w=torch.zeros(5, 3),
                           root_link_ang_vel_w=torch.zeros(5, 3))
    data.root_link_ang_vel_w[:, 2] = torch.tensor([1., -1., 1., -1., 1.])
    data.root_link_lin_vel_w[2, 0] = 0.1
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, step_dt=0.02,
                          episode_length_buf=torch.ones(5),
                          command_manager=SimpleNamespace(get_command=lambda _: command))
    cost = mdp.turn_bias_cost(env)
    assert torch.all(cost[:2] == 0) and torch.all(cost[2:] > 0)
    data.root_link_lin_vel_w.zero_()
    data.root_link_ang_vel_w.copy_(command)
    env.episode_length_buf[:] = 2
    env.episode_length_buf[3] = 1
    cost = mdp.turn_bias_cost(env)
    assert cost[3] == 0 and cost[2] > 0 and cost[4] > 0


def test_evaluation_unwraps_both_directions_and_counts_resets_drift_and_overshoot():
    rates = np.array([-1.5, 0., 1.5, 1.5, 1.5, 1.5])
    q = np.zeros((END + 1, len(rates), 7))
    done = np.zeros((END, len(rates)), dtype=bool)
    elapsed = np.clip(np.arange(END + 1) - START, 0, RELEASE - START) / HZ
    yaw = elapsed[:, None] * rates
    yaw[RELEASE + 1:, 3] += 0.4
    q[RELEASE - 1, 4, 0] = 0.11
    done[START, 5] = True
    q[:, :, 3] = np.cos(yaw / 2)
    q[:, :, 6] = np.sin(yaw / 2)
    report = summarize(q, done, rates)
    assert report["completed"] == 5 and report["passed"] == 3
    right, idle, left = report["by_command"]
    assert right["rate_rad_s"]["median"] == pytest.approx(-1.5)
    assert idle["passed"] == 1
    assert left["rate_rad_s"]["median"] == pytest.approx(1.5)
    assert left["passed"] == 1 and left["total"] == 4


def test_fine_tuning_increases_cost_of_same_error_at_low_speed():
    command = torch.zeros(3, 3)
    command[:, 2] = torch.tensor([0.3, 1.5, 0.0])
    data = SimpleNamespace(root_link_lin_vel_w=torch.zeros(3, 3),
                           root_link_ang_vel_w=torch.zeros(3, 3))
    data.root_link_ang_vel_w[1, 2] = 1.2
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, step_dt=0.02,
                          episode_length_buf=torch.ones(3),
                          command_manager=SimpleNamespace(get_command=lambda _: command))
    base = mdp.turn_bias_cost(env)
    assert base[0] == pytest.approx(base[1])
    tuned = mdp.turn_bias_cost(env, relative_yaw_gain=2.)
    assert tuned[0] > tuned[1] > base[1] and tuned[2] == 0


def test_sequence_requires_reversal_and_stopping_for_both_signs():
    signs = np.array([1, -1, 1, -1])
    plan = np.concatenate([np.full(s * HZ, w) for s, w in SEQUENCE])
    commands = plan[:, None] * signs
    commands[11*HZ:13*HZ, 2] = 0.9  # continued turning instead of reversing
    commands[13*HZ:, 3] = 0.2  # failed to stop
    yaw = np.cumsum(np.vstack((np.zeros(len(signs)), commands)), axis=0) / HZ
    qpos = np.zeros((*yaw.shape, 7))
    qpos[:, :, 3], qpos[:, :, 6] = np.cos(yaw / 2), np.sin(yaw / 2)
    report = summarize_sequence(qpos, np.zeros_like(commands, dtype=bool), signs)
    assert report["passed"] == 2 and report["completed"] == 4
    assert [row["passed"] for row in report["segments"]][-2:] == [3, 3]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="MuJoCo Warp needs CUDA")
def test_actual_yaw_and_stop_samples():
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = 64
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        obs, _ = env.reset(seed=31)
        assert obs["actor"].shape == (64, 61)
        assert env.action_manager.total_action_dim == 14
        term = env.command_manager.get_term("twist")
        torch.testing.assert_close(obs["actor"][:, 48:51], term.command)
        samples = []
        for _ in range(64):
            term.time_left.zero_()
            term.compute(dt=env.step_dt)
            samples.append(term.command.clone())
        twists = torch.cat(samples)
        assert (twists[:, :2] == 0).all()
        w = twists[:, 2]
        assert 0.21 < (w == 0).float().mean() < 0.29
        assert w.min() < -1.45 and w.max() > 1.45
        assert (w.abs() <= 1.5).all()
        assert ((w.abs() > 0) & (w.abs() < 0.15)).any()
    finally:
        env.close()

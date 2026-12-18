"""HD1910 fine turns: signed motion, release retention and stride timing."""
from types import SimpleNamespace as NS

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_turn_fine_env_cfg import FINE_TURN_TASK
from mjlab_microduck.tasks.microduck_turn_step_env_cfg import STEP_TURN_TASK


def test_fine_config_does_not_change_v2():
    cfg = load_env_cfg(FINE_TURN_TASK)
    v2 = load_env_cfg(STEP_TURN_TASK)
    assert cfg.actions == v2.actions
    assert list(cfg.observations["actor"].terms) == list(v2.observations["actor"].terms)
    assert cfg.rewards["step_clearance"].params == dict(min_height=.010, max_height=.015)
    assert v2.rewards["step_clearance"].func is mdp.TurnStepClearance
    assert cfg.rewards["step_clearance"].weight > 0
    assert cfg.events["turn_surface"].params == dict(surface="mixed")
    for name in ("heading_error", "short_stride", "lean_margin"):
        assert cfg.rewards[name].weight < 0 and name not in v2.rewards
    assert load_rl_cfg(FINE_TURN_TASK).experiment_name != load_rl_cfg(STEP_TURN_TASK).experiment_name
    assert load_rl_cfg(STEP_TURN_TASK).algorithm.desired_kl == .01
    assert isinstance(cfg.commands["twist"], mdp.FineTurnCommandCfg)
    assert not isinstance(load_env_cfg(FINE_TURN_TASK, play=True).commands["twist"],
                          mdp.FineTurnCommandCfg)


def test_both_directions_hold_and_recoil_across_pi_and_reset():
    term = mdp.TurnHeadingCost(None, NS(num_envs=4, device="cpu"))
    cmd = torch.tensor([.3, -.3, .3, -.3])
    yaw = torch.tensor([3.12, -3.12, 0., 0.])
    idle = torch.zeros_like(cmd)
    term.update(yaw, idle, .02)
    for _ in range(20):
        yaw[:2] += cmd[:2] * .02
        value = term.update(mdp.wrap_to_pi(yaw), cmd, .02)
    assert (value[:2] < .0001).all() and (value[2:] > .8).all()
    yaw[1] += .10
    value = term.update(mdp.wrap_to_pi(yaw), idle, .02)
    assert value[0] < .0001 and value[1] > 1.
    term.reset([1])
    assert term.update(yaw, idle, .02)[1] == 0.
    assert term.error[2].item() > 0
    for _ in range(36):
        value = term.update(yaw, idle, .02)
    assert not value.any()


def test_rushed_steps_and_insufficient_progress():
    term = mdp.TurnStrideCost(None, NS(num_envs=4, device="cpu"))
    cmd = torch.tensor([1., -1., 1., .3])
    zero = torch.zeros_like(cmd)
    left = torch.tensor([[True, False]] * 4)
    assert not term.update(left, zero, cmd, .02).any()
    term.elapsed[:] = torch.tensor([.22, .22, .14, .14])
    cost = term.update(~left, torch.tensor([.24, -.08, .14, .03]), cmd, .02)
    assert cost[0] == 0 and cost[1] > 0 and cost[2] > 1. and cost[3] == 0
    term.reset([0])
    assert not term.last[0].any() and term.last[1].any()
    assert not term.update(left, zero, -cmd, .02).any()
    assert not term.update(~left, zero, zero, .02).any()


def test_lean_cost_is_larger_on_mat_and_duration_is_bounded():
    g = torch.tensor([[0., 0., -1.], [.25, 0., -.968], [.25, 0., -.968]])
    env = NS(scene={"robot": NS(data=NS(projected_gravity_b=g))},
             _turn_mat=torch.tensor([True, False, True]))
    a, b, c = mdp.turn_balance_cost(env)
    assert a == 0 and c > b > 0
    term = mdp.FineTurnClearance(None, NS(num_envs=1, device="cpu"))
    a, b, c = term.duration_score(torch.tensor([.08, .23, .33]))
    assert a < b and b == 1. and c == 0.


@pytest.mark.skipif(not torch.cuda.is_available(), reason="MuJoCo Warp requires CUDA")
def test_standing_physics_and_stick_sequence():
    cfg = load_env_cfg(FINE_TURN_TASK)
    cfg.scene.num_envs = 64
    cfg.events.pop("push_robot")
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        obs, _ = env.reset(seed=37)
        assert obs["actor"].shape == (64, 61) and env.action_manager.total_action_dim == 14
        term = env.command_manager.get_term("twist")
        assert not term.command.any()
        assert env._turn_mat.sum() == 32
        assert env.step_dt == pytest.approx(.02)
        term.time_left.fill_(5.)
        tilt, soles = [], []
        for i in range(150):
            obs, reward, done, truncated, _ = env.step(torch.zeros((64, 14), device=env.device))
            assert not (done | truncated).any()
            assert torch.isfinite(obs["actor"]).all() and torch.isfinite(reward).all()
            if i >= 75:
                g = env.scene["robot"].data.projected_gravity_b[:, 2]
                tilt.append(torch.rad2deg(torch.acos((-g).clamp(-1., 1.))))
                soles.append(mdp.turn_sole_heights(env) * 1000)
        for group in (0, 1):
            peak = torch.stack(tilt)[:, group::2].max()
            median = torch.stack(soles)[:, group::2].median()
            print("SETTLE", group, "max tilt deg", peak.item(), "sole mm", median.item())
            assert peak < 15.
        targets, taps = [], []
        for _ in range(120):
            old_tap = term.tap.clone()
            term.time_left.zero_()
            term.compute(dt=.02)
            assert not term.command[old_tap].any()
            assert not term.command[:, :2].any()
            assert not term.command[term.is_standing_env].any()
            torch.testing.assert_close(term.command[term.tap, 2], .2 * term.target[term.tap])
            targets.append(term.target.clone())
            taps.append(term.tap.clone())
        target = torch.stack(targets)
        assert torch.stack(taps).any()
        for group in (0, 1):
            rates = target[:, group::2]
            active = rates[rates != 0]
            assert (rates == 0).any()
            assert active.min() == -1.5 and active.max() == 1.5
            assert .53 < (active.abs() <= .5).float().mean() < .67
            assert .44 < (active > 0).float().mean() < .56
        env.reset(env_ids=torch.tensor([1], device=env.device))
        assert not term.command[1].any()
    finally:
        env.close()

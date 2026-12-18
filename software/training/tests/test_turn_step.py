"""HD1910 flat-foot step turns: interface, mesh height and gated gait rewards."""
from types import SimpleNamespace as NS

import mujoco
import numpy as np
import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from mjlab_microduck.robot.microduck_constants import MICRODUCK_WALK_XML
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_turn_env_cfg import TURN_TASK
from mjlab_microduck.tasks.microduck_turn_step_env_cfg import STEP_TURN_TASK


@pytest.mark.parametrize("play", [False, True])
def test_turn_step_config(play):
    cfg = load_env_cfg(STEP_TURN_TASK, play=play)
    old = load_env_cfg(TURN_TASK, play=play)
    assert list(cfg.observations["actor"].terms) == list(old.observations["actor"].terms)
    assert cfg.decimation * cfg.sim.mujoco.timestep == pytest.approx(.02)
    assert cfg.commands["twist"].ranges.ang_vel_z == (-1.5, 1.5)
    assert cfg.commands["twist"].rel_standing_envs == .25
    for name in ("body_pose", "head_pose"):
        assert cfg.commands[name].zero_command_prob == 1.
    assert cfg.events["turn_surface"].params["surface"] == "mixed"
    assert "turn_surface" not in old.events
    assert "foot_friction" not in cfg.events
    assert "air_time" in old.rewards and "air_time" not in cfg.rewards
    assert cfg.rewards["step_clearance"].params == dict(min_height=.010, max_height=.015)
    assert cfg.rewards["turn_scuff"].weight < 0
    assert cfg.actions["joint_pos"].clip["left_hip_yaw"] == pytest.approx(np.deg2rad([-25, 30]))
    assert load_rl_cfg(STEP_TURN_TASK).experiment_name != load_rl_cfg(TURN_TASK).experiment_name


def test_lowest_point_of_rotated_sole():
    model = mujoco.MjModel.from_xml_path(str(MICRODUCK_WALK_XML))
    data = mujoco.MjData(model)
    data.joint("left_ankle").qpos[0] = .31
    data.joint("right_ankle").qpos[0] = -.24
    mujoco.mj_forward(model, data)
    gids = [model.geom(f"{side}_foot_collision").id for side in ("left", "right")]
    sim = NS(geom_xmat=torch.tensor(data.geom_xmat[None]).float(),
             geom_xpos=torch.tensor(data.geom_xpos[None]).float())
    env = NS(sim=NS(data=sim), scene=NS(terrain=NS(env_origins=torch.zeros(1, 3))),
             _turn_soles=[(g, mdp._turn_hull(model, g, "cpu")) for g in gids])
    for idx, g in enumerate(gids):
        mesh = model.geom_dataid[g]
        start, n = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        points = model.mesh_vert[start:start + n] @ data.geom_xmat[g].reshape(3, 3).T
        expected = data.geom_xpos[g, 2] + points[:, 2].min()
        assert mdp.turn_sole_heights(env)[0, idx].item() == pytest.approx(expected, abs=1e-6)


def test_swing_needs_support_duration_alternation_and_active_command():
    term = mdp.TurnStepClearance(None, NS(num_envs=2, device="cpu"))

    def score(feet=(False, True), height=.012, time=.14, force=5., active=True, upright=True):
        return term.score(torch.full((2, 2), height), torch.tensor([feet] * 2),
                          torch.full((2, 2), force), torch.full((2, 2), time),
                          torch.full((2,), active), torch.full((2,), upright), .010, .015)

    assert score().tolist() == [1., 1.]
    assert not score((True, True)).any()
    term.reset([0])
    assert score().tolist() == pytest.approx([1., .1])
    assert not score((True, True)).any()
    assert score((True, False)).tolist() == [1., 1.]
    assert not score((False, False)).any()
    assert not score(force=.1).any()
    assert not score(time=.28).any()
    assert not score(height=-.002).any()
    assert not score(active=False).any()
    assert not score(upright=False).any()
    assert score(time=.04).tolist() == pytest.approx([.4, .4])
    assert score(height=.003).tolist() == pytest.approx([.3, .3])


def test_release_grace_then_require_quiet_double_support():
    cmd = torch.zeros(2, 3)
    cmd[1, 2] = -1.
    data = NS(found=torch.tensor([[0, 1], [0, 1]]), force=torch.ones(2, 2, 3))
    robot = NS(find_joints=lambda pattern: ([0, 2], []), data=NS(joint_vel=torch.zeros(2, 3)))
    class Scene(dict):
        sensors = {"feet_ground_contact": NS(data=data)}
    env = NS(scene=Scene(robot=robot), step_dt=.02, num_envs=2, device="cpu",
             command_manager=NS(get_command=lambda name: cmd))
    term = mdp.TurnSettleCost(None, env)
    for _ in range(6):
        assert term(env).tolist() == pytest.approx([0., 0.], abs=1e-6)
    for _ in range(8):
        result = term(env)
    assert result.tolist() == pytest.approx([1., 0.])
    data.found.fill_(1)
    assert not term(env).any()
    robot.data.joint_vel[:, 2] = 10.
    assert term(env).tolist() == pytest.approx([.3, 0.])
    term.reset([0])
    assert not term(env).any()


def test_footwork_counts_alternate_landings_excludes_jumps_and_resets():
    from mjlab_microduck.turn_metrics import END, HZ, START, summarize_footwork

    q = np.zeros((END + 1, 2, 7))
    angle = -np.arange(END + 1) / HZ
    q[:, :, 3] = np.cos(angle[:, None] / 2)
    q[:, :, 6] = np.sin(angle[:, None] / 2)
    done = np.zeros((END, 2), dtype=bool)
    done[-1, 1] = True
    z = np.zeros((END, 2, 2))
    z[START+2:START+7, 0, 0] = .012
    z[START+12:START+17, 0, 1] = .011
    z[START+20:START+25, 0, :] = .03
    z[START+28:START+29, 0, 0] = .002
    row, = summarize_footwork(
        q, done, np.array([-1., -1.]), sole_z=z, contact=z == 0,
        force_n=4. * (z == 0), speed_xy=z * 0, spin_z=z * 0,
        left_hip_yaw=np.zeros((END, 2)),
    )
    assert row["completed"] == 1
    m = row["medians"]
    assert m["swing_count"] == 3 and m["step_count"] == 2
    assert m["alternating_fraction"] == 1.
    assert m["yaw_per_step_deg"] == pytest.approx(np.degrees(10 / HZ))
    assert m["supported_lift_10mm_fraction"] == pytest.approx(.05)
    assert m["double_support_after_release_fraction"] == 1.

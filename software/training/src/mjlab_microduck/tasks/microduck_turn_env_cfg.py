"""Flat-foot HD1910 joystick yaw control, including transitions to rest."""
from copy import deepcopy
from dataclasses import replace

from mjlab.managers import RewardTermCfg

from . import mdp
from .microduck_hd1910_env_cfg import (
    MicroduckHD1910RlCfg,
    make_microduck_hd1910_velocity_env_cfg,
)

TURN_TASK = "Mjlab-TurnInPlace-Flat-MicroDuck-HD1910"
MAX_YAW_RATE = 1.5  # rad/s, Studio pad_drive.MAX_W
STOP_PROBABILITY = 0.25


def make_microduck_turn_env_cfg(play: bool = False, rough: bool = False):
    if rough:
        raise ValueError("Turn-in-place is a flat-foot, flat-ground task")
    cfg = deepcopy(make_microduck_hd1910_velocity_env_cfg(play=play))
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (-MAX_YAW_RATE, MAX_YAW_RATE)
    twist.resampling_time_range = (1.0, 4.0)
    twist.heading_command = False
    twist.ranges.heading = None
    # The base forward bucket clamps vx to >= 0.3 even with zero x range.
    # Its turn bucket cancels standing and excludes fine stick inputs.
    twist.rel_forward_envs = twist.rel_turn_in_place_envs = 0.0
    twist.rel_standing_envs = STOP_PROBABILITY
    del cfg.curriculum["standing_envs"]

    # Keep all 61 inputs. Sample the actual neutral head/body frequently
    # and keep the other samples close to HOME throughout training.
    for name in ("head_pose", "body_pose"):
        cfg.commands[name].zero_command_prob = 0.8
        del cfg.curriculum[f"{name}_range"]

    cfg.rewards["track_angular_velocity"].weight = 3.0
    cfg.rewards["track_linear_velocity"].params["std"] = 0.22
    cfg.rewards["turn_bias"] = RewardTermCfg(
        func=mdp.turn_bias_cost, weight=-1.5, params={"relative_yaw_gain": 0.0},
    )
    cfg.rewards["idle_legs"] = RewardTermCfg(
        func=mdp.joint_vel_l2_when_standing, weight=-0.003,
    )
    return cfg


MicroduckTurnRlCfg = replace(
    deepcopy(MicroduckHD1910RlCfg),
    experiment_name="microduck_hd1910_turn",
    run_name="flat_yaw",
    save_interval=250,
    max_iterations=4000,
)

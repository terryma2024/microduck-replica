"""HD1910 v2: lift and alternate the flat soles on hard and compliant floors."""
from copy import deepcopy
from dataclasses import replace
from math import radians

from mjlab.managers import EventTermCfg, RewardTermCfg

from . import mdp
from .microduck_turn_env_cfg import MicroduckTurnRlCfg, make_microduck_turn_env_cfg

STEP_TURN_TASK = "Mjlab-TurnStep-Flat-MicroDuck-HD1910"

# Absolute targets in joint radians, matching duck-01f3's calibrated driver.
# The policy emits HOME-relative actions. mjlab clips *after* adding HOME.
LIMITS_DEG = {
    "left_hip_yaw": (-25, 30),
    "right_hip_yaw": (-30, 25),
    ".*_hip_roll": (-22, 22),
    ".*_hip_pitch": (-90, 90),
    ".*_knee": (-90, 90),
    ".*_ankle": (-70, 70),
    "neck_pitch": (-90, 70),
    "head_pitch": (-90, 90),
    "head_yaw": (-170, 170),
    "head_roll": (-20, 20),
}


def make_microduck_turn_step_env_cfg(play: bool = False, rough: bool = False):
    cfg = deepcopy(make_microduck_turn_env_cfg(play=play, rough=rough))
    cfg.actions["joint_pos"].clip = {
        key: (radians(lo), radians(hi)) for key, (lo, hi) in LIMITS_DEG.items()
    }
    # Keep the actual 15–30 ms goal delay, encoder noise and BAM friction DR.
    # Set both contact partners together to avoid the default material mix
    # masking the intended shoe/floor friction or compliance.
    cfg.events.pop("foot_friction", None)
    cfg.events["turn_surface"] = EventTermCfg(
        func=mdp.turn_surface, mode="startup", params={"surface": "mixed"},
    )
    for name in ("head_pose", "body_pose"):
        cfg.commands[name].zero_command_prob = 1.0

    # Replace the generic airborne time reward: neither hopping nor skating
    # while holding up one foot should pay indefinitely.
    del cfg.rewards["air_time"]
    cfg.rewards["foot_clearance"].params["target_height"] = .012
    cfg.rewards["foot_swing_height"].params["target_height"] = .012
    cfg.rewards["foot_slip"].weight = -1.0
    cfg.rewards["track_angular_velocity"].weight = 1.5
    cfg.rewards["turn_bias"].params["relative_yaw_gain"] = 1.5
    cfg.rewards["step_clearance"] = RewardTermCfg(
        func=mdp.TurnStepClearance, weight=4.0,
        params={"min_height": .010, "max_height": .015},
    )
    cfg.rewards["idle_legs"] = RewardTermCfg(func=mdp.TurnSettleCost, weight=-1.0)
    cfg.rewards["turn_scuff"] = RewardTermCfg(func=mdp.turn_scuff_cost, weight=-.65)
    cfg.rewards["goal_excess"] = RewardTermCfg(func=mdp.turn_goal_excess, weight=-.4)
    cfg.terminations["fell_over"].params["limit_angle"] = radians(45)
    return cfg


MicroduckTurnStepRlCfg = replace(
    deepcopy(MicroduckTurnRlCfg),
    experiment_name="microduck_hd1910_turn_step",
    run_name="lift_v2",
    max_iterations=5000,
    save_interval=250,
    upload_model=False,
)

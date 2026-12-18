"""HD1910 flat turns with joystick taps, signed yaw retention and longer strides."""
from copy import deepcopy
from dataclasses import replace

from mjlab.managers import RewardTermCfg

from . import mdp
from .microduck_turn_step_env_cfg import (
    MicroduckTurnStepRlCfg,
    make_microduck_turn_step_env_cfg,
)

FINE_TURN_TASK = "Mjlab-TurnFine-Flat-MicroDuck-HD1910"


def make_microduck_turn_fine_env_cfg(play: bool = False, rough: bool = False):
    cfg = make_microduck_turn_step_env_cfg(play=play, rough=rough)
    if not play:
        cfg.commands["twist"] = mdp.FineTurnCommandCfg(**vars(cfg.commands["twist"]))
        cfg.commands["twist"].resampling_time_range = (.28, 4.)
    cfg.rewards["step_clearance"].func = mdp.FineTurnClearance
    cfg.rewards["step_clearance"].weight = 4.5
    cfg.rewards["heading_error"] = RewardTermCfg(func=mdp.TurnHeadingCost, weight=-1.7)
    cfg.rewards["short_stride"] = RewardTermCfg(func=mdp.TurnStrideCost, weight=-4.)
    cfg.rewards["lean_margin"] = RewardTermCfg(func=mdp.turn_balance_cost, weight=-4.)
    return cfg


MicroduckTurnFineRlCfg = replace(
    deepcopy(MicroduckTurnStepRlCfg),
    experiment_name="microduck_hd1910_turn_fine",
    run_name="fine_v3",
    max_iterations=3000,
    save_interval=250,
)
# Start near the learning rate of the V2 checkpoint, keeping adaptive PPO.
MicroduckTurnFineRlCfg.algorithm.learning_rate = .00015
MicroduckTurnFineRlCfg.algorithm.desired_kl = .007

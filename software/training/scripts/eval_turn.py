"""Replay a fixed joystick sequence with a real exported HD1910 ONNX policy."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mjlab_microduck.turn_metrics import (
    END, HZ, RATES, RELEASE, SEQUENCE, START, summarize, summarize_sequence,
)


def rollout(path, targets, seed, *, surface=None, feet=None):
    import onnx
    import onnxruntime as ort
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg
    from mjlab_microduck.tasks.microduck_turn_env_cfg import TURN_TASK

    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    model = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    inp, = model.get_inputs()
    out, = model.get_outputs()
    assert inp.shape == [1, 61] and out.shape == [1, 14]
    if surface is None:
        cfg = load_env_cfg(TURN_TASK)
    else:
        from mjlab_microduck.tasks.microduck_turn_step_env_cfg import STEP_TURN_TASK
        cfg = load_env_cfg(STEP_TURN_TASK)
        cfg.events["turn_surface"].params["surface"] = surface
    cfg.scene.num_envs = targets.shape[1]
    cfg.seed = seed
    cfg.events.pop("push_robot", None)
    # Compare checkpoints with the final training distribution, without pushes.
    for name in ("com_range", "head_com_range"):
        spec = cfg.curriculum.pop(name).params
        radius = spec["range_stages"][-1]["range"]
        cfg.events[spec["event_name"]].params["ranges"] = (-radius, radius)
    for name in ("head_pose", "body_pose"):
        cfg.commands[name].zero_command_prob = 1.0
    cfg.commands["twist"].resampling_time_range = (100., 100.)
    cfg.commands["twist"].rel_standing_envs = 0.
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        assert np.isclose(env.step_dt, 1 / HZ)
        joints = [j for j in env.scene["robot"].joint_names if not j.startswith("passive_")]
        assert model.get_modelmeta().custom_metadata_map["joint_names"].split(",") == joints
        obs, _ = env.reset(seed=seed)
        cmd = env.command_manager.get_command("twist")
        target = torch.tensor(targets, device=env.device, dtype=torch.float32)
        qs, dones = [env.sim.data.qpos.clone()], []
        if feet is not None:
            from mjlab_microduck.tasks.mdp import turn_sole_heights
            robot = env.scene["robot"]
            hip = robot.find_joints("left_hip_yaw")[0][0]
            samples = []
        for step in range(len(targets)):
            cmd[:, 2] = target[step]
            # Observations are assembled at the end of the previous physics step.
            obs["actor"][:, 48:51] = cmd
            inputs = obs["actor"].cpu().numpy()
            assert not inputs[:, 48:50].any() and not inputs[:, 51:].any()
            actions = np.vstack([model.run(None, {inp.name: x[None]})[0] for x in inputs])
            if not np.isfinite(actions).all():
                raise ValueError(f"Non-finite ONNX output at step {step}")
            obs, _, terminated, truncated, _ = env.step(torch.from_numpy(actions))
            dones.append(terminated | truncated)
            qs.append(env.sim.data.qpos.clone())
            if feet is not None:
                sensor = env.scene.sensors["feet_ground_contact"].data
                sites = env._turn_sites
                samples.append(torch.cat((
                    turn_sole_heights(env), sensor.found > 0, sensor.force.norm(dim=-1),
                    robot.data.site_lin_vel_w[:, sites, :2].norm(dim=-1),
                    robot.data.site_ang_vel_w[:, sites, 2].abs(),
                    robot.data.joint_pos[:, hip:hip+1],
                ), dim=1))
        if feet is not None:
            trace = torch.stack(samples).cpu().numpy()
            for i, name in enumerate(("sole_z", "contact", "force_n", "speed_xy", "spin_z")):
                feet[name] = trace[:, :, i*2:i*2+2]
            feet["left_hip_yaw"] = trace[:, :, -1]
        return torch.stack(qs).cpu().numpy(), torch.stack(dones).cpu().numpy()
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("policy", type=Path)
    p.add_argument("--trials", type=int, default=32, help="Worlds per joystick input")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--save-traces", action="store_true")
    p.add_argument("--surface", choices=("floor", "mat"),
                   help="Use the step-turn task with calibrated limits and one surface")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--calibrate", action="store_true",
                      help="Sweep 31 commands and write a separate calibrated ONNX copy")
    mode.add_argument("--sequence", action="store_true",
                      help="Test repeated restarts, releases and direct reversal in one episode")
    args = p.parse_args()
    if args.trials <= 0:
        p.error("trials must be positive")
    if args.surface and args.calibrate:
        p.error("Calibrate separately after comparing both surfaces")
    if args.sequence:
        signs = np.repeat([1., -1.], args.trials)
        targets = np.concatenate([np.full(seconds * HZ, rate) for seconds, rate in SEQUENCE])
        targets = targets[:, None] * signs
        qpos, done = rollout(args.policy, targets, args.seed, surface=args.surface)
        report = summarize_sequence(qpos, done, signs)
        suffix = "sequence"
        traces = dict(targets=targets)
    else:
        commands = np.arange(-15, 16) / 10.0 if args.calibrate else RATES
        rates = np.repeat(commands, args.trials)
        targets = np.zeros((END, len(rates)))
        targets[START:RELEASE] = rates
        feet = {} if args.surface else None
        qpos, done = rollout(args.policy, targets, args.seed, surface=args.surface, feet=feet)
        report = summarize(qpos, done, rates)
        report.update(start_step=START, release_step=RELEASE)
        suffix = "sweep" if args.calibrate else "seed"
        traces = dict(rates=rates)
        if feet is not None:
            from mjlab_microduck.turn_metrics import summarize_footwork
            report["footwork"] = summarize_footwork(qpos, done, rates, **feet)
            traces.update(feet)
    if args.surface:
        report["surface"] = args.surface
        suffix = f"{args.surface}.{suffix}"
    report.update(sha256=hashlib.sha256(args.policy.read_bytes()).hexdigest(),
                  seed=args.seed, hz=HZ, end_step=len(targets), pushes=False)
    output = args.policy.with_suffix(f".{suffix}{args.seed}.json")
    if args.save_traces:
        np.savez_compressed(output.with_suffix(".npz"), qpos=qpos, done=done, **traces)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.calibrate:
        from mjlab_microduck.turn_calibration import calibrated_copy
        print("Calibrated copy:", calibrated_copy(args.policy, report))
    print(f"{output}  completed={report['completed']}/{report['total']}  "
          f"passed={report['passed']}/{report['total']}")


if __name__ == "__main__":
    main()

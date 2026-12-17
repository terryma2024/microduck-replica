"""Optional static joystick response curve for a normalized turn ONNX export."""
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def inverse_curve(rows, sign):
    """Invert one measured direction, preserving the origin and saturation."""
    points = [(0.0, 0.0)]
    for row in sorted(rows, key=lambda r: sign * r["command"]):
        command = sign * row["command"]
        if command <= 0:
            continue
        if row["completed"] != row["total"]:
            raise ValueError("Calibration requires complete trials at every speed")
        actual = sign * row["rate_rad_s"]["median"]
        # Ignore the nearly stationary plateau and any reversals in the sweep.
        if actual >= max(0.05, points[-1][0] + 0.02) and actual < 1.5:
            points.append((actual, command))
    if points[-1][0] < 1.0:
        raise ValueError("Insufficient yaw response for calibration")
    points.append((1.5, 1.5))
    return np.asarray(points)


def calibrated_copy(path: Path, report: dict) -> Path:
    """Prepend a piecewise-linear mapping on obs[50] before normalization.

    Positive and negative ReLU bases give separate slopes with exactly zero
    output at center. All other inputs and the trained actor are unchanged.
    """
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["sha256"]:
        raise ValueError("Sweep and policy hashes do not match")
    model = onnx.load(path)
    graph = model.graph
    if any(p.key == "turn_calibration" for p in model.metadata_props):
        raise ValueError("Start from the original export")
    if report["completed"] != report["total"]:
        raise ValueError("Sweep contains interrupted trials")
    inp, = graph.input
    if [d.dim_value for d in inp.type.tensor_type.shape.dim] != [1, 61]:
        raise ValueError("Expected a 61D Microduck actor")
    curves = {}
    signs, knots, weights = [], [], []
    for sign, side in ((-1, "right"), (1, "left")):
        curve = inverse_curve(report["by_command"], sign)
        curves[side] = curve.tolist()
        slopes = np.diff(curve[:, 1]) / np.diff(curve[:, 0])
        signs.extend([sign] * len(slopes))
        knots.extend(curve[:-1, 0])
        weights.extend(sign * np.diff(slopes, prepend=0.0))

    def constant(name, values, dtype=np.float32):
        graph.initializer.append(numpy_helper.from_array(np.asarray(values, dtype), name))
        return name

    for node in graph.node:
        for i, name in enumerate(node.input):
            if name == inp.name:
                node.input[i] = "turn_obs"
    node = helper.make_node
    prefix = [
        node("Split", [inp.name, constant("turn_split", [50, 1, 10], np.int64)],
             ["before_yaw", "stick", "after_yaw"], axis=1),
        node("Clip", ["stick", constant("yaw_min", -1.5), constant("yaw_max", 1.5)],
             ["bounded_yaw"]),
        node("MatMul", ["bounded_yaw", constant("signs", [signs])], ["directions"]),
        node("Sub", ["directions", constant("knots", knots)], ["offsets"]),
        node("Relu", ["offsets"], ["segments"]),
        node("MatMul", ["segments", constant("slopes", np.asarray(weights)[:, None])],
             ["mapped_yaw"]),
        node("Clip", ["mapped_yaw", "yaw_min", "yaw_max"], ["turn_yaw"]),
        node("Concat", ["before_yaw", "turn_yaw", "after_yaw"], ["turn_obs"], axis=1),
    ]
    for op in reversed(prefix):
        graph.node.insert(0, op)
    model.metadata_props.add(key="turn_calibration", value=json.dumps({
        "raw_sha256": report["sha256"], "seed": report["seed"], "curves": curves,
    }))
    onnx.checker.check_model(model, full_check=True)
    output = path.with_suffix(".calibrated.onnx")
    onnx.save(model, output)
    return output

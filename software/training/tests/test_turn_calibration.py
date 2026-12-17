import hashlib

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

from mjlab_microduck.turn_calibration import calibrated_copy, inverse_curve


def sweep():
    return [
        {"command": cmd, "completed": 8, "total": 8, "rate_rad_s": {"median": rate}}
        for cmd, rate in [(-1.5, -1.4), (-0.5, -0.30), (-0.1, -0.01),
                          (0., 0.), (0.5, 0.40), (1.5, 1.45)]
    ]


def test_calibration_interpolates_yaw_only_and_preserves_center(tmp_path):
    path = tmp_path / "raw.onnx"
    # Identity makes every observation visible after the input mapping.
    x = helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 61])
    y = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 61])
    graph = helper.make_graph([helper.make_node("Identity", ["obs"], ["out"])],
                              "test", [x], [y])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)],
                                ir_version=9), path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(sha256=digest, total=48, completed=48, by_command=sweep(), seed=1)
    calibrated = calibrated_copy(path, report)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    session = ort.InferenceSession(str(calibrated), providers=["CPUExecutionProvider"])
    for yaw in np.linspace(-1.8, 1.8, 73):
        obs = np.arange(61, dtype=np.float32).reshape(1, -1)
        obs[0, 50] = yaw
        actual, = session.run(None, {"obs": obs})
        expected = obs.copy()
        expected[0, 50] = np.interp(yaw, [-1.4, -.3, 0., .4, 1.45],
                                    [-1.5, -.5, 0., .5, 1.5])
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        if yaw == 0:
            assert actual[0, 50] == 0
    with pytest.raises(ValueError, match="hashes"):
        calibrated_copy(calibrated, report)
    report["sha256"] = hashlib.sha256(calibrated.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="original export"):
        calibrated_copy(calibrated, report)


def test_rejects_interrupted_or_unresponsive_sweeps():
    rows = sweep()
    rows[0]["completed"] -= 1
    with pytest.raises(ValueError, match="complete trials"):
        inverse_curve(rows, -1)
    with pytest.raises(ValueError, match="Insufficient"):
        inverse_curve(rows[:-1], 1)

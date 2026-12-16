"""Build a tiny YOLOv8 shaped ONNX model for harness tests (no training, random weights)."""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def make_tiny_detector(path: str, size: int = 64, nc: int = 4, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    c_out = 4 + nc
    w = numpy_helper.from_array((rng.normal(0, 0.3, (c_out, 3, 8, 8))).astype(np.float32), "W")
    b = numpy_helper.from_array((rng.normal(0, 0.1, (c_out,))).astype(np.float32), "B")
    shape = numpy_helper.from_array(np.array([1, c_out, -1], dtype=np.int64), "shape")
    scale = numpy_helper.from_array(np.array([size, size, size / 2, size / 2] + [1.0] * nc, dtype=np.float32).reshape(1, c_out, 1), "scale")
    nodes = [
        helper.make_node("Conv", ["images", "W", "B"], ["c"], kernel_shape=[8, 8], strides=[8, 8], name="conv0"),
        helper.make_node("Sigmoid", ["c"], ["s"], name="sig0"),
        helper.make_node("Reshape", ["s", "shape"], ["r"], name="reshape0"),
        helper.make_node("Mul", ["r", "scale"], ["output0"], name="mul0"),
    ]
    graph = helper.make_graph(
        nodes, "tiny",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, c_out, (size // 8) ** 2])],
        initializer=[w, b, shape, scale],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path

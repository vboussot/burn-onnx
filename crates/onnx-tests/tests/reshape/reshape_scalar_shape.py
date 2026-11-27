#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# Flatten a tensor through a shape computed from its own dimensions, as the PyTorch dynamo
# exporter writes `x.view(-1)` on dynamic shapes: the element count is a scalar
# (Shape -> Squeeze -> Mul), turned into a one-element shape vector by Reshape(numel, [-1]).

import numpy as np
import onnx
from onnx import helper, TensorProto
from onnx.reference import ReferenceEvaluator


def main():
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [6])
    neg_one = helper.make_tensor("neg_one", TensorProto.INT64, [1], [-1])

    nodes = [
        helper.make_node("Shape", ["x"], ["dim0_1d"], name="shape1", start=0, end=1),
        helper.make_node("Squeeze", ["dim0_1d"], ["dim0"], name="squeeze1"),
        helper.make_node("Shape", ["x"], ["dim1_1d"], name="shape2", start=1, end=2),
        helper.make_node("Squeeze", ["dim1_1d"], ["dim1"], name="squeeze2"),
        helper.make_node("Mul", ["dim0", "dim1"], ["numel"], name="mul1"),
        helper.make_node("Reshape", ["numel", "neg_one"], ["flat_shape"], name="reshape1"),
        helper.make_node("Reshape", ["x", "flat_shape"], ["y"], name="reshape2"),
    ]
    graph = helper.make_graph(nodes, "reshape_scalar_shape", [x], [y], [neg_one])
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 18)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, "reshape_scalar_shape.onnx")

    test_x = np.arange(6, dtype=np.float32).reshape(2, 3)
    result = ReferenceEvaluator(model).run(None, {"x": test_x})
    print(f"Input: {test_x}, output: {result[0]} (shape {result[0].shape})")


if __name__ == "__main__":
    main()

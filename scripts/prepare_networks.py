#!/usr/bin/env python3
"""Rewrites the tracking networks so that WebGPU can record each of them once and replay it.

usage: prepare_networks.py SIGRID_MASK/work/models/weights
"""

import math
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, compose, helper, numpy_helper, shape_inference, utils


def constant(graph, name, value):
    graph.initializer.append(numpy_helper.from_array(value, name))
    return name


def attention_to_matmul(graph, node):
    queries, picture = node.input
    [found] = node.output
    flat = constant(graph, f"{found}/flat", np.array([0, 0, -1], np.int64))
    pixels = f"{found}/pixels"
    flatten = helper.make_node("Reshape", [picture, flat], [pixels])
    match helper.get_attribute_value(node.attribute[0]):
        case b"bnc,bchw->bnhw":
            [shape] = [v.type.tensor_type.shape for v in graph.value_info if v.name == picture]
            sides = [0, 0] + [side.dim_value for side in shape.dim[2:]]
            square = constant(graph, f"{found}/square", np.array(sides, np.int64))
            return [
                flatten,
                helper.make_node("MatMul", [queries, pixels], [f"{found}/rows"]),
                helper.make_node("Reshape", [f"{found}/rows", square], [found]),
            ]
        case b"bnhw,bchw->bnc":
            return [
                flatten,
                helper.make_node("Reshape", [queries, flat], [f"{found}/shares"]),
                helper.make_node("Transpose", [pixels], [f"{found}/turned"], perm=[0, 2, 1]),
                helper.make_node("MatMul", [f"{found}/shares", f"{found}/turned"], [found]),
            ]
        case equation:
            raise ValueError(f"no rewrite for the Einsum {equation}")


def sign_to_comparison(graph, node):
    [value], [found] = node.input, node.output
    zero, two, one = (
        constant(graph, f"{found}/{number}", np.array(number, np.float32)) for number in (0, 2, 1)
    )
    return [
        helper.make_node("Greater", [value, zero], [f"{found}/positive"]),
        helper.make_node("Cast", [f"{found}/positive"], [f"{found}/share"], to=TensorProto.FLOAT),
        helper.make_node("Mul", [f"{found}/share", two], [f"{found}/double"]),
        helper.make_node("Sub", [f"{found}/double", one], [found]),
    ]


THOUGHTS = ["/net/cont_head/Add_output_0", "/net/Gather_output_0", "/net/Slice_1_output_0"]
REWRITES = {"Einsum": attention_to_matmul, "Sign": sign_to_comparison}


def rewritten(model, batch):
    for value in [*model.graph.input, *model.graph.output]:
        batches = value.type.tensor_type.shape.dim[0]
        if batches.HasField("dim_param"):
            batches.dim_value = batch
    model = shape_inference.infer_shapes(model, data_prop=True)
    graph = model.graph
    nodes = [
        new
        for node in graph.node
        for new in (REWRITES[node.op_type](graph, node) if node.op_type in REWRITES else [node])
    ]
    del graph.node[:]
    graph.node.extend(nodes)
    return model


def cut(model, inputs, outputs):
    return utils.Extractor(model).extract_model(inputs, outputs)


def joined(model, rows):
    graph = model.graph
    shape = constant(graph, "found/shape", np.array([rows, -1], np.int64))
    parts = []
    for value in graph.output:
        parts.append(f"{value.name}/row")
        graph.node.extend([
            helper.make_node("Reshape", [value.name, shape], [f"{value.name}/flat"]),
            helper.make_node("Cast", [f"{value.name}/flat"], [parts[-1]], to=TensorProto.FLOAT),
        ])
    wide = sum(
        math.prod(side.dim_value for side in value.type.tensor_type.shape.dim) // rows
        for value in graph.output
    )
    graph.node.append(helper.make_node("Concat", parts, ["found"], axis=1))
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info("found", TensorProto.FLOAT, [rows, wide]))
    return model


def split_apart(model, parts):
    graph = model.graph
    values = {value.name: value for value in graph.input}
    shapes = [[side.dim_value for side in values[name].type.tensor_type.shape.dim] for name in parts]
    wide = [math.prod(shape) for shape in shapes]
    nodes = [
        helper.make_node(
            "Split",
            ["found", constant(graph, "found/sizes", np.array(wide, np.int64))],
            [f"{name}/row" for name in parts],
            axis=1,
        )
    ]
    for name, shape in zip(parts, shapes):
        shape = constant(graph, f"{name}/shape", np.array(shape, np.int64))
        nodes.append(helper.make_node("Reshape", [f"{name}/row", shape], [name]))
    nodes.extend(graph.node)
    found = helper.make_tensor_value_info("found", TensorProto.FLOAT, [1, sum(wide)])
    rest = [value for name, value in values.items() if name not in parts]
    del graph.node[:], graph.input[:]
    graph.node.extend(nodes)
    graph.input.extend([found, *rest])
    return model


def widened(model):
    graph = model.graph
    half = TensorProto.FLOAT16
    tensors = [*graph.initializer]
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.type == onnx.AttributeProto.TENSOR:
                tensors.append(attribute.t)
            elif node.op_type == "Cast" and attribute.i == half:
                attribute.i = TensorProto.FLOAT
    for tensor in tensors:
        if tensor.data_type == half:
            wide = numpy_helper.to_array(tensor).astype(np.float32)
            tensor.CopyFrom(numpy_helper.from_array(wide, tensor.name))
    for value in [*graph.input, *graph.output]:
        if value.type.tensor_type.elem_type == half:
            value.type.tensor_type.elem_type = TensorProto.FLOAT
    del graph.value_info[:]
    return model


def with_needed_vertices(model):
    constants = {n.output[0]: n.attribute[0].t for n in model.graph.node if n.op_type == "Constant"}
    [picker] = [n for n in model.graph.node if n.op_type == "Gather" and n.input[0] == "vertices"]
    needed = numpy_helper.to_array(constants[picker.input[1]])
    [mesh] = [v.type.tensor_type.shape.dim[1].dim_value for v in model.graph.output if v.name == "vertices"]
    for name, tensor in constants.items():
        value = numpy_helper.to_array(tensor)
        if name == picker.input[1]:
            value = np.arange(len(needed))
        elif value.ndim and value.shape[-1] == mesh * 3:
            value = value.reshape(-1, mesh, 3)[:, needed].reshape(-1, len(needed) * 3)
        elif value.ndim and value.shape[0] % mesh == 0 and value.size:
            value = value.reshape(mesh, -1, *value.shape[1:])[needed].reshape(-1, *value.shape[1:])
        elif value.ndim == 1 and mesh in value:
            value = np.where(value == mesh, len(needed), value)
        tensor.CopyFrom(numpy_helper.from_array(value, tensor.name))
    return cut(model, [value.name for value in model.graph.input], ["joints_3d"])


def main(weights):
    def network(name, batch=1):
        return rewritten(onnx.load(weights / name), batch)

    def whole(model, outputs, rows):
        return joined(cut(model, [value.name for value in model.graph.input], outputs), rows)

    traits = ["mhr_params", "shape_params"]
    body = compose.merge_models(
        network("instanthmr-medium-fit1.onnx"),
        compose.add_prefix(with_needed_vertices(network("mhr-body.onnx")), "skeleton/"),
        [(name, f"skeleton/{name}") for name in traits],
        outputs=["skeleton/joints_3d"],
    )
    networks = {
        "body.onnx": joined(cut(body, ["image", "cliff_cond"], THOUGHTS), 1),
        "pose.onnx": split_apart(
            widened(cut(body, [*THOUGHTS, "crop_box", "cam"], ["skeleton/joints_3d"])), THOUGHTS
        ),
        "face.onnx": whole(network("glr16.onnx"), ["landmarks_pixel", "landmarks_variances"], 729),
        "hands.onnx": whole(
            network("hands16.onnx", 2), ["pt_uv", "pt_xyz", "pt_depth", "verify_logits"], 2
        ),
        "palms.onnx": whole(network("palms16.onnx"), ["boxes"], 5040),
    }
    for name, model in networks.items():
        onnx.checker.check_model(model)
        onnx.save(model, weights / name)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

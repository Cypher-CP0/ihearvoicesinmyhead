"""Derive short, fixed-shape CUDA graphs from the verified Qwen ONNX weights."""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def step(model):
    # One new frame and a rolling, left-padded history. The standard dynamic
    # model handles the initial prompt and contexts longer than this cache.
    graph = model.graph
    sizes = {"batch": 1, "cur": 1, "past": 160, "total": 161}
    for value in graph.input:
        for dim in value.type.tensor_type.shape.dim:
            if dim.dim_param:
                dim.dim_value = sizes[dim.dim_param]
    # For a single new token every earlier real token is visible. Supply its
    # additive mask directly, removing dynamic indexing during CUDA replay.
    mask = graph.input[2]
    mask.CopyFrom(helper.make_tensor_value_info("where", TensorProto.FLOAT, [1, 1, 1, 161]))
    required = {v.name for v in graph.output}
    keep = []
    for node in reversed(graph.node):
        if "where" not in node.output and required.intersection(node.output):
            keep.append(node)
            required.update(node.input)
    del graph.node[:]
    graph.node.extend(reversed(keep))
    del graph.value_info[:]
    for name, value in (("start", 1), ("end", 161), ("axis", 2)):
        graph.initializer.append(numpy_helper.from_array(np.array([value], np.int64), name))
    for i, output in enumerate(graph.output[2:]):
        name = f"history_{i}"
        graph.node.append(helper.make_node("Slice", [output.name, "start", "end", "axis"], [name]))
        output.name = name
        output.type.tensor_type.shape.dim[2].dim_value = 160


def decoder(model):
    # cuDNN rejects asymmetric padding. Make the left padding explicit.
    graph = model.graph
    nodes = []
    for i, node in enumerate(graph.node):
        if node.op_type == "Conv":
            for attr in node.attribute:
                if attr.name == "pads" and attr.ints[0] != attr.ints[1]:
                    left, right = attr.ints
                    attr.ints[:] = [0, 0]
                    pad = f"causal_pad_{i}"
                    sizes = np.array([0, 0, left, 0, 0, right], np.int64)
                    graph.initializer.append(numpy_helper.from_array(sizes, pad))
                    nodes.append(helper.make_node("Pad", [node.input[0], pad], [pad + "_out"]))
                    node.input[0] = pad + "_out"
        nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)


def predictor(model):
    # Only the large weight multiplications use FP16. Keep normalization,
    # attention scores and residual sums in FP32 to avoid overflow.
    graph = model.graph
    weights = {w.name: w for w in graph.initializer}
    # A speech prompt can push the gated MLP above FP16's range. Rescale
    # before casting and undo the power-of-two scale in FP32.
    for name, scale in (("scale_down", 1 / 256), ("scale_up", 256)):
        graph.initializer.append(numpy_helper.from_array(np.array(scale, np.float32), name))
    nodes = []
    for i, node in enumerate(graph.node):
        if node.op_type == "MatMul" and node.input[1] in weights:
            weight = weights[node.input[1]]
            half = numpy_helper.to_array(weight).astype(np.float16)
            weight.CopyFrom(numpy_helper.from_array(half, weight.name))
            source, dest = node.input[0], node.output[0]
            rescale = "/mlp/down_proj/" in node.name
            if rescale:
                nodes.append(helper.make_node("Mul", [source, "scale_down"], [f"scaled_{i}"]))
                source = f"scaled_{i}"
            node.input[0] = f"half_in_{i}"
            node.output[0] = f"half_out_{i}"
            nodes.append(helper.make_node("Cast", [source], [node.input[0]], to=TensorProto.FLOAT16))
            nodes.append(node)
            result = f"float_{i}" if rescale else dest
            nodes.append(helper.make_node("Cast", [node.output[0]], [result], to=TensorProto.FLOAT))
            if rescale:
                nodes.append(helper.make_node("Mul", [result, "scale_up"], [dest]))
        else:
            nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.value_info[:]


def prepare(folder):
    root = folder / "Qwen3-TTS-12Hz-0.6B-Base"
    target = root / "stream-v1"
    target.mkdir(exist_ok=True)
    for source, rewrite in (("cpu_int4/talker_cache", step),
                            ("cpu_int4/tok_decoder", decoder),
                            ("cuda_fp32/code_predictor", predictor)):
        path = target / (rewrite.__name__ + ".onnx")
        tmp = path.with_suffix(".part")
        model = onnx.load(root / (source + ".onnx"))
        rewrite(model)
        onnx.save(model, tmp)
        del model
        tmp.replace(path)
        print("Prepared", path.name, flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))

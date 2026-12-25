"""ONNX rewrites for the RVC2NG compiler."""

from collections import Counter
from collections.abc import Iterator

import onnx
from onnx import TensorProto, helper, numpy_helper

from modelconverter.utils import ModelconverterException

CALIBRATION_SPLIT = "rvc2ng_calibration_split"


def pack_inputs(graph: onnx.GraphProto, names: list[str]) -> None:
    """Split one calibration sample into inputs in config order.

    The SDK reads the same file for every input. Excluding this Split
    from quantization preserves independent scales for the original inputs.

    Raises:
        ModelconverterException: If the inputs differ from the config or
            have incompatible shapes or data types.
    """
    if set(names) != {t.name for t in graph.input}:
        raise ModelconverterException(
            "RVC2NG calibration inputs do not match the imported model."
        )
    first = graph.input[0].type.tensor_type
    if any(t.type.tensor_type != first for t in graph.input[1:]):
        raise ModelconverterException(
            "RVC2NG INT8 calibration requires inputs with matching shapes and data types."
        )
    shape = [d.dim_value for d in first.shape.dim]
    shape[-1] *= len(names)
    packed = helper.make_tensor_value_info(
        "rvc2ng_sample", first.elem_type, shape
    )
    split = helper.make_node(
        "Split",
        [packed.name],
        names,
        name=CALIBRATION_SPLIT,
        axis=-1,
        num_outputs=len(names),
    )
    del graph.input[:]
    graph.input.append(packed)
    graph.node.insert(0, split)


def restore_inputs(
    graph: onnx.GraphProto, inputs: list[onnx.ValueInfoProto]
) -> None:
    """Remove the calibration-only Split and restore the SDK's input order."""
    split = next(n for n in graph.node if n.name == CALIBRATION_SPLIT)
    graph.node.remove(split)
    del graph.input[:]
    graph.input.extend(inputs)


def _concat_slices(
    graph: onnx.GraphProto,
) -> Iterator[tuple[onnx.NodeProto, onnx.NodeProto]]:
    """Find Concat outputs used only by one Slice."""
    concats = {n.output[0]: n for n in graph.node if n.op_type == "Concat"}
    uses = Counter(name for n in graph.node for name in n.input)
    uses.update(o.name for o in graph.output)
    for node in list(graph.node):
        if node.op_type == "Slice" and len(node.input) == 5:
            data = node.input[0]
            if data in concats and uses[data] == 1:
                yield concats[data], node


def _reverses_planes(
    node: onnx.NodeProto,
    concat: onnx.NodeProto,
    constants: dict[str, int],
    info: dict[str, onnx.ValueInfoProto],
) -> bool:
    _, start, end, axis, step = node.input
    dim = concat.attribute[0].i
    if (
        constants.get(axis) != dim
        or constants.get(start) != -1
        or constants.get(step) != -1
        or constants.get(end, 0) >= -len(concat.input)
    ):
        return False
    for name in concat.input:
        if name not in info:
            return False
        shape = info[name].type.tensor_type.shape.dim
        if not -len(shape) <= dim < len(shape) or shape[dim].dim_value != 1:
            return False
    return True


def fold_reverse_slices(graph: onnx.GraphProto) -> bool:
    """Replace a full reverse Slice of concatenated singleton planes.

    The SDK cannot compile the negative stride in Neural Depth's cost volume.
    Reversing the Concat inputs gives the same order along that axis.

    Returns:
        Whether the graph changed.
    """
    info = {v.name: v for v in [*graph.input, *graph.value_info]}
    constants = {
        t.name: int(numpy_helper.to_array(t).item())
        for t in graph.initializer
        if t.data_type in (TensorProto.INT64, TensorProto.INT32)
        and list(t.dims) == [1]
    }
    changed = False
    for concat, node in _concat_slices(graph):
        data = node.input[0]
        if not _reverses_planes(node, concat, constants, info):
            continue
        if data in info:
            graph.value_info.remove(info[data])
        concat.input[:] = list(reversed(concat.input))
        concat.output[0] = node.output[0]
        graph.node.remove(node)
        changed = True
    return changed

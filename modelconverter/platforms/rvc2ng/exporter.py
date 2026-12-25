"""Compile ONNX networks for RVC2NG."""

import re
from pathlib import Path

import onnx
from luxonis_ml.typing import Params
from onnx import TensorProto, helper
from typing_extensions import override

from modelconverter.platforms.base_exporter import Exporter
from modelconverter.utils import (
    ModelconverterException,
    onnx_attach_normalization_to_inputs,
)
from modelconverter.utils.config import InputConfig
from modelconverter.utils.onnx_tools import insert_before_consumers
from modelconverter.utils.types import InputFileType, Platform, is_rvc2ng_model


def _prepare_graph(
    model: onnx.ModelProto, inputs: dict[str, InputConfig]
) -> None:
    graph = model.graph
    for tensor in graph.input:
        cfg = inputs[tensor.name]
        dtype = tensor.type.tensor_type.elem_type
        if cfg.is_raw_input or dtype == TensorProto.UINT8:
            continue
        name = f"{tensor.name}_cast"
        cast = helper.make_node("Cast", [tensor.name], [name], to=dtype)
        insert_before_consumers(graph, tensor.name, name, [cast])
        tensor.type.tensor_type.elem_type = TensorProto.UINT8

    _reduce_before_sigmoid(graph)


def _reduce_before_sigmoid(graph: onnx.GraphProto) -> None:
    """Avoid reading YOLO scores back from the accelerator output buffer."""
    logits = {
        node.output[0]: node.input[0]
        for node in graph.node
        if node.op_type == "Sigmoid"
    }
    for index in reversed(range(len(graph.node))):
        node = graph.node[index]
        if node.op_type == "ReduceMax" and node.input[0] in logits:
            output = node.output[0]
            node.input[0] = logits[node.input[0]]
            node.output[0] = f"{output}_logits"
            graph.node.insert(
                index + 1,
                helper.make_node("Sigmoid", [node.output[0]], [output]),
            )


class RVC2NGExporter(Exporter):
    """Compile a fixed-shape ONNX model for RVC2NG in FP16.

    Call ``run()`` to produce the native ``.bin`` used by both the
    emulator and the device.
    """

    platform = Platform.RVC2NG

    @override
    def exporter_buildinfo(self) -> Params:
        """Return the version reported by the compiler during export."""
        return {"compiler_version": self._compiler_version}

    @override
    def export(self) -> Path:
        """Prepare the ONNX graph and compile it with ``a3000conv``.

        Image inputs accept uint8 pixels. The graph handles the cast and
        configured normalization. Raw tensor inputs skip the image cast.

        Returns:
            Path to the compiled binary in the intermediate directory.

        Raises:
            ModelconverterException: If the input is not ONNX, an input
                shape is unresolved, or calibration is enabled.

        """
        if self._input_file_type != InputFileType.ONNX:
            raise ModelconverterException(
                "RVC2NG conversion requires an ONNX model."
            )
        if not self._disable_calibration:
            raise ModelconverterException("RVC2NG supports FP16 export only.")
        self._validate_requested_preprocessing()
        shapes: list[str] = []
        for inp in self._inputs.values():
            if not inp.shape or any(dim <= 0 for dim in inp.shape):
                raise ModelconverterException(
                    f"RVC2NG requires a fixed shape for '{inp.name}'."
                )
            shapes.extend(
                [
                    "--shape_config",
                    f"{inp.name} {','.join(map(str, inp.shape))}",
                ]
            )
        work = self.intermediate_outputs_dir
        self._input_model = onnx_attach_normalization_to_inputs(
            self._input_model, work / "normalized.onnx", self._inputs
        )
        if not self._onnx_optimizations.all_disabled():
            self._optimize_onnx()
        model = onnx.load(self._input_model)
        _prepare_graph(model, self._inputs)
        onnx.checker.check_model(model)
        prepared = work / "prepared.onnx"
        onnx.save(model, prepared)
        imported = work / "imported" / f"{self.model_name}.onnx"
        args = [
            "a3000conv",
            "--opmode",
            "import",
            "--onnx-model",
            str(prepared),
            "--net-output",
            str(imported),
            *shapes,
        ]
        self._subprocess_run(args, "import")
        result = self._subprocess_run(
            [
                "a3000conv",
                "--opmode",
                "export",
                "--model-input",
                str(imported),
                "--model-output",
                str(work / "exported"),
            ],
            "export",
        )
        binary = work / "exported" / f"{self.model_name}.bin"
        if not is_rvc2ng_model(binary):
            raise ModelconverterException(f"Invalid RVC2NG export: {binary}")
        version = re.search(r"a3000conv : v(\S+)", result.stdout.decode())
        if not version:
            raise ModelconverterException("Missing RVC2NG compiler version.")
        self._compiler_version = version[1]
        self._inference_model_path = binary
        return binary

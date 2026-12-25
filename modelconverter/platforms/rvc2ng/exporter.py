"""Compile ONNX networks for RVC2NG."""

import re
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnx
from luxonis_ml.typing import Params
from onnx import TensorProto, helper
from typing_extensions import override

from modelconverter.platforms.base_exporter import CalibrationEntry, Exporter
from modelconverter.platforms.rvc2ng.graph import (
    CALIBRATION_SPLIT,
    fold_reverse_slices,
    pack_inputs,
    restore_inputs,
)
from modelconverter.utils import (
    ModelconverterException,
    onnx_attach_normalization_to_inputs,
)
from modelconverter.utils.config import InputConfig
from modelconverter.utils.onnx_tools import insert_before_consumers
from modelconverter.utils.preprocessing import (
    read_user_calibration_tensor,
    reorder_layout,
)
from modelconverter.utils.types import (
    DataType,
    InputFileType,
    Platform,
    is_rvc2ng_model,
)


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
    """Compile a fixed-shape ONNX model for RVC2NG in FP16 or INT8.

    Call ``run()`` to produce the native ``.bin`` used by both the
    emulator and the device.
    """

    platform = Platform.RVC2NG

    @override
    def exporter_buildinfo(self) -> Params:
        """Return the version reported by the compiler during export."""
        return {"compiler_version": self._compiler_version}

    def _calibration_tensor(
        self, entry: CalibrationEntry, dtype: DataType
    ) -> npt.NDArray[np.generic]:
        path, inp, calib = entry
        assert inp.shape is not None
        assert inp.layout is not None
        if calib.is_user_tensor(path):
            sample = read_user_calibration_tensor(
                path, raw_shape=inp.shape, data_type=dtype, input_name=inp.name
            )
        else:
            sample, layout = self.read_calibration_file(inp, calib, path)
            sample = reorder_layout(sample, layout, inp.layout)
            sample = sample.astype(dtype.as_numpy_dtype(), copy=False)
        if (
            sample.shape != tuple(inp.shape)
            or sample.dtype != dtype.as_numpy_dtype()
        ):
            raise ModelconverterException(
                f"Calibration sample {path} has {sample.dtype} {sample.shape}, "
                f"expected {dtype.value} {inp.shape} for '{inp.name}'."
            )
        return sample

    def _quantize(self, imported: Path, model: onnx.ModelProto) -> Path:
        """Give the SDK one file per sample, then export the original inputs."""
        tensors = list(model.graph.input)
        dtype = DataType.from_onnx_dtype(tensors[0].type.tensor_type.elem_type)
        layers = list(self.config.rvc2ng.exclude_layers)
        source = imported
        if len(tensors) > 1:
            pack_inputs(model.graph, list(self._inputs))
            layers.append(CALIBRATION_SPLIT)
            source = self.intermediate_outputs_dir / "packed" / imported.name
            source.parent.mkdir()
            onnx.save(model, source)

        dataset = self.intermediate_outputs_dir / "calibration"
        dataset.mkdir()
        for index, entries in enumerate(self._calibration_samples()):
            arrays = [
                self._calibration_tensor(entry, dtype) for entry in entries
            ]
            sample = (
                np.concatenate(arrays, axis=-1)
                if len(arrays) > 1
                else arrays[0]
            )
            np.save(dataset / f"{index}.npy", sample)

        args = [
            "a3000conv",
            "--opmode",
            "quantize",
            "--model-input",
            str(source),
            "--dataset",
            str(dataset),
            "--datareader_type",
            "npy",
        ]
        if layers:
            args.extend(["--cust-quantize-layers", " ".join(layers)])
        self._subprocess_run(args, "quantize")
        quantized = imported.with_suffix(".int8.onnx")
        if len(tensors) > 1:
            model = onnx.load(source.with_suffix(".int8.onnx"))
            restore_inputs(model.graph, tensors)
            onnx.checker.check_model(model)
            onnx.save(model, quantized)
        return quantized

    @override
    def export(self) -> Path:
        """Prepare the ONNX graph and compile it with ``a3000conv``.

        By default, the graph accepts uint8 images and applies normalization.
        INT8 calibration tensors must match the prepared input's shape and
        dtype. The compiler leaves excluded layers in floating point.

        Returns:
            Path to the compiled binary in the intermediate directory.

        Raises:
            ModelconverterException: If the input is not ONNX, an input
                shape is unresolved, or INT8 inputs differ in shape or dtype.

        """
        if self._input_file_type != InputFileType.ONNX:
            raise ModelconverterException(
                "RVC2NG conversion requires an ONNX model."
            )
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
        model = onnx.load(imported)
        if fold_reverse_slices(model.graph):
            onnx.save(model, imported)
        if not self._disable_calibration:
            imported = self._quantize(imported, model)
        args = [
            "a3000conv",
            "--opmode",
            "export",
            "--model-input",
            str(imported),
            "--model-output",
            str(work / "exported"),
        ]
        config = self.config.rvc2ng
        if config.tune_execution_order:
            args.extend(
                [
                    "--tune-exec-order",
                    "--max-evals",
                    str(config.max_evals),
                    "--seed",
                    str(config.seed),
                ]
            )
        result = self._subprocess_run(args, "export")
        binary = work / "exported" / imported.with_suffix(".bin").name
        if not is_rvc2ng_model(binary):
            raise ModelconverterException(f"Invalid RVC2NG export: {binary}")
        version = re.search(r"a3000conv : v(\S+)", result.stdout.decode())
        if not version:
            raise ModelconverterException("Missing RVC2NG compiler version.")
        self._compiler_version = version[1]
        self._inference_model_path = binary
        return binary

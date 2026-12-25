"""Reading of input and output metadata from model files.

Use `get_metadata` to read tensor shapes and types. Readers that need
a platform-specific runtime import it inside the corresponding function.
"""

import io
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import onnx

from modelconverter.utils.subprocess import subprocess_run
from modelconverter.utils.types import DataType, is_rvc2ng_model

if TYPE_CHECKING:
    import tflite


@dataclass
class Metadata:
    """Shapes and data types of a model's inputs and outputs.

    Attributes:
        input_shapes: Shape of each input, keyed by input name.
        input_dtypes: Data type of each input, keyed by input name.
        output_shapes: Shape of each output, keyed by output name.
        output_dtypes: Data type of each output, keyed by output name.

    """

    input_shapes: dict[str, list[int]]
    input_dtypes: dict[str, DataType]
    output_shapes: dict[str, list[int]]
    output_dtypes: dict[str, DataType]


def get_metadata(model_path: Path) -> Metadata:
    """Read the metadata of a model, whatever format it is in.

    The file suffix identifies the format except for ``.bin`` files.
    Their header distinguishes RVC2NG models from OpenVINO IR weights.

    Args:
        model_path: Path to the model file. For an IR model either the
            ``.xml`` or the ``.bin`` file may be given, the other one
            being derived from it. RVC2NG binaries contain their own
            tensor definitions.

    Returns:
        Metadata of the model's inputs and outputs.

    Raises:
        ValueError: If the suffix is not one of the supported formats,
            an ONNX or IR model cannot be read, or an RVC2NG binary
            has invalid tensor metadata. Other errors propagate, such as
            ``FileNotFoundError`` for a missing file.

    """
    suffix = model_path.suffix
    if suffix in {".dlc", ".csv"}:
        return _get_metadata_dlc(model_path)
    if suffix == ".onnx":
        return _get_metadata_onnx(model_path)
    if is_rvc2ng_model(model_path):
        return _get_metadata_rvc2ng(model_path)
    if suffix in {".xml", ".bin"}:
        if suffix == ".xml":
            xml_path = model_path
            bin_path = model_path.with_suffix(".bin")
        else:
            bin_path = model_path
            xml_path = model_path.with_suffix(".xml")
        return _get_metadata_ir(bin_path, xml_path)
    if suffix in {".hef", ".har"}:
        return _get_metadata_hailo(model_path)
    if suffix == ".tflite":
        return _get_metadata_tflite(model_path)
    raise ValueError(f"Unsupported model format: {suffix}")


def _rvc2ng_commands(path: Path) -> str:
    """Read the SDK's LZ4-compressed command text without loading weights.

    Each header entry holds a tag, a payload-relative offset and the
    compressed and uncompressed lengths in bytes.

    Returns:
        The command text containing the ordered tensor declarations.

    Raises:
        ValueError: If the command section is missing or exceeds 64 MiB.

    """
    from lz4.block import decompress

    entry = struct.Struct("<4sIII")
    with path.open("rb") as stream:
        _, header_size, _, _ = entry.unpack(stream.read(entry.size))
        for _ in range(header_size // entry.size - 1):
            tag, offset, size, length = entry.unpack(stream.read(entry.size))
            if tag == b"tcmd":
                if max(size, length) > 64 * 1024 * 1024:
                    raise ValueError("RVC2NG command text exceeds 64 MiB.")
                stream.seek(header_size + offset)
                return decompress(
                    stream.read(size), uncompressed_size=length
                ).decode()
    raise ValueError(f"Missing RVC2NG command text in {path}.")


def _get_metadata_rvc2ng(model_path: Path) -> Metadata:
    """Read tensors in SDK order. Unmarked float and double use FP16."""
    from lz4.block import LZ4BlockError

    try:
        commands = _rvc2ng_commands(model_path)
    except (struct.error, LZ4BlockError) as exc:
        raise ValueError(f"Invalid RVC2NG binary: {model_path}") from exc

    metadata = Metadata({}, {}, {}, {})
    tensors = re.findall(
        r"^##### model_(input|output) (.+?) \{([\d, ]+)\}\s+"
        r"tensor\((\w+)\)(?: (float32))?",
        commands,
        re.MULTILINE,
    )
    for kind, name, shape, dtype, override in tensors:
        if kind == "input":
            shapes, dtypes = metadata.input_shapes, metadata.input_dtypes
        else:
            shapes, dtypes = metadata.output_shapes, metadata.output_dtypes
        shapes[name] = [int(n) for n in shape.split(",")]
        default = "float16" if dtype in {"float", "double"} else dtype
        dtypes[name] = DataType(override or default)
    if not metadata.input_shapes or not metadata.output_shapes:
        raise ValueError(f"Missing RVC2NG tensor metadata in {model_path}.")
    return metadata


def _get_metadata_dlc(path: Path) -> Metadata:
    content = _dlc_info_csv(path).read_text()
    metadata = {}
    for typ in ["input", "output"]:
        section = _dlc_section(content, typ)
        if section is None:
            continue
        metadata |= _dlc_tensor_metadata(_table_to_csv(section), typ)
    return Metadata(**metadata)


def _dlc_info_csv(path: Path) -> Path:
    """Return the ``snpe-dlc-info`` CSV of a DLC, refreshed when stale.

    A ``.csv`` path is taken as the CSV itself.
    """
    if path.suffix == ".csv":
        return path
    csv_path = path.with_suffix(".info.csv")
    if (
        not csv_path.exists()
        or csv_path.stat().st_mtime < path.stat().st_mtime
    ):
        subprocess_run(
            ["snpe-dlc-info", "-i", path, "-s", csv_path], silent=True
        )
    return csv_path


def _dlc_section(content: str, typ: str) -> str | None:
    """Cut the input or the output table out of ``snpe-dlc-info`` output.

    Returns:
        The table, or ``None`` when the output has no such table.
    """
    header_pattern = f"{typ.capitalize()} Name"
    start_index = content.find(header_pattern)
    if start_index == -1:
        return None

    line_start = content.rfind("\n", 0, start_index) + 1
    end_markers = (
        ["Output Name"]
        if typ == "input"
        else ["Unconsumed Tensor Name", "Total parameters:"]
    )
    search_from = start_index + len(header_pattern)
    endings = [content.find(marker, search_from) for marker in end_markers]
    end_index = min((i for i in endings if i != -1), default=len(content))
    return content[line_start:end_index].strip()


def _table_to_csv(section: str) -> str:
    """Turn a table drawn with ``|``, ``-`` and ``+`` into CSV lines."""
    cleaned_lines = []
    for line in section.split("\n"):
        cleaned_line = line.strip()
        if not cleaned_line or all(c in "-|+= " for c in cleaned_line):
            continue
        if cleaned_line.startswith("|") and cleaned_line.endswith("|"):
            cleaned_line = re.sub(r"\s*\|\s*", ",", cleaned_line[1:-1].strip())
        cleaned_lines.append(cleaned_line)
    return "\n".join(cleaned_lines)


def _dlc_tensor_metadata(
    csv_text: str, typ: str
) -> dict[str, dict[str, list[int]] | dict[str, DataType]]:
    """Read the shapes and the data types of the tensors of a table."""
    import polars as pl

    name_column = f"{typ.capitalize()} Name"
    df = pl.read_csv(io.StringIO(csv_text))
    shapes = df.select(
        [
            pl.col(name_column),
            pl.col("Dimensions").str.split(",").cast(pl.List(pl.Int64)),
        ]
    ).to_dict(as_series=False)
    dtypes = df.select([pl.col(name_column), pl.col("Type")]).to_dict(
        as_series=False
    )
    return {
        f"{typ}_shapes": dict(
            zip(
                map(str, shapes[name_column]),
                shapes["Dimensions"],
                strict=True,
            )
        ),
        f"{typ}_dtypes": {
            str(name): DataType.from_dlc_dtype(dtype)
            for name, dtype in zip(
                dtypes[name_column], dtypes["Type"], strict=True
            )
        },
    }


def _get_metadata_ir(bin_path: Path, xml_path: Path) -> Metadata:
    from openvino.runtime import Core

    ie = Core()
    try:
        model = ie.read_model(model=str(xml_path), weights=str(bin_path))
    except Exception as e:
        raise ValueError(
            f"Failed to load IR model: `{bin_path}` and `{xml_path}`"
        ) from e

    input_shapes = {}
    input_dtypes = {}
    output_shapes = {}
    output_dtypes = {}

    for inp in model.inputs:
        name = next(iter(inp.names))
        input_shapes[name] = list(inp.shape)
        input_dtypes[name] = DataType.from_ir_runtime_dtype(
            inp.element_type.get_type_name()
        )
    for output in model.outputs:
        name = next(iter(output.names))
        output_shapes[name] = list(output.shape)
        output_dtypes[name] = DataType.from_ir_runtime_dtype(
            output.element_type.get_type_name()
        )

    return Metadata(
        input_shapes=input_shapes,
        input_dtypes=input_dtypes,
        output_shapes=output_shapes,
        output_dtypes=output_dtypes,
    )


def _get_metadata_onnx(onnx_path: Path) -> Metadata:
    try:
        model = onnx.load(str(onnx_path))
    except Exception as e:
        raise ValueError(f"Failed to load ONNX model: `{onnx_path}`") from e

    input_shapes = {}
    input_dtypes = {}
    output_shapes = {}
    output_dtypes = {}

    for inp in model.graph.input:
        shape = [dim.dim_value for dim in inp.type.tensor_type.shape.dim]
        input_shapes[inp.name] = shape
        input_dtypes[inp.name] = DataType.from_onnx_dtype(
            inp.type.tensor_type.elem_type
        )

    for output in model.graph.output:
        shape = [dim.dim_value for dim in output.type.tensor_type.shape.dim]
        output_shapes[output.name] = shape
        output_dtypes[output.name] = DataType.from_onnx_dtype(
            output.type.tensor_type.elem_type
        )

    return Metadata(
        input_shapes=input_shapes,
        input_dtypes=input_dtypes,
        output_shapes=output_shapes,
        output_dtypes=output_dtypes,
    )


def _get_metadata_tflite(model_path: Path) -> Metadata:
    import tflite

    with model_path.open("rb") as f:
        data = f.read()

    subgraph = tflite.Model.GetRootAsModel(data, 0).Subgraphs(0)

    if subgraph is None:
        raise ValueError("Failed to load TFLite model.")

    input_shapes = {}
    input_dtypes = {}
    output_shapes = {}
    output_dtypes = {}

    for i in range(subgraph.InputsLength()):
        name, shape, dtype = _read_tflite_tensor(subgraph, subgraph.Inputs(i))
        input_shapes[name] = shape
        input_dtypes[name] = dtype

    for i in range(subgraph.OutputsLength()):
        name, shape, dtype = _read_tflite_tensor(subgraph, subgraph.Outputs(i))
        output_shapes[name] = shape
        output_dtypes[name] = dtype

    return Metadata(
        input_shapes=input_shapes,
        input_dtypes=input_dtypes,
        output_shapes=output_shapes,
        output_dtypes=output_dtypes,
    )


def _get_metadata_hailo(model_path: Path) -> Metadata:
    from hailo_sdk_client import ClientRunner

    input_shapes = {}
    input_dtypes = {}
    output_shapes = {}
    output_dtypes = {}
    runner = ClientRunner(hw_arch="hailo8", har=str(model_path))
    for params in runner.get_hn_dict()["layers"].values():
        if params["type"] in ["input_layer", "output_layer"]:
            name = params["original_names"][0]
            shape = list(params["input_shapes"][0])
            if shape[0] == -1:
                shape[0] = 1
            # TODO: should find a way to read the dtypes from Hailo SDK instead of hard-coding int8
            if params["type"] == "input_layer":
                input_shapes[name] = shape
                input_dtypes[name] = DataType.INT8
            else:
                output_shapes[name] = shape
                output_dtypes[name] = DataType.INT8

    return Metadata(
        input_shapes=input_shapes,
        input_dtypes=input_dtypes,
        output_shapes=output_shapes,
        output_dtypes=output_dtypes,
    )


def _read_tflite_tensor(
    subgraph: "tflite.SubGraph", tensor_index: int
) -> tuple[str, list[int], DataType]:
    tensor = subgraph.Tensors(tensor_index)
    if tensor is None:
        raise ValueError(
            f"TFLite model has no tensor at index {tensor_index}."
        )
    name = tensor.Name()
    if name is None:
        raise ValueError(f"TFLite tensor at index {tensor_index} has no name.")
    return (
        name.decode("utf-8"),
        [tensor.Shape(j) for j in range(tensor.ShapeLength())],
        DataType.from_tensorflow_dtype(tensor.Type()),
    )

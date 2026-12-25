"""RVC2NG conversion contracts that can be checked without the SDK."""

import json
import struct
import tarfile
from pathlib import Path
from unittest.mock import Mock

import lz4.block
import numpy as np
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

import modelconverter.__main__ as cli
from modelconverter.platforms import base_exporter
from modelconverter.platforms.rvc2ng.exporter import _reduce_before_sigmoid
from modelconverter.utils import docker_utils
from modelconverter.utils.metadata import get_metadata
from modelconverter.utils.types import DataType, InputFileType, Platform
from tests.helpers.onnx_factory import build_toy_conv_onnx


def _binary(commands: bytes) -> bytes:
    packed = lz4.block.compress(commands, store_size=False)
    return (
        struct.pack("<4sIII", b"bhdr", 48, 0, 0)
        + struct.pack("<4sIII", b"bver", 0, 0, 0)
        + struct.pack("<4sIII", b"tcmd", 16, len(packed), len(commands))
        + bytes(16)
        + packed
    )


def test_local_image_only(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(docker_utils, "check_docker", lambda: None)
    monkeypatch.setattr(
        docker_utils, "get_local_docker_image", lambda *args: None
    )
    monkeypatch.setattr(
        docker_utils, "pull_image", lambda *args: pytest.fail("Registry pull")
    )
    with pytest.raises(FileNotFoundError, match="a3000conv"):
        docker_utils.get_docker_image("rvc2ng", "latest", "2.3.0.1")


def test_reuse_local_image(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(docker_utils, "check_docker", lambda: None)
    image = "luxonis/modelconverter-rvc2ng:2.3.0.1-latest"
    monkeypatch.setattr(
        docker_utils, "get_local_docker_image", lambda *args: image
    )
    assert (
        docker_utils.get_docker_image("rvc2ng", "latest", "2.3.0.1") == image
    )


def test_binary_format(tmp_path: Path):
    path = tmp_path / "model.bin"
    path.write_bytes(b"weights")
    assert InputFileType.from_path(path) == InputFileType.IR
    path.write_bytes(_binary(b"no tensors"))
    assert InputFileType.from_path(path) == InputFileType.RVC2NG
    with pytest.raises(ValueError, match="tensor metadata"):
        get_metadata(path)


def test_truncated_binary(tmp_path: Path):
    path = tmp_path / "model.bin"
    path.write_bytes(_binary(b"command text")[:20])
    with pytest.raises(ValueError, match="Invalid RVC2NG binary"):
        get_metadata(path)


def test_standalone_binary_metadata(tmp_path: Path):
    path = tmp_path / "model.bin"
    path.write_bytes(
        _binary(
            b"##### model_input y {1,4,8,8}  tensor(float) float32\n"
            b"##### model_input x {1,4,8,8}  tensor(float)\n"
            b"##### model_output sum {1,4,8,8}  tensor(float)\n"
        )
    )
    metadata = get_metadata(path)
    assert list(metadata.input_shapes) == ["y", "x"]
    assert metadata.input_dtypes == {
        "y": DataType.FLOAT32,
        "x": DataType.FLOAT16,
    }
    assert metadata.output_shapes == {"sum": [1, 4, 8, 8]}
    assert metadata.output_dtypes == {"sum": DataType.FLOAT16}


def test_native_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model = build_toy_conv_onnx(tmp_path / "toy.onnx")
    frame = np.random.default_rng(42).integers(
        0, 256, (1, 3, 32, 32), dtype=np.uint8
    )
    expected = ort.InferenceSession(str(model)).run(
        None, {"img": frame[:, ::-1].astype(np.float32) / 255}
    )[0]

    def compiler(cmd: list[str]) -> Mock:
        if "import" in cmd:
            actual = ort.InferenceSession(
                cmd[cmd.index("--onnx-model") + 1]
            ).run(None, {"img": frame})[0]
            np.testing.assert_allclose(
                np.asarray(actual), np.asarray(expected), atol=1e-5
            )
        else:
            dest = Path(cmd[cmd.index("--model-output") + 1])
            dest.mkdir()
            (dest / "toy.bin").write_bytes(
                _binary(
                    b"##### model_input img {1,3,32,32}  tensor(uint8)\n"
                    b"##### model_output out {1,4,32,32}  tensor(float)\n"
                )
            )
        return Mock(stdout=b"a3000conv : v2.3.0.1\n")

    monkeypatch.setattr(base_exporter, "subprocess_run", compiler)
    command, bound, _ = cli.app.parse_args(
        [
            "convert",
            "rvc2ng",
            "--path",
            str(model),
            "--output-dir",
            "result",
            "scale_values",
            "255",
            "keep_intermediate_outputs",
            "false",
        ]
    )
    assert bound.arguments["platform"] is Platform.RVC2NG
    command(*bound.args, **bound.kwargs)
    result = tmp_path / "output" / "result"
    with tarfile.open(result / "toy.rvc2ng.tar.xz") as archive:
        assert set(archive.getnames()) == {
            "config.json",
            "config.yaml",
            "buildinfo.json",
            "toy.bin",
        }
        cfg = archive.extractfile("config.json")
        assert cfg is not None
        network = json.load(cfg)["model"]
    assert network["metadata"]["precision"] == "float16"
    assert network["inputs"][0]["dtype"] == "uint8"
    assert network["inputs"][0]["preprocessing"]["dai_type"] == "BGR888p"
    assert network["outputs"][0]["dtype"] == "float16"
    assert network["outputs"][0]["shape"] == [1, 4, 32, 32]


def test_yolo_head_keeps_scores_and_maximum():
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 3])
    scores = helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 3])
    best = helper.make_tensor_value_info("best", TensorProto.FLOAT, [1, 1])
    graph = helper.make_graph(
        [
            helper.make_node("Sigmoid", ["logits"], ["scores"]),
            helper.make_node("ReduceMax", ["scores"], ["best"], axes=[1]),
        ],
        "head",
        [logits],
        [scores, best],
    )
    _reduce_before_sigmoid(graph)
    assert graph.node[1].input[0] == "logits"
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    )
    values = np.array([[-2, 1, 0]], dtype=np.float32)
    outputs = ort.InferenceSession(model.SerializeToString()).run(
        None, {"logits": values}
    )
    expected = 1 / (1 + np.exp(-values))
    np.testing.assert_allclose(np.asarray(outputs[0]), expected, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(outputs[1]), expected.max(axis=1, keepdims=True)
    )

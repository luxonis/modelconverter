"""RVC2NG conversion contracts that can be checked without the SDK."""

import csv
import hashlib
import json
import shutil
import struct
import sys
import tarfile
from pathlib import Path
from unittest.mock import Mock

import lz4.block
import numpy as np
import numpy.typing as npt
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper
from PIL import Image

import modelconverter.__main__ as cli
import modelconverter.platforms.rvc2ng.benchmark as ng_benchmark
from modelconverter.platforms import base_exporter, get_benchmark
from modelconverter.platforms.dai_benchmark import _node_latency
from modelconverter.platforms.rvc2ng.benchmark import RVC2NGBenchmark
from modelconverter.platforms.rvc2ng.exporter import (
    RVC2NGExporter,
    _reduce_before_sigmoid,
)
from modelconverter.platforms.rvc2ng.graph import (
    CALIBRATION_SPLIT,
    fold_reverse_slices,
    pack_inputs,
)
from modelconverter.utils import ModelconverterException, docker_utils
from modelconverter.utils.config import Config, RVC2NGConfig
from modelconverter.utils.metadata import get_metadata
from modelconverter.utils.types import DataType, InputFileType, Platform
from tests.helpers.onnx_factory import build_onnx, build_toy_conv_onnx


def _binary(commands: bytes) -> bytes:
    packed = lz4.block.compress(commands, store_size=False)
    return (
        struct.pack("<4sIII", b"bhdr", 48, 0, 0)
        + struct.pack("<4sIII", b"bver", 0, 0, 0)
        + struct.pack("<4sIII", b"tcmd", 16, len(packed), len(commands))
        + bytes(16)
        + packed
    )


@pytest.fixture
def docker_client(monkeypatch: pytest.MonkeyPatch) -> Mock:
    client = Mock()
    client.images.list.return_value = []
    monkeypatch.setattr(docker_utils, "check_docker", lambda: None)
    monkeypatch.setattr(
        docker_utils, "get_docker_client_from_active_context", lambda: client
    )
    return client


def test_pull_internal_image(docker_client: Mock):
    docker_client.images.list.return_value = [
        Mock(tags=["ghcr.io/luxonis/modelconverter-rvc2ng:2.3.0.1-latest"])
    ]
    docker_client.api.pull.return_value = []

    image = docker_utils.get_docker_image("rvc2ng", "latest", "2.3.0.1")

    assert (
        image == "ghcr.io/luxonis/modelconverter-rvc2ng-private:2.3.0.1-latest"
    )
    docker_client.api.pull.assert_called_once_with(
        "ghcr.io/luxonis/modelconverter-rvc2ng-private",
        tag="2.3.0.1-latest",
        stream=True,
    )


def test_local_build_without_registry_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, docker_client: Mock
):
    monkeypatch.chdir(tmp_path)
    docker_client.api.pull.return_value = [b'{"error": "denied"}']

    with pytest.raises(FileNotFoundError, match="a3000conv"):
        docker_utils.get_docker_image("rvc2ng", "latest", "2.3.0.1")
    docker_client.api.pull.assert_called_once()


def test_reuse_local_image(docker_client: Mock):
    image = "ghcr.io/luxonis/modelconverter-rvc2ng-private:2.3.0.1-latest"
    docker_client.images.list.return_value = [Mock(tags=[image])]
    assert (
        docker_utils.get_docker_image("rvc2ng", "latest", "2.3.0.1") == image
    )
    docker_client.api.pull.assert_not_called()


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


def _calibration_options(
    images: Path, calibration: str | None, frame: npt.NDArray[np.uint8]
) -> list[str]:
    if not calibration:
        return []
    images.mkdir()
    if calibration == "npy":
        np.save(images / "a.npy", frame)
    elif calibration == "raw":
        frame.tofile(images / "a.raw")
    else:
        Image.fromarray(frame[0, ::-1].transpose(1, 2, 0)).save(
            images / "a.png"
        )
    Image.new("RGB", (32, 32)).save(images / "b.png")
    return [
        "rvc2ng.quantization_mode",
        "INT8_STANDARD",
        "rvc2ng.exclude_layers",
        '["stem", "head"]',
        "calibration.path",
        str(images),
        "calibration.max_images",
        "1",
    ]


@pytest.mark.parametrize(
    ("calibration", "tune"),
    [
        (None, False),
        (None, True),
        ("png", True),
        ("npy", False),
        ("raw", False),
    ],
)
def test_native_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    calibration: str | None,
    *,
    tune: bool,
):
    precision = "int8" if calibration else "float16"
    monkeypatch.setenv("MODELCONVERTER_REVISION", "a" * 40)
    model = build_toy_conv_onnx(tmp_path / "toy.onnx")
    source_hash = hashlib.sha256(model.read_bytes()).hexdigest()
    frame = np.random.default_rng(42).integers(
        0, 256, (1, 3, 32, 32), dtype=np.uint8
    )
    expected = ort.InferenceSession(str(model)).run(
        None, {"img": frame[:, ::-1].astype(np.float32) / 255}
    )[0]

    def compiler(cmd: list[str]) -> Mock:
        if "import" in cmd:
            imported = Path(cmd[cmd.index("--net-output") + 1])
            imported.parent.mkdir()
            shutil.copy(cmd[cmd.index("--onnx-model") + 1], imported)
            actual = ort.InferenceSession(
                cmd[cmd.index("--onnx-model") + 1]
            ).run(None, {"img": frame})[0]
            np.testing.assert_allclose(
                np.asarray(actual), np.asarray(expected), atol=1e-5
            )
        elif "quantize" in cmd:
            assert cmd[cmd.index("--cust-quantize-layers") + 1] == "stem head"
            dataset = Path(cmd[cmd.index("--dataset") + 1])
            (sample,) = dataset.glob("*.npy")
            pixels = np.load(sample)
            assert pixels.dtype == np.uint8
            np.testing.assert_array_equal(pixels, frame)
        else:
            source = Path(cmd[cmd.index("--model-input") + 1])
            assert source.name == (
                "toy.int8.onnx" if precision == "int8" else "toy.onnx"
            )
            dest = Path(cmd[cmd.index("--model-output") + 1])
            dest.mkdir()
            (dest / source.with_suffix(".bin").name).write_bytes(
                _binary(
                    b"##### model_input img {1,3,32,32}  tensor(uint8)\n"
                    b"##### model_output out {1,4,32,32}  tensor(float)\n"
                )
            )
        return Mock(stdout=b"a3000conv : v2.3.0.1\n")

    monkeypatch.setattr(base_exporter, "subprocess_run", compiler)
    tuning = (
        [
            "rvc2ng.tune_execution_order",
            "true",
            "rvc2ng.max_evals",
            "42",
            "rvc2ng.seed",
            "7",
        ]
        if tune
        else []
    )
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
            *tuning,
            *_calibration_options(tmp_path / "images", calibration, frame),
        ]
    )
    assert bound.arguments["platform"] is Platform.RVC2NG
    command(*bound.args, **bound.kwargs)
    archive_path = tmp_path / "output" / "result" / "toy.rvc2ng.tar.xz"
    _check_archive(archive_path, precision, source_hash, tune=tune)

    benchmark = RVC2NGBenchmark(str(archive_path))
    packet, configure = benchmark._prepare_network(Mock())
    assert packet.getAllLayerNames() == ["img"]
    network_node = Mock()
    configure(network_node)
    network_node.setNNArchive.assert_called_once()


def _check_archive(
    archive_path: Path, precision: str, source_hash: str, *, tune: bool
) -> None:
    with tarfile.open(archive_path) as archive:
        assert set(archive.getnames()) == {
            "config.json",
            "config.yaml",
            "buildinfo.json",
            "toy.bin",
        }
        cfg = archive.extractfile("config.json")
        assert cfg is not None
        network = json.load(cfg)["model"]
        info = archive.extractfile("buildinfo.json")
        assert info is not None
        build = json.load(info)
        assert build["source_model_sha256"] == source_hash
        assert build["modelconverter_revision"] == "a" * 40
        assert build["compiler_version"] == "2.3.0.1"
        commands = build["cmd_info"]
        assert ("quantize" in commands) == (precision == "int8")
        export = commands["export"]
        if tune:
            assert export[-5:] == [
                "--tune-exec-order",
                "--max-evals",
                "42",
                "--seed",
                "7",
            ]
        else:
            assert not {
                "--tune-exec-order",
                "--max-evals",
                "--seed",
            }.intersection(export)
    assert network["metadata"]["precision"] == precision
    assert network["inputs"][0]["dtype"] == "uint8"
    assert network["inputs"][0]["preprocessing"]["dai_type"] == "BGR888p"
    assert network["outputs"][0]["dtype"] == "float16"
    assert network["outputs"][0]["shape"] == [1, 4, 32, 32]


@pytest.mark.parametrize(
    "opts",
    [
        {"quantization_mode": "INT16_STANDARD"},
        {"quantization_mode": "INT8_STANDARD", "disable_calibration": True},
        {"exclude_layers": ["stem"]},
    ],
)
def test_invalid_quantization_options(opts: dict[str, object]):
    with pytest.raises(ValueError, match="RVC2NG"):
        RVC2NGConfig.model_validate(opts)


def test_binary_benchmark_uses_native_inputs(tmp_path: Path):
    path = tmp_path / "model.bin"
    path.write_bytes(
        _binary(
            b"##### model_input image {1,3,8,8}  tensor(uint8)\n"
            b"##### model_input prior {1,4}  tensor(float)\n"
            b"##### model_output out {1,4}  tensor(float)\n"
        )
    )
    benchmark = get_benchmark(Platform.RVC2NG, str(path))
    assert isinstance(benchmark, RVC2NGBenchmark)
    data, configure = benchmark._prepare_network(Mock())
    assert {t.name: (t.dims, t.dataType) for t in data.getAllLayers()} == {
        "image": ([1, 3, 8, 8], DataType.UINT8.as_dai_dtype()),
        "prior": ([1, 4], DataType.FLOAT16.as_dai_dtype()),
    }
    network = Mock()
    configure(network)
    network.setModelPath.assert_called_once_with(path)


def test_benchmark_rejects_ir_weights(tmp_path: Path):
    path = tmp_path / "model.bin"
    path.write_bytes(b"IR weights")
    with pytest.raises(ValueError, match="native RVC2NG"):
        RVC2NGBenchmark(str(path))._prepare_network(Mock())


def test_rvc2ng_cli_defaults_to_depthai(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = tmp_path / "model.bin"
    path.write_bytes(_binary(b"no tensors"))
    dai_benchmark = Mock(return_value={"fps": 400.0, "latency": 2.5})
    monkeypatch.setattr(ng_benchmark, "benchmark_dai_model", dai_benchmark)
    command, bound, _ = cli.app.parse_args(
        [
            "benchmark",
            "rvc2ng",
            "--model-path",
            str(path),
            "--device-ip",
            "192.0.2.1",
        ]
    )
    command(*bound.args, **bound.kwargs)
    config = dai_benchmark.call_args.args[0]
    assert config["device_ip"] == "192.0.2.1"
    assert "num_images" not in config


def test_native_dmp_benchmark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "depthai", None)
    monkeypatch.setitem(sys.modules, "lz4.block", None)
    binary = _binary(b"no tensors")
    Path("net.bin").write_bytes(binary)
    Path("config.json").write_text(
        json.dumps({"model": {"metadata": {"path": "net.bin"}}}),
        encoding="utf-8",
    )
    with tarfile.open("toy.tar.xz", "w:xz") as archive:
        archive.add("config.json")
        archive.add("net.bin")

    def upload(path: Path, remote: str) -> None:
        assert path.read_bytes() == binary

    ssh = Mock()
    monkeypatch.setattr(ng_benchmark, "SSHHandler", ssh)
    handler = ssh.return_value
    handler.push.side_effect = upload
    handler.shell.return_value = (
        0,
        (
            "* run[799] 2[sec] 400.659[fps]\n"
            "* Run[1000]  2495 usec ; [FPS] 400.659 fps ; "
            "[DrambwR] 9150000 Bytes ; [DrambwW] 524160 Bytes ;"
        ),
        "",
    )
    command, bound, _ = cli.app.parse_args(
        [
            "benchmark",
            "rvc2ng",
            "--model-path",
            "toy.tar.xz",
            "--no-dai-benchmark",
            "--device-ip",
            "192.0.2.1",
            "--num-images",
            "1000",
            "--save",
            "--full",
        ]
    )
    command(*bound.args, **bound.kwargs)
    ssh.assert_called_once_with("192.0.2.1")
    handler.push.assert_called_once()
    remote = handler.push.call_args.args[1]
    handler.shell.assert_any_call(
        f"inference_single_session {remote} -n 1001 -p 0", check=False
    )
    with Path("toy.tar_benchmark_results.csv").open(encoding="utf-8") as file:
        [row] = csv.DictReader(file)
    assert row == {
        "dai_benchmark": "false",
        "device_ip": "192.0.2.1",
        "num_images": "1000",
        "latency": "2.495",
        "fps": "400.659",
        "dram_read_bytes": "9150000",
        "dram_write_bytes": "524160",
    }


def test_dmp_failure_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = tmp_path / "model.bin"
    path.write_bytes(_binary(b"no tensors"))
    ssh = Mock()
    monkeypatch.setattr(ng_benchmark, "SSHHandler", ssh)
    handler = ssh.return_value
    handler.shell.return_value = (1, "", "inference_single_session: not found")
    benchmark = RVC2NGBenchmark(str(path))
    with pytest.raises(
        RuntimeError, match="inference_single_session: not found"
    ):
        benchmark.run(dai_benchmark=False, device_ip="192.0.2.1")
    assert handler.push.call_args.args[0] == path
    assert handler.shell.call_args.args[0].startswith("rm -f ")


def test_dmp_requires_device_and_positive_count(tmp_path: Path):
    path = tmp_path / "model.bin"
    path.write_bytes(_binary(b"no tensors"))
    benchmark = RVC2NGBenchmark(str(path))
    assert benchmark.default_configuration["dai_benchmark"] is True
    with pytest.raises(ValueError, match="--device-ip"):
        benchmark.run(dai_benchmark=False)
    with pytest.raises(ValueError, match="--num-images"):
        benchmark.run(dai_benchmark=False, device_ip="192.0.2.1", num_images=0)


def test_node_latency_excludes_queue_waits():
    state = Mock()
    state.mainLoopTiming.durationStats.averageMicrosRecent = 33000
    state.inputsGetTiming.durationStats.averageMicrosRecent = 30000
    state.outputsSendTiming.durationStats.averageMicrosRecent = 50
    assert _node_latency(state) == 2.95
    state.mainLoopTiming.durationStats.averageMicrosRecent = 0
    state.inputsGetTiming.durationStats.averageMicrosRecent = 0
    state.outputsSendTiming.durationStats.averageMicrosRecent = 0
    assert _node_latency(state) is None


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


def test_stereo_calibration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    shape = [1, 3, 4, 4]
    model = build_onnx(
        tmp_path / "stereo.onnx",
        [(name, shape, TensorProto.UINT8) for name in ("left", "right")],
        [(name, shape, TensorProto.UINT8) for name in ("a", "b")],
    )
    for side, offset in [("left", 0), ("right", 10)]:
        (tmp_path / side).mkdir()
        for i in [2, 1]:
            np.save(
                tmp_path / side / f"{i}.npy",
                np.full(shape, offset + i, np.uint8),
            )
    cfg = Config.get_config(
        None,
        {
            "input_model": str(model),
            "inputs": [
                {"name": name, "calibration": {"path": str(tmp_path / name)}}
                for name in ("right", "left")
            ],
            "rvc2ng.quantization_mode": "INT8_STANDARD",
            "rvc2ng.exclude_layers": ["stem"],
            "onnx_simplification": False,
        },
    )
    exporter = RVC2NGExporter(
        next(iter(cfg.stages.values())), tmp_path / "out"
    )
    imported = onnx.load(model)
    imported.opset_import[0].version = 21

    def quantize(cmd: list[str]) -> Mock:
        assert cmd[cmd.index("--cust-quantize-layers") + 1].split() == [
            "stem",
            CALIBRATION_SPLIT,
        ]
        source = Path(cmd[cmd.index("--model-input") + 1])
        session = ort.InferenceSession(str(source))
        (packed,) = session.get_inputs()
        dataset = Path(cmd[cmd.index("--dataset") + 1])
        for i in range(2):
            sample = np.load(dataset / f"{i}.npy")
            left, right = session.run(None, {packed.name: sample})
            np.testing.assert_array_equal(left, i + 1)
            np.testing.assert_array_equal(right, i + 11)
        shutil.copy(source, source.with_suffix(".int8.onnx"))
        return Mock()

    monkeypatch.setattr(base_exporter, "subprocess_run", quantize)
    result = onnx.load(exporter._quantize(model, imported))
    assert [t.name for t in result.graph.input] == ["left", "right"]
    assert all(n.op_type != "Split" for n in result.graph.node)

    (tmp_path / "right" / "2.npy").unlink()
    with pytest.raises(ModelconverterException, match="same number"):
        list(exporter._calibration_samples())


def test_incompatible_calibration_inputs(tmp_path: Path):
    model = build_onnx(
        tmp_path / "mixed.onnx",
        [
            ("rgb", [1, 3, 8, 8], TensorProto.UINT8),
            ("gray", [1, 1, 8, 8], TensorProto.UINT8),
        ],
        [("out", [1, 3, 8, 8], TensorProto.UINT8)],
    )
    with pytest.raises(ModelconverterException, match="matching shapes"):
        pack_inputs(onnx.load(model).graph, ["rgb", "gray"])


@pytest.mark.parametrize(
    ("width", "end", "fold"), [(1, -3, True), (2, -5, False), (1, -2, False)]
)
def test_reverse_concat(width: int, end: int, *, fold: bool):
    inputs = [
        helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, width])
        for name in ("a", "b")
    ]
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, None])
    params = {"start": -1, "end": end, "axis": 1, "step": -1}
    graph = helper.make_graph(
        [
            helper.make_node("Concat", ["a", "b"], ["joined"], axis=1),
            helper.make_node("Slice", ["joined", *params], ["out"]),
        ],
        "reverse",
        inputs,
        [out],
        initializer=[
            helper.make_tensor(k, TensorProto.INT64, [1], [v])
            for k, v in params.items()
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=9
    )
    values = {
        t.name: np.full((1, width), i, np.float32)
        for i, t in enumerate(inputs)
    }
    expected = ort.InferenceSession(model.SerializeToString()).run(
        None, values
    )
    assert fold_reverse_slices(model.graph) is fold
    actual = ort.InferenceSession(model.SerializeToString()).run(None, values)
    np.testing.assert_array_equal(actual, expected)

"""Validate RVC2NG NNArchives with the compiler and emulator."""

import tarfile
from pathlib import Path

import numpy as np
import onnx
import pytest
from luxonis_ml.nn_archive.model import Model as NNArchiveModel
from onnx import TensorProto, helper

from modelconverter.__main__ import convert
from modelconverter.cli.utils import get_configs
from modelconverter.platforms.getters import get_inferer
from modelconverter.utils.constants import OUTPUTS_DIR
from modelconverter.utils.metadata import get_metadata
from modelconverter.utils.types import Platform, is_rvc2ng_model
from tests.helpers.archive_factory import read_archive_config
from tests.helpers.conversion import write_config
from tests.helpers.data import TEST_IMAGE
from tests.helpers.onnx_factory import build_toy_conv_onnx
from tests.helpers.onnx_reference import ONNXReferenceInferer
from tests.helpers.precision import (
    RecordProperty,
    check_relative_error,
    cosine_similarity,
)

pytestmark = pytest.mark.rvc2ng
PLATFORM = Platform.RVC2NG


@pytest.mark.parametrize(
    ("precision", "limit"), [("FP16", 0.01), ("INT8", 0.05)]
)
def test_stereo_tensors(
    tmp_path: Path,
    precision: str,
    limit: float,
    record_property: RecordProperty,
):
    """Both raw inputs must reach the emulator in the correct order."""
    path = build_toy_conv_onnx(tmp_path / "stereo.onnx")
    model = onnx.load(path)
    graph = model.graph
    graph.input[0].name = "left"
    graph.input.append(
        helper.make_tensor_value_info(
            "right", TensorProto.FLOAT, [1, 3, 32, 32]
        )
    )
    graph.node.insert(0, helper.make_node("Sub", ["left", "right"], ["img"]))
    onnx.save(model, path)

    rng = np.random.default_rng(42)
    inputs = []
    samples = {}
    for name in ("left", "right"):
        calib = tmp_path / name
        calib.mkdir()
        for i in range(8):
            np.save(
                calib / f"{i}.npy",
                rng.random((1, 3, 32, 32), dtype=np.float32),
            )
        inputs.append(
            {
                "name": name,
                "encoding": "NONE",
                "calibration": {"path": str(calib)},
            }
        )
        samples[name] = tmp_path / f"{name}.npy"
        np.save(samples[name], rng.random((3, 32, 32), dtype=np.float32))

    config = write_config(
        tmp_path,
        "stereo",
        {
            "input_model": str(path),
            "inputs": inputs,
            "rvc2ng": {"quantization_mode": f"{precision}_STANDARD"},
        },
    )
    name = f"_stereo-rvc2ng-{precision}"
    convert(PLATFORM, path=str(config), output_dir=name, to="nn_archive")
    (archive,) = (OUTPUTS_DIR / name).glob("*.tar.xz")
    network = read_archive_config(archive).model
    assert [i.name for i in network.inputs] == ["left", "right"]
    assert all(i.input_type.value == "raw" for i in network.inputs)
    binary = OUTPUTS_DIR / name / network.metadata.path
    cfg, _, _ = get_configs(PLATFORM, str(config), [])
    stage = next(iter(cfg.stages.values()))
    expected = ONNXReferenceInferer.from_stage(stage).infer(samples)
    actual = get_inferer(
        PLATFORM, str(binary), tmp_path, tmp_path / "infer", stage
    ).infer(samples)
    check_relative_error(
        record_property, precision, expected["out"], actual["out"], limit
    )


@pytest.mark.parametrize(
    ("name", "instance_id"),
    [
        ("classification", "aimi_GwzRH3oQdoz25WQXZiz21k"),
        ("detection", "aimi_LCEFX2rJSsMhEjsyeMEcWn"),
        ("pose", "aimi_Pck5QJeZkssPJQ2vTXDSgd"),
        ("segmentation", "aimi_PNRGsvZYzbXdX7ioaPkzA5"),
    ],
)
def test_public_archive(
    name: str,
    instance_id: str,
    tmp_path: Path,
    record_property: RecordProperty,
):
    """Check parser metadata and tensor bindings against the packaged binary."""
    import depthai as dai
    from hubai_sdk import HubAIClient

    source = HubAIClient().instances.download_instance(
        instance_id, str(tmp_path / "models")
    )
    original = read_archive_config(source).model
    output = f"_rvc2ng-{name}"
    convert(PLATFORM, path=str(source), output_dir=output, to="nn_archive")
    (archive,) = (OUTPUTS_DIR / output).glob("*.tar.xz")
    model = read_archive_config(archive).model
    assert (
        dai.NNArchive(archive).getConfig().model.metadata.path
        == model.metadata.path
    )
    assert original.heads
    assert model.heads
    with tarfile.open(archive) as tar:
        binary = _read_binary(tar, model.metadata.path, tmp_path / "model.bin")
        if name == "segmentation":
            assert original.heads[0].metadata.postprocessor_path
            path = model.heads[0].metadata.postprocessor_path
            assert path
            assert path != model.metadata.path
            _read_binary(tar, path, tmp_path / "post.bin")
            original.heads[0].metadata.postprocessor_path = path
    assert model.heads == original.heads
    _check_tensor_bindings(model, binary)
    if name == "classification":
        cfg, _, _ = get_configs(PLATFORM, str(source), [])
        stage = next(iter(cfg.stages.values()))
        reference = ONNXReferenceInferer.from_stage(stage).infer(TEST_IMAGE)
        inferer = get_inferer(
            PLATFORM, str(binary), TEST_IMAGE.parent, tmp_path / "infer", stage
        )
        actual = inferer.infer({stage.inputs[0].name: TEST_IMAGE})
        (key,) = reference
        cosine = cosine_similarity(reference[key], actual[key])
        record_property("classification cosine", round(cosine, 5))
        assert cosine >= 0.99
        assert np.argmax(reference[key]) == np.argmax(actual[key])


def _check_tensor_bindings(model: NNArchiveModel, binary: Path) -> None:
    metadata = get_metadata(binary)
    for tensors, shapes, dtypes in (
        (model.inputs, metadata.input_shapes, metadata.input_dtypes),
        (model.outputs, metadata.output_shapes, metadata.output_dtypes),
    ):
        assert [tensor.name for tensor in tensors] == list(shapes)
        for tensor in tensors:
            assert tensor.shape == shapes[tensor.name]
            assert tensor.dtype.value == dtypes[tensor.name].value
            assert tensor.layout
            assert len(tensor.layout) == len(shapes[tensor.name])


def _read_binary(archive: tarfile.TarFile, name: str, dest: Path) -> Path:
    assert name.endswith(".bin")
    member = archive.extractfile(name)
    assert member is not None
    dest.write_bytes(member.read())
    assert is_rvc2ng_model(dest)
    return dest

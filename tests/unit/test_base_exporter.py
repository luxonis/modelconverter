"""Host-side tests for what ``Exporter`` lays out beside the model.

The conversion itself needs the vendor tools, but the constructor's
bookkeeping -- the copies it makes into the output and intermediate
directories -- is plain filesystem work and is what a user is left with
afterwards.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from luxonis_ml.typing import Params
from typing_extensions import override

from modelconverter.platforms.base_exporter import Exporter
from modelconverter.utils import ModelconverterException
from modelconverter.utils.config import (
    Config,
    ImageCalibrationConfig,
    InputConfig,
    SingleStageConfig,
)
from modelconverter.utils.types import InputFileType, Platform
from tests.helpers.onnx_factory import multi_file_external_onnx


class StubExporter(Exporter):
    """``Exporter`` with only its abstract vendor half stubbed out."""

    platform = Platform.RVC2

    @override
    def exporter_buildinfo(self) -> Params:
        """Return empty build info."""
        return {}

    @override
    def export(self) -> Path:
        """Return the input model unchanged."""
        return self._input_model


@pytest.fixture
def stage_config(work_dir: Path) -> tuple[SingleStageConfig, list[Path]]:
    model = work_dir / "model.onnx"
    external_data = multi_file_external_onnx(model)
    assert len(external_data) > 1
    config = Config.get_config(
        None,
        {
            "input_model": str(model),
            "shape": [1, 3, 8, 8],
            "onnx_simplification": False,
        },
    )
    return next(iter(config.stages.values())), external_data


def test_every_external_data_file_travels_with_the_model(
    work_dir: Path, stage_config: tuple[SingleStageConfig, list[Path]]
):
    """A model saved with ``all_tensors_to_one_file=False`` keeps one
    companion file per tensor.

    Copying only the first leaves the ``.onnx`` in the output directory
    referencing weights that are not there, so the user cannot load what
    the conversion handed them.
    """
    config, external_data = stage_config

    exporter = StubExporter(config=config, output_dir=work_dir / "output")

    for data in external_data:
        assert (exporter.output_dir / data.name).read_bytes() == (
            data.read_bytes()
        )
        assert (
            exporter.intermediate_outputs_dir / data.name
        ).read_bytes() == data.read_bytes()


def test_run_moves_the_export_and_records_the_buildinfo(
    work_dir: Path, stage_config: tuple[SingleStageConfig, list[Path]]
):
    """`run` is the half of the exporter that is not vendor-specific.

    It calls both abstract methods, renames what `export` produced to
    the original model name, and leaves the buildinfo beside it.
    """
    config, external_data = stage_config

    exporter = StubExporter(config=config, output_dir=work_dir / "output")
    output = exporter.run()

    assert output.is_file()
    assert output.parent == exporter.output_dir
    buildinfo = exporter.output_dir / "buildinfo.json"
    assert buildinfo.is_file()
    info = json.loads(buildinfo.read_text())
    assert "modelconverter_version" in info
    assert (
        info["source_model_sha256"]
        == hashlib.sha256(config.input_model.read_bytes()).hexdigest()
    )
    assert info["external_data_sha256"] == {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in external_data
    }


def test_ir_buildinfo_includes_original_xml_and_weights(tmp_path: Path):
    xml = tmp_path / "my model.xml"
    weights = xml.with_suffix(".bin")
    xml.write_text("<net/>")
    weights.write_bytes(b"weights")
    config = SingleStageConfig.model_construct(
        input_model=xml,
        input_bin=weights,
        input_file_type=InputFileType.IR,
        inputs=[],
        outputs=[],
    )
    exporter = StubExporter(config, tmp_path / "output")
    exporter.run()

    info = json.loads((exporter.output_dir / "buildinfo.json").read_bytes())
    assert (
        info["source_model_sha256"]
        == hashlib.sha256(xml.read_bytes()).hexdigest()
    )
    assert info["external_data_sha256"] == {
        weights.name: hashlib.sha256(weights.read_bytes()).hexdigest()
    }


def _image_input(**data: object) -> InputConfig:
    """An NCHW image input with three channels."""
    return InputConfig.model_validate(
        {"name": "input0", "shape": [1, 3, 2, 2], "layout": "NCHW", **data}
    )


def test_invalid_requested_preprocessing_stops_the_export():
    exporter = object.__new__(StubExporter)
    exporter._inputs = {
        "input0": _image_input(encoding={"from": "NONE", "to": "RGB"})
    }

    with pytest.raises(ModelconverterException, match="RGB/BGR color"):
        exporter._validate_requested_preprocessing()


def test_user_tensor_is_not_read_as_managed_calibration(tmp_path: Path):
    path = tmp_path / "sample.npy"
    np.save(path, np.zeros((1, 3, 2, 2), dtype=np.float32))
    calibration = ImageCalibrationConfig(path=tmp_path)

    with pytest.raises(ValueError, match="read_user_calibration_tensor"):
        Exporter.read_calibration_file(_image_input(), calibration, path)


def test_generated_array_must_match_its_generation_layout(tmp_path: Path):
    path = tmp_path / "0.npy"
    np.save(path, np.zeros((3, 2, 2), dtype=np.float32))
    calibration = ImageCalibrationConfig(path=tmp_path)
    calibration._generated_from_random = True
    calibration._generated_layout = "NCHW"

    with pytest.raises(ModelconverterException, match="generation-time"):
        Exporter.read_calibration_file(_image_input(), calibration, path)

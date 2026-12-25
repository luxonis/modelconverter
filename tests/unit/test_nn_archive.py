"""Host-side unit tests for ``modelconverter.utils.nn_archive``.

No network, cloud, Docker or vendor tooling: the dummy ONNX models and NN-archive
``config.json`` files are built on the fly, and absolute paths make
``resolve_path`` short-circuit on ``Path.exists()`` so nothing is downloaded.
"""

import json
import os
import shutil
import tarfile
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from typing import Literal, cast

import pytest
from luxonis_ml.nn_archive.config import Config as NNArchiveConfig
from luxonis_ml.nn_archive.config_building_blocks import (
    Head,
    HeadMetadata,
    InputType,
    PreprocessingBlock,
)
from luxonis_ml.typing import Params, ParamValue, PathType
from onnx import TensorProto

from modelconverter.cli.utils import extract_preprocessing, get_configs
from modelconverter.utils import input_staging, nn_archive
from modelconverter.utils.config import (
    Config,
    InputConfig,
    OutputConfig,
    QuantizationOverrides,
    RandomCalibrationConfig,
    RVC2Config,
    RVC3Config,
    RVC4Config,
)
from modelconverter.utils.constants import MISC_DIR, OUTPUTS_DIR
from modelconverter.utils.metadata import get_metadata
from modelconverter.utils.nn_archive import (
    _apply_archive_resize_modes,
    _archive_files,
    _default_archive_preprocessing,
    _get_io_dtype,
    _match_tensor_names,
    _replace_names,
    _set_resize_mode,
    archive_from_model,
    default_archive_input_type,
    generate_archive,
    get_archive_input,
    make_dai_type,
    modelconverter_config_to_nn,
    process_nn_archive,
)
from modelconverter.utils.types import (
    DataType,
    Encoding,
    Platform,
    QuantizationMode,
    ResizeMethod,
)
from tests.helpers.archive_factory import (
    default_archive_config,
    pack_archive,
    write_json,
)
from tests.helpers.onnx_factory import (
    build_onnx,
    grayscale_onnx,
    single_io_onnx,
    standard_dummy_onnx,
)


def _input_config(**data: ParamValue) -> InputConfig:
    """Validate raw user configuration through Pydantic's public API."""
    return InputConfig.model_validate(data)


@pytest.mark.parametrize(
    ("is_raw_input", "expected"), [(True, "raw"), (False, "image")]
)
def test_default_archive_input_type(
    *, is_raw_input: bool, expected: Literal["raw", "image"]
):
    assert default_archive_input_type(is_raw_input=is_raw_input) == expected


def _single_input_archive_config(
    preprocessing: Mapping[str, ParamValue],
    *,
    shape: list[int] | None = None,
    layout: str = "NCHW",
    input_type: str = "image",
    dtype: str = "float32",
    model_name: str = "model.onnx",
) -> Params:
    """Build a one-input / one-output NN-archive ``config.json`` dict.

    The single input's ``preprocessing`` block is fully controllable.

    Returns:
        The config dict, with the input ``input0`` and the output
        ``output0``.
    """
    return {
        "config_version": "1.0",
        "model": {
            "metadata": {
                "name": "dummy_model",
                "path": model_name,
                "precision": "float32",
            },
            "inputs": [
                {
                    "name": "input0",
                    "dtype": dtype,
                    "input_type": input_type,
                    "shape": shape or [1, 3, 64, 64],
                    "layout": layout,
                    "preprocessing": preprocessing,
                }
            ],
            "outputs": [
                {"name": "output0", "dtype": "float32", "shape": [1, 10]}
            ],
            "heads": [],
        },
    }


def _pack_single_input(
    work_dir: Path,
    preprocessing: Mapping[str, ParamValue],
    *,
    grayscale: bool = False,
    input_type: str = "image",
    shape: list[int] | None = None,
    layout: str = "NCHW",
) -> Path:
    """Build a matching dummy ONNX + single-input archive.

    Returns:
        The path of ``model.tar`` in ``work_dir``.
    """
    model_path = work_dir / "model.onnx"
    if grayscale:
        grayscale_onnx(model_path)
        shape = [1, 1, 64, 64]
    else:
        single_io_onnx(model_path, shape=shape)
    config = _single_input_archive_config(
        preprocessing,
        shape=shape,
        layout=layout,
        input_type=input_type,
    )
    return pack_archive(work_dir / "model.tar", model_path, config)


def _stage_input(config: Config) -> InputConfig:
    return next(iter(config.stages.values())).inputs[0]


def test_process_plain_tar(work_dir: Path):
    onnx = standard_dummy_onnx(work_dir / "dummy_model.onnx")
    tar = pack_archive(
        work_dir / "dummy_model.tar", onnx, default_archive_config()
    )
    config, archive_cfg, main_stage = process_nn_archive(
        Platform.RVC4, tar, None
    )
    assert isinstance(config, Config)
    assert isinstance(archive_cfg, NNArchiveConfig)
    assert main_stage in config.stages
    extracted = config.stages[main_stage].input_model.parent
    assert (extracted / "config.json").exists()


@pytest.mark.parametrize(
    ("overrides", "name"),
    [
        (None, None),
        ({"name": None}, None),
        (["name", "None"], None),
        (["name", "custom"], "custom"),
        (["name", "default_stage"], "default_stage"),
        (
            [
                "name",
                "custom.v1",
                "stages.dummy_model.calibration.max_images",
                "16",
            ],
            "custom.v1",
        ),
    ],
    ids=[
        "omitted",
        "null",
        "cli-null",
        "custom",
        "literal-default-stage",
        "dotted-package-stage-override",
    ],
)
@pytest.mark.parametrize("packed", [False, True], ids=["directory", "tar-xz"])
def test_archive_name_override_preserves_main_stage_lookup(
    work_dir: Path,
    overrides: Params | list[str] | None,
    name: str | None,
    *,
    packed: bool,
):
    onnx = standard_dummy_onnx(work_dir / "dummy_model.onnx")
    archive = pack_archive(
        work_dir / "bundle.v1.tar.xz",
        onnx,
        default_archive_config(),
        mode="w:xz",
    )
    config, archive_cfg, main_stage = get_configs(
        Platform.RVC4,
        str(archive if packed else work_dir),
        overrides,
    )
    expected_name = (
        name
        if name is not None
        else ("bundle.v1" if packed else work_dir.name)
    )
    assert config.name == expected_name
    assert main_stage == "dummy_model"
    assert set(config.stages) == {"dummy_model"}
    # Explicit selection used by `infer --stage` keeps the archive identity.
    assert config.get_stage_config("dummy_model") is config.stages[main_stage]
    if name == "custom.v1":
        for inp in config.stages[main_stage].inputs:
            assert isinstance(inp.calibration, RandomCalibrationConfig)
            assert inp.calibration.max_images == 16

    # Exercise the downstream lookup that previously raised KeyError.
    nn = _config_to_nn(
        config, onnx, orig=archive_cfg, main_stage="dummy_model"
    )
    assert nn.model.metadata.name == "out"
    assert [output.name for output in nn.model.outputs] == [
        "output0",
        "output1",
    ]


@pytest.mark.parametrize("explicit_stage", [False, True])
def test_single_stage_archive_field_overrides(
    work_dir: Path, *, explicit_stage: bool
):
    tar = _pack_single_input(
        work_dir, {"mean": [10, 20, 30], "scale": [2, 3, 4]}
    )
    prefix = "stages.dummy_model." if explicit_stage else ""
    config, archive_cfg, main_stage = get_configs(
        Platform.RVC4,
        str(tar),
        [
            "name",
            "custom.v1",
            "rich_logging",
            "False",
            f"{prefix}inputs.0.mean_values",
            "[1, 2, 3]",
            f"{prefix}inputs.0.scale_values",
            "[4, 5, 6]",
            f"{prefix}outputs.0.layout",
            "NC",
            f"{prefix}calibration.max_images",
            "16",
        ],
    )
    assert config.name == "custom.v1"
    assert config.rich_logging is False
    assert main_stage == "dummy_model"
    assert set(config.stages) == {main_stage}
    stage = config.stages[main_stage]
    inp = stage.inputs[0]
    assert inp.name == "input0"
    assert inp.mean_values == [1, 2, 3]
    assert inp.scale_values == [4, 5, 6]
    assert isinstance(inp.calibration, RandomCalibrationConfig)
    assert inp.calibration.max_images == 16
    assert stage.outputs[0].layout == "NC"
    assert archive_cfg is not None
    assert archive_cfg.model.inputs[0].preprocessing.mean == [10, 20, 30]


@pytest.mark.parametrize(
    ("filename", "mode", "expected_name"),
    [
        ("bundle.v1.tar", "w", "bundle.v1"),
        ("bundle.v1.tar.xz", "w:xz", "bundle.v1"),
        ("bundle.v1.tar.gz", "w:gz", "bundle.v1"),
        ("bundle.v1.tar.bz2", "w:bz2", "bundle.v1"),
        ("bundle.v1.tgz", "w:gz", "bundle.v1"),
        ("bundle.v1.txz", "w:xz", "bundle.v1"),
        ("bundle.v1.tbz2", "w:bz2", "bundle.v1"),
        ("Bundle.v1.TAR.XZ", "w:xz", "Bundle.v1"),
        ("Bundle.v1.TGZ", "w:gz", "Bundle.v1"),
        ("bundle.v1.onnx.tar.xz", "w:xz", "bundle.v1"),
        ("Bundle.v1.ONNX.TXZ", "w:xz", "Bundle.v1"),
        ("bundle.v1.tflite.tar.gz", "w:gz", "bundle.v1"),
        ("bundle.v1.rvc4.tar.xz", "w:xz", "bundle.v1.rvc4"),
        ("bundle.v1", "w", "bundle.v1"),
    ],
)
def test_archive_package_suffixes(
    work_dir: Path,
    filename: str,
    mode: Literal["w", "w:xz", "w:gz", "w:bz2"],
    expected_name: str,
):
    onnx = standard_dummy_onnx(work_dir / "dummy_model.onnx")
    archive = pack_archive(
        work_dir / filename, onnx, default_archive_config(), mode=mode
    )
    config, _, main_stage = get_configs(Platform.RVC4, str(archive))
    assert config.name == expected_name
    assert main_stage == "dummy_model"


@pytest.mark.parametrize("name", [None, "custom.ONNX.TAR.XZ"])
@pytest.mark.parametrize("packed", [False, True])
def test_archive_suffix_normalization_respects_name_source(
    work_dir: Path, name: str | None, *, packed: bool
):
    directory = work_dir / "bundle.onnx"
    directory.mkdir()
    onnx = standard_dummy_onnx(directory / "dummy_model.onnx")
    archive = pack_archive(
        directory / "bundle.onnx.tar.xz",
        onnx,
        default_archive_config(),
        mode="w:xz",
    )
    config, _, _ = get_configs(
        Platform.RVC4,
        str(archive if packed else directory),
        {"name": name},
    )
    assert config.name == (
        name if name is not None else "bundle" if packed else "bundle.onnx"
    )


def test_process_tar_xz(work_dir: Path):
    onnx = standard_dummy_onnx(work_dir / "dummy_model.onnx")
    tar = pack_archive(
        work_dir / "dummy_model.tar.xz",
        onnx,
        default_archive_config(),
        mode="w:xz",
    )
    config, archive_cfg, main_stage = process_nn_archive(
        Platform.RVC4, tar, None
    )
    assert archive_cfg is not None
    extracted = config.stages[main_stage].input_model.parent
    assert (extracted / "config.json").exists()


def test_process_already_extracted_directory(work_dir: Path):
    model_dir = work_dir / "unpacked"
    model_dir.mkdir()
    standard_dummy_onnx(model_dir / "dummy_model.onnx")
    write_json(default_archive_config(), model_dir / "config.json")
    _, archive_cfg, _ = process_nn_archive(Platform.RVC4, model_dir, None)
    assert archive_cfg is not None


def test_unsafe_members_are_skipped(work_dir: Path):
    onnx = standard_dummy_onnx(work_dir / "dummy_model.onnx")
    evil = work_dir / "evil.txt"
    evil.write_text("pwned")
    absolute = work_dir / "abs.txt"
    absolute.write_text("pwned")
    tar = pack_archive(
        work_dir / "dummy_model.tar",
        onnx,
        default_archive_config(),
        extra_files={"../evil.txt": evil, "/abs.txt": absolute},
    )
    config, archive_cfg, main_stage = process_nn_archive(
        Platform.RVC4, tar, None
    )
    assert archive_cfg is not None
    untar = config.stages[main_stage].input_model.parent
    # Traversal members are dropped, safe ones extracted.
    assert not (untar.parent / "evil.txt").exists()
    assert (untar / "config.json").exists()


def test_missing_config_raises(work_dir: Path):
    model_dir = work_dir / "no_config"
    model_dir.mkdir()
    standard_dummy_onnx(model_dir / "dummy_model.onnx")
    with pytest.raises(RuntimeError, match="config not found"):
        process_nn_archive(Platform.RVC4, model_dir, None)


def test_unknown_path_type_raises(work_dir: Path):
    bogus = work_dir / "not_an_archive.txt"
    bogus.write_text("definitely not a tar")
    with pytest.raises(RuntimeError, match="Unknown NN Archive path"):
        process_nn_archive(Platform.RVC4, bogus, None)


ENCODINGS = {
    "activation_encodings": {
        "input0": [{"bitwidth": 8, "scale": 0.1, "offset": 0}]
    },
    "param_encodings": {},
}


def _pack_encoding_archive(
    work_dir: Path, extra_files: dict[str, PathType] | None = None
) -> Path:
    return pack_archive(
        work_dir / "model.tar",
        standard_dummy_onnx(work_dir / "dummy_model.onnx"),
        default_archive_config(),
        extra_files=extra_files,
    )


@pytest.mark.parametrize(
    ("filenames", "expected_source"),
    [
        (("encodings.json",), "root"),
        (("dummy_model.encodings",), "sidecar"),
        (("encodings.json", "dummy_model.encodings"), "root"),
    ],
)
def test_custom_encodings_used_for_rvc4(
    work_dir: Path, filenames: tuple[str, ...], expected_source: str
):
    sources = {
        "root": ENCODINGS,
        "sidecar": {"activation_encodings": {}, "param_encodings": {}},
    }
    extra_files: dict[str, PathType] = {
        filename: write_json(
            sources["root" if filename == "encodings.json" else "sidecar"],
            work_dir / f"source-{index}.json",
        )
        for index, filename in enumerate(filenames)
    }
    tar = _pack_encoding_archive(work_dir, extra_files)
    config, _, main_stage = process_nn_archive(Platform.RVC4, tar, None)
    encodings = config.stages[main_stage].rvc4.encodings
    assert isinstance(encodings, QuantizationOverrides)
    assert encodings.load_payload() == sources[expected_source]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("rvc4.encodings", ENCODINGS),
        ("rvc4", {"encodings": ENCODINGS}),
        ("stages.dummy_model.rvc4.encodings", ENCODINGS),
        ("rvc4.encodings", None),
        (
            "rvc4.snpe_onnx_to_dlc_args",
            ["--quantization_overrides", "user.encodings"],
        ),
        (
            "stages.dummy_model.rvc4.snpe_onnx_to_dlc_args",
            ["--quantization_overrides=user.encodings"],
        ),
    ],
)
def test_explicit_encodings_override_skips_invalid_archive_file(
    work_dir: Path, key: str, value: ParamValue
):
    archive_encodings = work_dir / "encodings.json"
    archive_encodings.write_text("invalid JSON")
    tar = _pack_encoding_archive(
        work_dir,
        {
            "encodings.json": archive_encodings,
            "dummy_model.encodings": archive_encodings,
        },
    )
    user_file = write_json(ENCODINGS, work_dir / "user.encodings")

    config, _, main_stage = process_nn_archive(
        Platform.RVC4, tar, {key: value}
    )
    encodings = config.stages[main_stage].rvc4.encodings
    assert config.stages[main_stage].rvc4.snpe_onnx_to_dlc_args == []
    if value is None:
        assert encodings is None
    else:
        assert isinstance(encodings, QuantizationOverrides)
        assert encodings.load_payload() == ENCODINGS
        assert encodings.source_path == (
            user_file.relative_to(work_dir) if key.endswith("_args") else None
        )


@pytest.mark.parametrize("new_sidecar", [False, True])
def test_same_named_archives_do_not_reuse_encodings(
    work_dir: Path, *, new_sidecar: bool, monkeypatch: pytest.MonkeyPatch
):
    old_encodings = write_json(ENCODINGS, work_dir / "old.json")
    tar = _pack_encoding_archive(
        work_dir,
        {
            "encodings.json": old_encodings,
            "dummy_model.encodings": old_encodings,
        },
    )
    first_config, _, first_stage = process_nn_archive(Platform.RVC4, tar, None)
    first_extracted = first_config.stages[first_stage].input_model.parent

    new_payload = {"activation_encodings": {}, "param_encodings": {}}
    new_encodings = write_json(new_payload, work_dir / "new.json")
    _pack_encoding_archive(
        work_dir,
        {"dummy_model.encodings": new_encodings} if new_sidecar else {},
    )
    config, _, main_stage = process_nn_archive(Platform.RVC4, tar, None)

    extracted = config.stages[main_stage].input_model.parent
    assert extracted.parent == MISC_DIR
    assert extracted.name.startswith("model-")
    assert extracted != first_extracted
    assert (
        first_extracted / "encodings.json"
    ).read_bytes() == old_encodings.read_bytes()

    # An unchanged archive reuses its completed extraction and cached digest.
    os.utime(extracted, (1, 1))
    monkeypatch.setattr(
        input_staging,
        "_hash_file",
        lambda _: pytest.fail("Rehashed archive"),
    )
    monkeypatch.setattr(
        nn_archive,
        "_safe_members",
        lambda _: pytest.fail("Re-extracted archive"),
    )
    config, _, main_stage = process_nn_archive(Platform.RVC4, tar, None)
    assert config.stages[main_stage].input_model.parent == extracted
    assert extracted.stat().st_mtime > 1
    assert not (extracted / "encodings.json").exists()
    assert set(MISC_DIR.iterdir()) == {first_extracted, extracted}
    encodings = config.stages[main_stage].rvc4.encodings
    if new_sidecar:
        assert isinstance(encodings, QuantizationOverrides)
        assert encodings.load_payload() == new_payload
    else:
        assert encodings is None


def test_concurrent_archive_extractions_publish_one_complete_directory(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    tar = _pack_encoding_archive(work_dir)
    onnx = work_dir / "dummy_model.onnx"
    expected_model = onnx.read_bytes()
    barrier = Barrier(2, timeout=10)
    publish = nn_archive.publish_directory

    def publish_together(src: Path, dest: Path) -> None:
        assert not dest.exists()
        assert (src / onnx.name).read_bytes() == expected_model
        assert (src / "config.json").is_file()
        barrier.wait()
        publish(src, dest)

    monkeypatch.setattr(nn_archive, "publish_directory", publish_together)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(nn_archive._unpack_archive, [tar, tar])

    assert first == second
    assert (first / onnx.name).read_bytes() == expected_model
    assert set(MISC_DIR.iterdir()) == {first}


def test_failed_archive_extraction_is_not_published(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    tar = _pack_encoding_archive(work_dir)
    onnx = work_dir / "dummy_model.onnx"
    extract = tarfile.TarFile.extract

    def fail_after_extract(
        archive: tarfile.TarFile, member: tarfile.TarInfo, path: Path
    ) -> None:
        extract(archive, member, path=path)
        raise OSError("Interrupted extraction")

    with monkeypatch.context() as patch:
        patch.setattr(tarfile.TarFile, "extract", fail_after_extract)
        with pytest.raises(OSError, match="Interrupted extraction"):
            nn_archive._unpack_archive(tar)

    assert not list(MISC_DIR.iterdir())
    extracted = nn_archive._unpack_archive(tar)
    assert (extracted / onnx.name).read_bytes() == onnx.read_bytes()
    assert (extracted / "config.json").is_file()


@pytest.mark.parametrize("stage_override", [False, True])
def test_archive_encodings_preserve_multistage_rvc4_overrides(
    work_dir: Path, *, stage_override: bool
):
    onnx = standard_dummy_onnx(work_dir / "dummy_model.onnx")
    post = single_io_onnx(work_dir / "post.onnx")
    encodings = write_json(ENCODINGS, work_dir / "dummy_model.encodings")
    tar = pack_archive(
        work_dir / "dummy_model.tar",
        onnx,
        default_archive_config(
            heads=[
                {
                    "parser": "Classification",
                    "metadata": {"postprocessor_path": "post.onnx"},
                    "outputs": ["output0"],
                }
            ]
        ),
        extra_files={"post.onnx": post, "dummy_model.encodings": encodings},
    )
    overrides: Params = {
        "rvc4.quantization_mode": "INT8_INT16_MIXED",
        "rvc4.htp_socs": ["sm8650"],
    }
    if stage_override:
        overrides["stages.dummy_model.rvc4.quantization_mode"] = "CUSTOM"

    config, _, main_stage = process_nn_archive(Platform.RVC4, tar, overrides)

    rvc4 = config.stages[main_stage].rvc4
    assert rvc4.quantization_mode.value == (
        "CUSTOM" if stage_override else "INT8_INT16_MIXED"
    )
    assert rvc4.htp_socs == ["sm8650"]
    assert isinstance(rvc4.encodings, QuantizationOverrides)
    assert rvc4.encodings.load_payload() == ENCODINGS
    assert config.stages["post"].rvc4.encodings is None


def test_encodings_ignored_for_non_rvc4(work_dir: Path):
    onnx = standard_dummy_onnx(work_dir / "dummy_model.onnx")
    enc = write_json(ENCODINGS, work_dir / "encodings.json")
    tar = pack_archive(
        work_dir / "dummy_model.tar",
        onnx,
        default_archive_config(),
        extra_files={"encodings.json": enc},
    )
    config, _, main_stage = process_nn_archive(Platform.RVC2, tar, None)
    assert main_stage in config.stages


@pytest.mark.parametrize(
    ("fp16", "normalize_io_encodings"),
    [(False, True), (False, False), (True, True)],
)
def test_archive_requires_used_encodings_except_fp16(
    tmp_path: Path,
    dummy_onnx: Path,
    *,
    fp16: bool,
    normalize_io_encodings: bool,
):
    config = _config_from_overrides(
        dummy_onnx, **{"rvc4.encodings": ENCODINGS}
    )
    main_stage = next(iter(config.stages))
    rvc4_cfg = config.stages[main_stage].rvc4
    rvc4_cfg.normalize_io_encodings = normalize_io_encodings
    if fp16:
        rvc4_cfg.quantization_mode = QuantizationMode.FP16_STD
        files = _archive_files(
            Platform.RVC4, config, main_stage, [dummy_onnx], tmp_path
        )
        assert tmp_path / "encodings.json" not in files
        return

    with pytest.raises(
        RuntimeError, match="encodings passed to SNPE are missing"
    ):
        _archive_files(
            Platform.RVC4, config, main_stage, [dummy_onnx], tmp_path
        )


# Covers the ``dai_type is not None`` decision tree.


def test_rgb_planar_conflicting_reverse_and_interleaved(work_dir: Path):
    tar = _pack_single_input(
        work_dir,
        {
            "dai_type": "RGB888p",
            "reverse_channels": False,  # conflicts with RGB
            "interleaved_to_planar": True,  # conflicts with 'p'
        },
    )
    config, *_ = process_nn_archive(Platform.RVC4, tar, None)
    inp = _stage_input(config)
    assert (inp.encoding.from_.value, inp.encoding.to.value) == (
        "RGB",
        "BGR",
    )
    assert inp.layout == "NCHW"
    assert inp.mean_values == [0, 0, 0]
    assert inp.scale_values == [1, 1, 1]


def test_bgr_interleaved_conflicting_reverse_and_interleaved(work_dir: Path):
    tar = _pack_single_input(
        work_dir,
        {
            "dai_type": "BGR888i",
            "reverse_channels": True,  # conflicts with BGR
            "interleaved_to_planar": False,  # conflicts with 'i'
        },
        shape=[1, 64, 64, 3],
        layout="NHWC",
    )
    config, *_ = process_nn_archive(Platform.RVC4, tar, None)
    inp = _stage_input(config)
    assert inp.encoding.from_.value == "BGR"
    assert inp.layout == "NHWC"


def test_gray_planar_no_conflicts(work_dir: Path):
    tar = _pack_single_input(
        work_dir,
        {"dai_type": "GRAY8p"},
        grayscale=True,
    )
    config, *_ = process_nn_archive(Platform.RVC4, tar, None)
    inp = _stage_input(config)
    assert inp.encoding.from_.value == "GRAY"
    assert inp.layout == "NCHW"
    assert inp.mean_values == [0]
    assert inp.scale_values == [1]


def test_unknown_dai_type_defaults_to_rgb(work_dir: Path):
    tar = _pack_single_input(
        work_dir,
        {"dai_type": "XYZ123"},  # neither RGB/BGR/GRAY, ends in neither i/p
    )
    config, *_ = process_nn_archive(Platform.RVC4, tar, None)
    inp = _stage_input(config)
    assert (inp.encoding.from_.value, inp.encoding.to.value) == (
        "RGB",
        "BGR",
    )
    # Layout unchanged since dai_type ends in neither 'i' nor 'p'.
    assert inp.layout == "NCHW"


# Covers the ``dai_type is None`` (legacy flags) decision tree.


def test_reverse_true_interleaved_true(work_dir: Path):
    tar = _pack_single_input(
        work_dir,
        {"reverse_channels": True, "interleaved_to_planar": True},
    )
    config, *_ = process_nn_archive(Platform.RVC4, tar, None)
    inp = _stage_input(config)
    assert inp.encoding.from_.value == "RGB"
    assert inp.layout == "NCHW"
    inp.validate_preprocessing()


def test_reverse_false_interleaved_false(work_dir: Path):
    tar = _pack_single_input(
        work_dir,
        {"reverse_channels": False, "interleaved_to_planar": False},
    )
    config, *_ = process_nn_archive(Platform.RVC4, tar, None)
    inp = _stage_input(config)
    assert inp.encoding.from_.value == "BGR"
    assert inp.layout == "NCHW"
    assert inp.mean_values == [0, 0, 0]


def test_no_flags_defaults_to_rgb(work_dir: Path):
    tar = _pack_single_input(work_dir, {})
    config, *_ = process_nn_archive(Platform.RVC4, tar, None)
    inp = _stage_input(config)
    assert (inp.encoding.from_.value, inp.encoding.to.value) == (
        "RGB",
        "BGR",
    )


@pytest.mark.parametrize(
    ("shape", "layout", "encoding"),
    [
        ([3, 64, 64], "CHW", ("RGB", "BGR")),
        ([64, 64, 3], "HWC", ("RGB", "BGR")),
        ([1, 64, 64], "CHW", ("GRAY", "GRAY")),
        ([64, 64, 1], "HWC", ("GRAY", "GRAY")),
    ],
)
def test_explicit_batchless_archive_image_preserves_image_contract(
    work_dir: Path,
    shape: list[int],
    layout: str,
    encoding: tuple[str, str],
):
    tar = _pack_single_input(
        work_dir,
        {"reverse_channels": True},
        shape=shape,
        layout=layout,
    )

    config, *_ = process_nn_archive(Platform.RVC4, tar, None)
    inp = _stage_input(config)

    assert inp.layout == layout
    assert (inp.encoding.from_.value, inp.encoding.to.value) == encoding
    assert not inp.is_raw_input
    inp.validate_preprocessing()


@pytest.mark.parametrize(
    ("interleaved_to_planar", "shape", "layout"),
    [
        (True, [1, 3, 64, 64], "NCHW"),
        (False, [1, 64, 64, 3], "NHWC"),
        (True, [1, 3, 64, 1], "NCHW"),
        (False, [1, 1, 64, 3], "NHWC"),
    ],
)
def test_legacy_interleaved_layout_mismatch_keeps_archive_layout(
    work_dir: Path,
    *,
    interleaved_to_planar: bool,
    shape: list[int],
    layout: str,
):
    tar = _pack_single_input(
        work_dir,
        {"interleaved_to_planar": interleaved_to_planar},
        shape=shape,
        layout=layout,
    )

    config, *_ = process_nn_archive(Platform.RVC4, tar, None)
    inp = _stage_input(config)

    assert inp.layout == layout
    assert (inp.encoding.from_.value, inp.encoding.to.value) == (
        "RGB",
        "BGR",
    )
    inp.validate_preprocessing()


def test_legacy_image_with_non_image_shape_uses_none_encoding(
    work_dir: Path,
):
    tar = _pack_single_input(
        work_dir,
        {},
        shape=[1, 4, 64, 64],
        layout="NCHW",
    )

    config, *_ = process_nn_archive(Platform.RVC4, tar, None)
    inp = _stage_input(config)

    assert inp.layout == "NCHW"
    assert inp.is_raw_input
    inp.validate_input_contract()


def test_grayscale_from_single_channel(work_dir: Path):
    tar = _pack_single_input(work_dir, {}, grayscale=True)
    config, *_ = process_nn_archive(Platform.RVC4, tar, None)
    inp = _stage_input(config)
    assert inp.encoding.from_.value == "GRAY"
    assert inp.mean_values == [0]
    assert inp.scale_values == [1]


def test_explicit_mean_scale_not_overwritten(work_dir: Path):
    tar = _pack_single_input(
        work_dir,
        {"mean": [10, 20, 30], "scale": [2, 3, 4]},
    )
    config, *_ = process_nn_archive(Platform.RVC4, tar, None)
    inp = _stage_input(config)
    assert inp.mean_values == [10, 20, 30]
    assert inp.scale_values == [2, 3, 4]


def test_raw_input_keeps_none_encoding(work_dir: Path):
    tar = _pack_single_input(
        work_dir,
        {
            "mean": None,
            "scale": None,
            "reverse_channels": None,
            "interleaved_to_planar": None,
            "dai_type": None,
        },
        input_type="raw",
    )
    config, archive_cfg, _ = process_nn_archive(Platform.RVC4, tar, None)
    assert archive_cfg.model.inputs[0].input_type == InputType.RAW
    inp = _stage_input(config)
    # Non-image input -> no mean/scale defaults filled.
    assert inp.mean_values is None
    assert inp.scale_values is None


@pytest.mark.parametrize(
    ("overrides", "expected_name"),
    [
        (None, "bundle.v1"),
        ({"name": None}, "bundle.v1"),
        (["name", "None"], "bundle.v1"),
        (["name", "custom"], "custom"),
        (["name", "default_stage"], "default_stage"),
    ],
)
def test_postprocessor_path_adds_stage(
    work_dir: Path, overrides: Params | list[str] | None, expected_name: str
):
    onnx = standard_dummy_onnx(work_dir / "dummy_model.onnx")
    post = single_io_onnx(work_dir / "post.onnx")
    config_dict = default_archive_config(
        heads=[
            # A head without a postprocessor_path is skipped (the loop
            # continues).
            {
                "parser": "Classification",
                "metadata": {},
                "outputs": ["output1"],
            },
            {
                "parser": "Classification",
                "metadata": {"postprocessor_path": "post.onnx"},
                "outputs": ["output0"],
            },
        ]
    )
    tar = pack_archive(
        work_dir / "bundle.v1.tar",
        onnx,
        config_dict,
        extra_files={"post.onnx": post},
    )
    config, _, main_stage = get_configs(Platform.RVC4, str(tar), overrides)
    # Two stages: the main model plus the postprocessor.
    assert config.name == expected_name
    assert set(config.stages) == {"dummy_model", "post"}
    assert main_stage == "dummy_model"


def _config_from_overrides(
    dummy_onnx: Path, **overrides: ParamValue
) -> Config:
    opts: Params = {"input_model": str(dummy_onnx)}
    opts.update(overrides)
    return Config.get_config(None, opts)


def _config_to_nn(
    config: Config,
    dummy_onnx: Path,
    *,
    orig: NNArchiveConfig | None = None,
    preprocessing: dict[str, PreprocessingBlock] | None = None,
    main_stage: str | None = None,
    platform: Platform = Platform.RVC4,
    preprocessing_input_types: dict[str, Literal["raw", "image"]]
    | None = None,
) -> NNArchiveConfig:
    """``modelconverter_config_to_nn`` with the fixed test boilerplate (output
    name + model path) filled in, exposing only what tests vary.

    Returns:
        The NN Archive config that ``modelconverter_config_to_nn``
        builds.
    """
    return modelconverter_config_to_nn(
        config,
        model_name=Path("out.onnx"),
        orig_nn=orig,
        preprocessing=preprocessing or {},
        main_stage_key=(
            main_stage if main_stage is not None else next(iter(config.stages))
        ),
        model_path=dummy_onnx,
        platform=platform,
        preprocessing_input_types=preprocessing_input_types,
    )


@pytest.mark.parametrize(
    ("platform", "overrides", "expected"),
    [
        # RVC2: compress_to_fp16 defaults True -> FLOAT16
        (Platform.RVC2, {}, DataType.FLOAT16),
        (
            Platform.RVC2,
            {"rvc2.compress_to_fp16": False},
            DataType.FLOAT32,
        ),
        # RVC3 mirrors RVC4 for the disable_calibration cases.
        (
            Platform.RVC3,
            {
                "rvc3.compress_to_fp16": True,
                "rvc3.disable_calibration": True,
            },
            DataType.FLOAT16,
        ),
        (
            Platform.RVC3,
            {
                "rvc3.compress_to_fp16": False,
                "rvc3.disable_calibration": True,
            },
            DataType.FLOAT32,
        ),
        (Platform.RVC3, {}, DataType.INT8),
        # RVC4 via quantization_mode.
        (
            Platform.RVC4,
            {"rvc4.quantization_mode": "FP16_STANDARD"},
            DataType.FLOAT16,
        ),
        (
            Platform.RVC4,
            {"rvc4.quantization_mode": "INT16_STANDARD"},
            DataType.INT16,
        ),
        (
            Platform.RVC4,
            {"rvc4.disable_calibration": True},
            DataType.FLOAT32,
        ),
        (Platform.RVC4, {}, DataType.INT8),
        (Platform.HAILO, {}, DataType.INT8),
    ],
)
def test_archive_precision_per_platform(
    dummy_onnx: Path,
    platform: Platform,
    overrides: Mapping[str, ParamValue],
    expected: DataType,
):
    config = _config_from_overrides(dummy_onnx, **overrides)
    nn = _config_to_nn(config, dummy_onnx, platform=platform)
    assert nn.model.metadata.precision.value == expected.value


@pytest.mark.parametrize(
    "onnx_to_dlc_args",
    [["--float_bitwidth", "16"], ["--float_bitwidth=16"]],
    ids=["pairwise", "equals"],
)
def test_rvc4_fp16_via_snpe_args(
    dummy_onnx: Path, onnx_to_dlc_args: list[str]
):
    """Both the ``--flag value`` and ``--flag=value`` forms select fp16."""
    config = _config_from_overrides(
        dummy_onnx,
        **{
            "rvc4.quantization_mode": "CUSTOM",
            "rvc4.snpe_onnx_to_dlc_args": onnx_to_dlc_args,
            "rvc4.snpe_dlc_graph_prepare_args": ["--use_float_io"],
            "rvc4.disable_calibration": True,
        },
    )
    nn = _config_to_nn(config, dummy_onnx)
    assert nn.model.metadata.precision.value == DataType.FLOAT16.value


def test_output_layout_fallback_on_incompatible_shape(dummy_onnx: Path):
    # output0 real shape is [1, 10]; declare a 3-D shape so
    # guess_new_layout raises and the code falls back to a default.
    config = Config.get_config(
        None,
        {
            "input_model": str(dummy_onnx),
            "outputs.0.name": "output0",
            "outputs.0.shape": [1, 10, 10],
            "outputs.0.layout": "NCH",
            "outputs.1.name": "output1",
        },
    )
    nn = _config_to_nn(config, dummy_onnx)
    out0 = next(o for o in nn.model.outputs if o.name == "output0")
    # Fallback default layout for [1, 10].
    assert out0.shape == [1, 10]
    assert out0.layout is not None
    assert len(out0.layout) == 2


def test_output_default_layout_when_shape_has_zero(dummy_onnx: Path):
    # A zero in the declared output shape skips guess_new_layout and uses
    # make_default_layout directly.
    config = Config.get_config(
        None,
        {
            "input_model": str(dummy_onnx),
            "outputs.0.name": "output0",
            "outputs.1.name": "output1",
            "outputs.1.shape": [1, 0, 5, 5],
            "outputs.1.layout": "NCHW",
        },
    )
    nn = _config_to_nn(config, dummy_onnx)
    out1 = next(o for o in nn.model.outputs if o.name == "output1")
    assert out1.shape == [1, 5, 5, 5]
    assert out1.layout is not None
    assert len(out1.layout) == 4


def test_converted_output_rename_is_used_in_archive(tmp_path: Path):
    source = single_io_onnx(tmp_path / "source.onnx")
    converted = single_io_onnx(
        tmp_path / "converted.onnx", output_name="out/add_/sink_port_0"
    )
    config = Config.get_config(None, {"input_model": str(source)})

    nn = _config_to_nn(config, converted)

    assert [out.name for out in nn.model.outputs] == ["out/add_/sink_port_0"]


def test_converted_output_rename_is_propagated_through_head(tmp_path: Path):
    source = single_io_onnx(tmp_path / "source.onnx")
    converted = single_io_onnx(
        tmp_path / "converted.onnx", output_name="output0/sink_port_0"
    )
    config = Config.get_config(None, {"input_model": str(source)})
    orig = archive_from_model(source)
    orig.model.heads = [
        Head.model_validate(
            {
                "parser": "custom",
                "outputs": ["output0"],
                "metadata": {
                    "tensor_name": "output0",
                    "nested": {"tensor_names": ["output0"]},
                },
            }
        )
    ]

    nn = _config_to_nn(config, converted, orig=orig)

    assert nn.model.heads is not None
    head = nn.model.heads[0]
    assert head.outputs == ["output0/sink_port_0"]
    metadata = head.metadata.model_dump()
    assert metadata["tensor_name"] == "output0/sink_port_0"
    assert metadata["nested"] == {"tensor_names": ["output0/sink_port_0"]}


def test_converted_inputs_are_matched_by_shape_not_order(tmp_path: Path):
    source = build_onnx(
        tmp_path / "source.onnx",
        inputs=[
            ("image", [1, 3, 64, 64], TensorProto.FLOAT),
            ("aux", [1, 5], TensorProto.FLOAT),
        ],
        outputs=[("output0", [1, 3, 64, 64], TensorProto.FLOAT)],
    )
    converted = build_onnx(
        tmp_path / "converted.onnx",
        inputs=[
            ("aux_sink", [1, 5], TensorProto.FLOAT),
            ("image_sink", [1, 3, 64, 64], TensorProto.FLOAT),
        ],
        outputs=[("output0", [1, 3, 64, 64], TensorProto.FLOAT)],
    )
    config = Config.get_config(None, {"input_model": str(source)})

    nn = _config_to_nn(config, converted)

    assert [inp.name for inp in nn.model.inputs] == ["image_sink", "aux_sink"]
    assert [inp.shape for inp in nn.model.inputs] == [
        [1, 3, 64, 64],
        [1, 5],
    ]


def test_converted_outputs_are_matched_by_shape_not_order(tmp_path: Path):
    # Distinct dimensions make the shape match unambiguous even if axes move.
    source = build_onnx(
        tmp_path / "source.onnx",
        inputs=[("image", [1, 3, 64, 64], TensorProto.FLOAT)],
        outputs=[
            ("feat", [1, 3, 64, 64], TensorProto.FLOAT),
            ("other", [1, 64, 5, 64], TensorProto.FLOAT),
        ],
    )
    converted = build_onnx(
        tmp_path / "converted.onnx",
        inputs=[("image", [1, 3, 64, 64], TensorProto.FLOAT)],
        outputs=[
            ("other_sink", [1, 64, 5, 64], TensorProto.FLOAT),
            ("feat_sink", [1, 3, 64, 64], TensorProto.FLOAT),
        ],
    )
    config = Config.get_config(None, {"input_model": str(source)})

    nn = _config_to_nn(config, converted)

    assert [out.name for out in nn.model.outputs] == [
        "feat_sink",
        "other_sink",
    ]
    assert [out.layout for out in nn.model.outputs] == ["NCHW", "NCDE"]


def test_ambiguous_converted_output_renames_raise(tmp_path: Path):
    source = build_onnx(
        tmp_path / "source.onnx",
        inputs=[("image", [1, 3, 8, 8], TensorProto.FLOAT)],
        outputs=[
            ("first", [1, 10], TensorProto.FLOAT),
            ("second", [1, 10], TensorProto.FLOAT),
        ],
    )
    converted = build_onnx(
        tmp_path / "converted.onnx",
        inputs=[("image", [1, 3, 8, 8], TensorProto.FLOAT)],
        outputs=[
            ("first_sink", [1, 10], TensorProto.FLOAT),
            ("second_sink", [1, 10], TensorProto.FLOAT),
        ],
    )
    config = Config.get_config(None, {"input_model": str(source)})

    with pytest.raises(
        ValueError, match="Unable to unambiguously match renamed model outputs"
    ):
        _config_to_nn(config, converted)


def test_renamed_tensors_with_permuted_shapes_raise():
    configured = [
        OutputConfig(name="camera", shape=[1, 3, 224, 320]),
        OutputConfig(name="tokens", shape=[1, 224, 320, 3]),
    ]
    converted_shapes = {
        "camera_sink": [1, 224, 320, 3],
        "tokens_sink": [1, 3, 224, 320],
    }

    with pytest.raises(ValueError, match="after an axis permutation"):
        _match_tensor_names(configured, converted_shapes, kind="output")

    # An unchanged name establishes identity even when the shape changes.
    assert _match_tensor_names(
        configured,
        {"camera": [1, 224, 320, 3], "tokens": [1, 3, 224, 320]},
        kind="output",
    ) == {"camera": "camera", "tokens": "tokens"}


def test_last_renamed_tensor_matches_despite_a_new_shape():
    configured = [
        OutputConfig(name="boxes", shape=[1, 4, 100]),
        OutputConfig(name="scores", shape=[1, 100]),
    ]
    converted_shapes = {"boxes": [1, 4, 100], "scores_sink": [1, 1, 100]}

    assert _match_tensor_names(
        configured, converted_shapes, kind="output"
    ) == {"boxes": "boxes", "scores": "scores_sink"}


@pytest.mark.parametrize(
    ("resize_method", "resize_mode"),
    [
        (ResizeMethod.PAD, "LETTERBOX"),
        (ResizeMethod.CENTER_CROP_NO_RESIZE, None),
    ],
)
def test_configured_resize_method_replaces_the_resize_mode(
    resize_method: ResizeMethod, resize_mode: str | None
):
    inp = InputConfig(name="input0", shape=[1, 3, 4, 4])
    inp.calibration = RandomCalibrationConfig(resize_method=resize_method)
    preprocessing: Params = {"resize_mode": "STRETCH"}

    _set_resize_mode(preprocessing, inp, None)

    assert preprocessing == {"resize_mode": resize_mode}


def test_image_input_takes_the_resize_mode_of_the_archive():
    inp = InputConfig(name="input0", shape=[1, 3, 4, 4], layout="NCHW")
    # Only the pinned luxonis-ml release lacks `resize_mode`, so the archive is
    # a stand-in with the fields that the function reads.
    archive = SimpleNamespace(
        model=SimpleNamespace(
            inputs=[
                SimpleNamespace(
                    name="input0",
                    preprocessing=SimpleNamespace(resize_mode="LETTERBOX"),
                )
            ]
        )
    )

    _apply_archive_resize_modes([inp], cast(NNArchiveConfig, archive))

    assert isinstance(inp.calibration, RandomCalibrationConfig)
    assert inp.calibration.resize_method == ResizeMethod.PAD


def test_output_count_must_match_the_converted_model(
    dummy_onnx: Path, tmp_path: Path
):
    converted = build_onnx(
        tmp_path / "converted.onnx",
        inputs=[
            ("input0", [1, 3, 64, 64], TensorProto.FLOAT),
            ("input1", [1, 3, 128, 128], TensorProto.FLOAT),
        ],
        outputs=[("output0", [1, 10], TensorProto.FLOAT)],
    )

    with pytest.raises(ValueError, match="different number of outputs"):
        _config_to_nn(_config_from_overrides(dummy_onnx), converted)


def test_preprocessing_of_an_unknown_input_is_rejected(dummy_onnx: Path):
    with pytest.raises(ValueError, match="not found: ghost"):
        _config_to_nn(
            _config_from_overrides(dummy_onnx),
            dummy_onnx,
            preprocessing={"ghost": PreprocessingBlock.model_validate({})},
        )


def test_replace_names_keeps_tuples():
    assert _replace_names(("boxes", ["boxes"]), {"boxes": "bbox"}) == (
        "bbox",
        ["bbox"],
    )


def test_input_default_layout_when_shape_has_zero(dummy_onnx: Path):
    # A zero in a spatial dim forces the make_default_layout branch.
    config = Config.get_config(
        None,
        {
            "input_model": str(dummy_onnx),
            "inputs.0.name": "input0",
            "inputs.0.shape": [1, 3, 0, 64],
            "inputs.0.layout": "NCHW",
            "inputs.1.name": "input1",
        },
    )
    nn = _config_to_nn(config, dummy_onnx)
    in0 = next(i for i in nn.model.inputs if i.name == "input0")
    # Uses the true metadata shape with a freshly derived layout.
    assert in0.shape == [1, 3, 64, 64]
    assert in0.layout == "NCHW"


def test_preprocessing_override_applied(dummy_onnx: Path):
    config = _config_from_overrides(dummy_onnx)
    block = PreprocessingBlock.model_validate(
        {
            "mean": [1, 2, 3],
            "scale": [4, 5, 6],
            "reverse_channels": True,
            "interleaved_to_planar": False,
            "dai_type": "RGB888p",
        }
    )
    nn = _config_to_nn(config, dummy_onnx, preprocessing={"input0": block})
    in0 = next(i for i in nn.model.inputs if i.name == "input0")
    assert in0.preprocessing.dai_type == "RGB888p"


def test_multistage_two_stages_sets_postprocessor(dummy_onnx: Path):
    config = Config.get_config(
        None,
        {
            "name": "multi",
            "stages": {
                "main": {"input_model": str(dummy_onnx)},
                "post": {"input_model": str(dummy_onnx)},
            },
        },
    )
    orig = archive_from_model(dummy_onnx)
    orig.model.heads = [
        Head(
            name="head",
            parser="Classification",
            metadata=HeadMetadata(postprocessor_path=None),
            outputs=["output0"],
        )
    ]
    nn = _config_to_nn(config, dummy_onnx, orig=orig, main_stage="main")
    assert nn.model.heads is not None
    assert nn.model.heads[0].metadata.postprocessor_path == "post.onnx"


def test_multistage_without_head_raises(dummy_onnx: Path):
    config = Config.get_config(
        None,
        {
            "name": "multi",
            "stages": {
                "main": {"input_model": str(dummy_onnx)},
                "post": {"input_model": str(dummy_onnx)},
            },
        },
    )
    with pytest.raises(ValueError, match="1 head"):
        _config_to_nn(config, dummy_onnx, main_stage="main")


def test_more_than_two_stages_raises(dummy_onnx: Path):
    config = Config.get_config(
        None,
        {
            "name": "multi",
            "stages": {
                "main": {"input_model": str(dummy_onnx)},
                "post": {"input_model": str(dummy_onnx)},
                "extra": {"input_model": str(dummy_onnx)},
            },
        },
    )
    with pytest.raises(
        NotImplementedError, match="2-stage models are supported"
    ):
        _config_to_nn(config, dummy_onnx, main_stage="main")


def test_raw_input_default_type_without_orig(dummy_onnx: Path):
    # No orig archive -> the input type is derived from is_raw_input, and
    # the raw default preprocessing block is used.
    config = Config.get_config(
        None,
        {
            "input_model": str(dummy_onnx),
            "inputs.0.name": "input0",
            "inputs.0.encoding": "NONE",
            "inputs.1.name": "input1",
        },
    )
    nn = _config_to_nn(config, dummy_onnx)
    in0 = next(i for i in nn.model.inputs if i.name == "input0")
    assert in0.input_type == InputType.RAW
    assert in0.preprocessing.dai_type is None


def test_embedded_raw_preprocessing_is_identity_in_archive(
    dummy_onnx: Path,
):
    # Original raw preprocessing is already represented in the converted
    # model and must not be applied twice by the output archive.
    config = Config.get_config(
        None,
        {
            "input_model": str(dummy_onnx),
            "inputs.0.name": "input0",
            "inputs.0.encoding": "NONE",
            "inputs.0.mean_values": [9, 9, 9],
            "inputs.1.name": "input1",
        },
    )
    orig = archive_from_model(dummy_onnx)
    orig.model.inputs[0].input_type = InputType.RAW
    orig.model.inputs[0].preprocessing = PreprocessingBlock.model_validate(
        {
            "mean": [9, 9, 9],
            "scale": [2, 2, 2],
            "reverse_channels": None,
            "interleaved_to_planar": None,
            "dai_type": None,
        }
    )

    nn = _config_to_nn(config, dummy_onnx, orig=orig)

    in0 = next(i for i in nn.model.inputs if i.name == "input0")
    assert in0.input_type == InputType.RAW
    assert in0.preprocessing.mean is None
    assert in0.preprocessing.scale is None


def test_externalized_raw_preprocessing_is_kept_in_archive(
    dummy_onnx: Path,
):
    config = Config.get_config(
        None,
        {
            "input_model": str(dummy_onnx),
            "inputs.0.name": "input0",
            "inputs.0.encoding": "NONE",
            "inputs.1.name": "input1",
        },
    )
    orig = archive_from_model(dummy_onnx)
    orig.model.inputs[0].input_type = InputType.RAW
    preprocessing = {
        "input0": PreprocessingBlock.model_validate(
            {
                "mean": [9, 9, 9],
                "scale": [2, 2, 2],
                "reverse_channels": None,
                "interleaved_to_planar": None,
                "dai_type": None,
            }
        )
    }

    nn = _config_to_nn(
        config, dummy_onnx, orig=orig, preprocessing=preprocessing
    )

    in0 = next(i for i in nn.model.inputs if i.name == "input0")
    assert in0.preprocessing.mean == [9, 9, 9]
    assert in0.preprocessing.scale == [2, 2, 2]


def test_externalized_image_preprocessing_keeps_image_input_type(
    dummy_onnx: Path,
):
    config = Config.get_config(
        None,
        {
            "input_model": str(dummy_onnx),
            "inputs.0.name": "input0",
            "inputs.0.encoding": "BGR",
            "inputs.0.mean_values": [1, 2, 3],
            "inputs.0.scale_values": [4, 5, 6],
            "inputs.1.name": "input1",
        },
    )
    stage = next(iter(config.stages.values()))
    input_types: dict[str, Literal["raw", "image"]] = {
        inp.name: default_archive_input_type(is_raw_input=inp.is_raw_input)
        for inp in stage.inputs
    }
    config, preprocessing = extract_preprocessing(config)

    nn = _config_to_nn(
        config,
        dummy_onnx,
        preprocessing=preprocessing,
        preprocessing_input_types=input_types,
    )

    in0 = next(i for i in nn.model.inputs if i.name == "input0")
    assert in0.input_type == InputType.IMAGE
    assert in0.preprocessing.mean == [1, 2, 3]
    assert in0.preprocessing.scale == [4, 5, 6]
    assert in0.preprocessing.dai_type == "BGR888p"


def test_externalized_image_preprocessing_uses_converted_layout(
    tmp_path: Path,
):
    source = single_io_onnx(tmp_path / "source.onnx", shape=[1, 3, 8, 8])
    converted = single_io_onnx(tmp_path / "converted.onnx", shape=[1, 8, 8, 3])
    config = Config.get_config(
        None,
        {
            "input_model": str(source),
            "encoding": {"from": "RGB", "to": "BGR"},
            "mean_values": [1, 2, 3],
            "scale_values": [4, 5, 6],
        },
    )
    stage = next(iter(config.stages.values()))
    input_types: dict[str, Literal["raw", "image"]] = {
        inp.name: default_archive_input_type(is_raw_input=inp.is_raw_input)
        for inp in stage.inputs
    }
    config, preprocessing = extract_preprocessing(config)

    nn = _config_to_nn(
        config,
        converted,
        preprocessing=preprocessing,
        preprocessing_input_types=input_types,
    )

    inp = nn.model.inputs[0]
    assert inp.layout == "NHWC"
    assert inp.preprocessing.mean == [1, 2, 3]
    assert inp.preprocessing.scale == [4, 5, 6]
    assert inp.preprocessing.dai_type == "RGB888i"
    assert inp.preprocessing.model_dump()["interleaved_to_planar"] is True


def test_externalized_batchless_hwc_preprocessing_is_interleaved(
    tmp_path: Path,
):
    model = single_io_onnx(tmp_path / "model.onnx", shape=[8, 8, 3])
    config = Config.get_config(
        None,
        {
            "input_model": str(model),
            "layout": "HWC",
            "encoding": "RGB",
        },
    )
    stage = next(iter(config.stages.values()))
    input_types: dict[str, Literal["raw", "image"]] = {
        inp.name: default_archive_input_type(is_raw_input=inp.is_raw_input)
        for inp in stage.inputs
    }

    config, preprocessing = extract_preprocessing(config)
    block = next(iter(preprocessing.values()))
    assert block.dai_type == "RGB888i"
    assert block.model_dump()["interleaved_to_planar"] is True

    nn = _config_to_nn(
        config,
        model,
        preprocessing=preprocessing,
        preprocessing_input_types=input_types,
    )
    inp = nn.model.inputs[0]
    assert inp.layout == "HWC"
    assert inp.preprocessing.dai_type == "RGB888i"
    assert inp.preprocessing.model_dump()["interleaved_to_planar"] is True


def test_archive_image_overridden_with_none_encoding_becomes_raw(
    dummy_onnx: Path,
):
    config = Config.get_config(
        None,
        {
            "input_model": str(dummy_onnx),
            "inputs.0.name": "input0",
            "inputs.0.encoding": "NONE",
            "inputs.1.name": "input1",
        },
    )
    orig = archive_from_model(dummy_onnx)

    nn = _config_to_nn(config, dummy_onnx, orig=orig)

    inp = next(inp for inp in nn.model.inputs if inp.name == "input0")
    assert inp.input_type == InputType.RAW
    assert inp.preprocessing.dai_type is None


def test_make_dai_type_rejects_none_encoding():
    with pytest.raises(ValueError, match=r"Encoding\.NONE"):
        make_dai_type(Encoding.NONE, DataType.FLOAT32, "NCHW")


def test_iop_input_and_output(dummy_onnx: Path):
    metadata = get_metadata(dummy_onnx)
    cfg = RVC2Config(
        compile_tool_args=[
            "-iop",
            "input0:FP16,input1:FP16,output0:U8,output1:U8",
        ]
    )
    assert (
        _get_io_dtype(Platform.RVC2, "input0", metadata, cfg, mode="input")
        == "float16"
    )
    assert (
        _get_io_dtype(Platform.RVC2, "output0", metadata, cfg, mode="output")
        == "uint8"
    )


def test_iop_name_not_found_raises(dummy_onnx: Path):
    # `-iop` present but the requested name is absent -> the loop falls
    # through and the whole mapping string is (invalidly) parsed.
    metadata = get_metadata(dummy_onnx)
    cfg = RVC2Config(compile_tool_args=["-iop", "other:FP16"])
    with pytest.raises(ValueError, match="Unsupported IR data type"):
        _get_io_dtype(Platform.RVC2, "input0", metadata, cfg, mode="input")


def test_ip_input_and_default_output(dummy_onnx: Path):
    metadata = get_metadata(dummy_onnx)
    cfg = RVC2Config(compile_tool_args=["-ip", "FP16"])
    assert (
        _get_io_dtype(Platform.RVC2, "input0", metadata, cfg, mode="input")
        == "float16"
    )
    # Output falls through to the model's own dtype (float32).
    assert (
        _get_io_dtype(Platform.RVC2, "output0", metadata, cfg, mode="output")
        == "float32"
    )


def test_op_output_and_default_input(dummy_onnx: Path):
    metadata = get_metadata(dummy_onnx)
    cfg = RVC2Config(compile_tool_args=["-op", "U8"])
    assert (
        _get_io_dtype(Platform.RVC2, "output0", metadata, cfg, mode="output")
        == "uint8"
    )
    assert (
        _get_io_dtype(Platform.RVC2, "input0", metadata, cfg, mode="input")
        == "float32"
    )


def test_rvc3_default(dummy_onnx: Path):
    metadata = get_metadata(dummy_onnx)
    cfg = RVC3Config()
    assert (
        _get_io_dtype(Platform.RVC3, "input0", metadata, cfg, mode="input")
        == "float32"
    )


def test_rvc4_default(dummy_onnx: Path):
    metadata = get_metadata(dummy_onnx)
    cfg = RVC4Config()
    assert (
        _get_io_dtype(Platform.RVC4, "output0", metadata, cfg, mode="output")
        == "float32"
    )


def test_raw_input_preprocessing_is_all_none():
    inp = _input_config(
        name="x",
        shape=[1, 3, 64, 64],
        layout="NCHW",
        encoding={"from": "NONE", "to": "NONE"},
    )
    block = _default_archive_preprocessing(inp, "NCHW", input_type="raw")
    assert block == {
        "mean": None,
        "scale": None,
        "reverse_channels": None,
        "interleaved_to_planar": None,
        "dai_type": None,
    }


def test_image_float16_interleaved_with_mean_scale():
    inp = _input_config(
        name="x",
        shape=[1, 64, 64, 3],
        layout="NHWC",
        data_type="float16",
        encoding={"from": "RGB", "to": "RGB"},
        mean_values=[1, 2, 3],
        scale_values=[4, 5, 6],
    )
    block = _default_archive_preprocessing(inp, "NHWC", input_type="image")
    assert block["dai_type"] == "RGBF16F16F16i"
    assert block["reverse_channels"] is True
    assert block["interleaved_to_planar"] is True
    assert block["mean"] == [0, 0, 0]
    assert block["scale"] == [1, 1, 1]


def test_batchless_hwc_image_uses_interleaved_metadata():
    inp = _input_config(
        name="x",
        shape=[64, 64, 3],
        layout="HWC",
        encoding="RGB",
    )

    block = _default_archive_preprocessing(inp, "HWC", input_type="image")

    assert block["dai_type"] == "RGB888i"
    assert block["interleaved_to_planar"] is True


def test_scalar_preprocessing_produces_per_channel_identity_values():
    inp = _input_config(
        name="x",
        shape=[1, 3, 64, 64],
        layout="NCHW",
        encoding="RGB",
        mean_values=[2],
        scale_values=[3],
    )

    block = _default_archive_preprocessing(inp, "NCHW", input_type="image")

    assert block["mean"] == [0, 0, 0]
    assert block["scale"] == [1, 1, 1]


def test_grayscale_image_uses_valid_dai_type():
    inp = _input_config(
        name="x",
        shape=[1, 1, 64, 64],
        layout="NCHW",
        data_type="float32",
        encoding="GRAY",
        mean_values=[2],
        scale_values=[3],
    )

    block = _default_archive_preprocessing(inp, "NCHW", input_type="image")

    assert block["dai_type"] == "GRAY8"
    assert block["mean"] == [0]
    assert block["scale"] == [1]


def test_image_uint8_planar_without_mean_scale():
    inp = _input_config(
        name="x",
        shape=[1, 3, 64, 64],
        layout="NCHW",
        data_type="float32",
        encoding={"from": "BGR", "to": "BGR"},
    )
    block = _default_archive_preprocessing(inp, "NCHW", input_type="image")
    assert block["dai_type"] == "BGR888p"
    assert block["reverse_channels"] is False
    assert block["interleaved_to_planar"] is False
    assert block["mean"] is None
    assert block["scale"] is None


def test_builds_config_from_onnx(dummy_onnx: Path):
    archive = archive_from_model(dummy_onnx)
    names = {inp.name for inp in archive.model.inputs}
    assert names == {"input0", "input1"}
    assert {o.name for o in archive.model.outputs} == {
        "output0",
        "output1",
    }
    assert archive.model.metadata.name == "dummy_model"


@pytest.mark.parametrize(
    ("shape", "expected_type"),
    [
        ([1, 3, 64, 64], InputType.IMAGE),
        ([1, 1, 64, 64], InputType.IMAGE),
        ([1, 4, 64, 64], InputType.RAW),
        ([1, 512], InputType.RAW),
        ([1, 3, 8400], InputType.RAW),
    ],
)
def test_archive_from_model_infers_input_type(
    tmp_path: Path, shape: list[int], expected_type: InputType
):
    model = single_io_onnx(
        tmp_path / "model.onnx", shape=shape, output_shape=shape
    )

    archive = archive_from_model(model)

    assert archive.model.inputs[0].input_type == expected_type


def test_bare_archive_raw_input_roundtrip(work_dir: Path):
    model = single_io_onnx(
        work_dir / "rgba.onnx",
        shape=[1, 4, 64, 64],
        output_shape=[1, 4, 64, 64],
    )
    archive = archive_from_model(model)
    tar = pack_archive(
        work_dir / "rgba.tar",
        model,
        archive.model_dump(mode="json"),
    )

    config, _, main_stage = process_nn_archive(Platform.RVC4, tar, None)
    inp = config.stages[main_stage].inputs[0]

    assert inp.is_raw_input
    inp.validate_input_contract()


def test_get_archive_input_found(dummy_onnx: Path):
    archive = archive_from_model(dummy_onnx)
    assert get_archive_input(archive, "input1").name == "input1"


def test_get_archive_input_missing_raises(dummy_onnx: Path):
    archive = archive_from_model(dummy_onnx)
    with pytest.raises(ValueError, match="not found"):
        get_archive_input(archive, "nope")


def _prepare_output(name: str) -> Path:
    out_dir = OUTPUTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json({}, out_dir / "buildinfo.json")
    write_json({"name": name}, out_dir / "config.yaml")
    return out_dir


@pytest.mark.parametrize("platform", list(Platform))
def test_generated_archive_includes_conversion_config(
    dummy_onnx: Path, platform: Platform
):
    out_dir = _prepare_output(f"config-{platform.value}")
    out_model = out_dir / "output.onnx"
    shutil.copy(dummy_onnx, out_model)
    config = _config_from_overrides(dummy_onnx)
    main_stage = next(iter(config.stages))
    config_path = out_dir / "config.yaml"
    config_path.write_text(config.stages[main_stage].model_dump_json(indent=4))

    archive = generate_archive(
        platform,
        config,
        main_stage=main_stage,
        out_models=[out_model],
        output_path=out_dir,
        archive_cfg=None,
        preprocessing={},
        inference_model_path=dummy_onnx,
    )

    with tarfile.open(archive, "r:xz") as tar:
        member = tar.extractfile("config.yaml")
        assert member is not None
        assert member.read() == config_path.read_bytes()


@pytest.mark.parametrize("name", ["myarchive", "default_stage", "bundle.v1"])
def test_single_model_roundtrip(dummy_onnx: Path, name: str):
    out_dir = _prepare_output("single")
    out_model = out_dir / "output.onnx"
    shutil.copy(dummy_onnx, out_model)
    config = _config_from_overrides(dummy_onnx, name=name)
    main_stage = next(iter(config.stages))
    archive = generate_archive(
        Platform.RVC4,
        config,
        main_stage=main_stage,
        out_models=[out_model],
        output_path=out_dir,
        archive_cfg=None,
        preprocessing={},
        inference_model_path=dummy_onnx,
    )
    assert archive.exists()
    assert archive.name == f"{name}.rvc4.tar.xz"
    # Re-parsing the produced archive must succeed.
    reparsed, archive_cfg, _ = process_nn_archive(Platform.RVC4, archive, None)
    assert archive_cfg is not None
    assert isinstance(reparsed, Config)


def test_multistage_archive_uses_exported_filenames(dummy_onnx: Path):
    out_dir = _prepare_output("multi")
    out_a = out_dir / "a.onnx"
    out_b = out_dir / "b.onnx"
    shutil.copy(dummy_onnx, out_a)
    shutil.copy(dummy_onnx, out_b)
    config = Config.get_config(
        None,
        {
            "name": "multi",
            "stages": {
                "post": {"input_model": str(dummy_onnx)},
                "main": {"input_model": str(dummy_onnx)},
            },
        },
    )
    orig = archive_from_model(dummy_onnx)
    orig.model.heads = [
        Head(
            name="head",
            parser="Classification",
            metadata=HeadMetadata(postprocessor_path="old.onnx"),
            outputs=["output0"],
        )
    ]
    archive = generate_archive(
        Platform.RVC2NG,
        config,
        main_stage="main",
        out_models=[out_a, out_b],
        output_path=out_dir,
        archive_cfg=orig,
        preprocessing={},
        inference_model_path=dummy_onnx,
    )
    with tarfile.open(archive) as tar:
        member = tar.extractfile("config.json")
        assert member is not None
        model = json.load(member)["model"]
        assert model["metadata"]["path"] == out_b.name
        assert (
            model["heads"][0]["metadata"]["postprocessor_path"] == out_a.name
        )
        assert {out_a.name, out_b.name} <= set(tar.getnames())

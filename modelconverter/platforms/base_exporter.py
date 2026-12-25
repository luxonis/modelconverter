"""Platform-agnostic scaffolding for the model exporters.

Converting a model means handing it to a vendor toolchain that only
exists inside that platform's Docker image, so what the exporters
share is everything around that call: staging the input model in the
output directory, optionally simplifying the ONNX, producing
calibration data for the inputs that ask for random ones, and
recording what was run. That part lives in `Exporter`, which the
per-platform exporters subclass.
"""

import json
import os
import shutil
from abc import ABC, abstractmethod
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path
from typing import Literal, NamedTuple, TypeVar

import cv2
import numpy as np
import numpy.typing as npt
import onnx
from loguru import logger
from luxonis_ml.typing import Params, PathType
from typing_extensions import TypeIs

from modelconverter.utils import (
    ModelconverterException,
    ONNXModifier,
    exit_with,
    read_calib_dir,
    read_image,
    sanitize_net_name,
    subprocess_run,
)
from modelconverter.utils.config import (
    ImageCalibrationConfig,
    InputConfig,
    RandomCalibrationConfig,
    SingleStageConfig,
)
from modelconverter.utils.general import file_sha256, git_revision
from modelconverter.utils.onnx_compatibility import (
    get_external_data_paths,
    has_external_data,
    save_onnx_model,
)
from modelconverter.utils.preprocessing import (
    apply_calibration_preprocessing,
)
from modelconverter.utils.subprocess import SubprocessResult
from modelconverter.utils.types import InputFileType, Platform

_ScalarT = TypeVar("_ScalarT", bound=np.generic)


def _is_numeric(
    arr: npt.NDArray[np.generic],
) -> TypeIs[npt.NDArray[np.integer | np.floating]]:
    """Whether OpenCV can write the array, which needs ints or floats."""
    return np.issubdtype(arr.dtype, np.integer) or np.issubdtype(
        arr.dtype, np.floating
    )


def _save_random_sample(
    arr: npt.NDArray[np.generic], inp: InputConfig, dest: Path, index: int
) -> None:
    """Save one random calibration sample as an image or an array.

    An image input with a 2D or 3D sample, or a 4D sample with a batch
    of one, is written as a channels-last PNG if its dtype is an integer
    or a float. Any other sample is written as a NumPy array.
    """
    is_image = not inp.is_raw_input and (
        arr.ndim in {2, 3} or (arr.ndim == 4 and arr.shape[0] == 1)
    )
    if is_image and _is_numeric(arr):
        cv2.imwrite(
            str(dest / f"{index}.png"), _channels_last(arr, inp.layout)
        )
    else:
        np.save(dest / f"{index}.npy", arr)


def _channels_last(
    arr: npt.NDArray[_ScalarT], layout: str | None
) -> npt.NDArray[_ScalarT]:
    """Drop a batch of one and move the channel axis last.

    Without a channel axis in ``layout``, a first axis of 1 or 3 is
    taken for the channels.

    Returns:
        ``arr`` with a leading axis of 1 dropped if it has more than
        two axes, then moved to channels last if it is 3D and channels
        first.
    """
    if arr.shape[0] == 1 and arr.ndim > 2:
        arr = arr.squeeze(0)
        if layout is not None:
            layout = layout[1:]

    if layout is not None and "C" in layout:
        channels_first = layout.index("C") == 0
    else:
        channels_first = arr.shape[0] in {1, 3}
    if channels_first and arr.ndim == 3:
        return arr.transpose(1, 2, 0)
    return arr


class CalibrationEntry(NamedTuple):
    """One calibration file of one input."""

    path: Path
    inp: InputConfig
    calib: ImageCalibrationConfig


class Exporter(ABC):
    """Base class of the single-stage, per-platform model exporters.

    Subclasses implement `export` to run their platform's toolchain and
    `exporter_buildinfo` to describe what they ran; `run` wraps both
    with the shared bookkeeping.

    Attributes:
        platform: The platform the subclass converts for.

    """

    platform: Platform

    def __init__(
        self,
        config: SingleStageConfig,
        output_dir: Path,
    ) -> None:
        """Stage the input model and the calibration data.

        The model, along with any ONNX external data belonging to it, is
        copied into the output directory and the intermediate outputs
        directory, and simplified when the configuration asks for it.
        Unless the platform is RVC2 or calibration is disabled, inputs
        configured for random calibration also get their data generated
        here, so that the export itself only ever sees image
        calibration.

        Args:
            config: Configuration of the single stage to convert.
            output_dir: Directory the converted model and the build
                information are written to.

        """
        input_model = config.input_model

        self.config = config
        self.output_dir = output_dir
        self._input_file_type = config.input_file_type
        self._inputs = {inp.name: inp for inp in config.inputs}
        self._inference_model_path: Path | None = None

        self._outputs = {out.name: out for out in config.outputs}
        self._keep_intermediate_outputs = config.keep_intermediate_outputs
        self._onnx_simplification = config.onnx_simplification
        self._onnx_optimizations = config.onnx_optimizations

        self._model_name = sanitize_net_name(input_model.stem)
        self._original_model_name = sanitize_net_name(
            input_model.name, with_suffix=True
        )

        self.intermediate_outputs_dir = (
            self.output_dir / "intermediate_outputs"
        )
        self.intermediate_outputs_dir.mkdir(parents=True, exist_ok=True)

        self._cmd_info: dict[str, list[str]] = {}
        self._is_tflite = self._input_file_type == InputFileType.TFLITE

        with (self.output_dir / "config.yaml").open("w") as f:
            f.write(config.model_dump_json(indent=4))

        self._source_model_sha256 = file_sha256(input_model)
        self._external_data_sha256: dict[str, str] = {}
        sanitized_model_name = (
            sanitize_net_name(input_model.stem) + input_model.suffix
        )
        shutil.copy(
            input_model,
            self.intermediate_outputs_dir / sanitized_model_name,
        )
        shutil.copy(input_model, self.output_dir / sanitized_model_name)
        # External data is an ONNX-only concept; loading a non-ONNX input
        # (e.g. an OpenVINO IR .xml/.bin) as ONNX would fail.
        external_data_paths = (
            get_external_data_paths(input_model)
            if self._input_file_type == InputFileType.ONNX
            else []
        )
        # A model saved with `all_tensors_to_one_file=False` has one companion
        # file per tensor, and each is located relative to the model, so the
        # layout has to be reproduced rather than flattened.
        # `get_external_data_paths` anchors the returned paths to the resolved
        # model *directory* -- not the directory of the resolved model, which
        # differs when the model itself is a symlink into another directory.
        model_dir = input_model.parent.resolve()
        for external_data_path in external_data_paths:
            relative = external_data_path.relative_to(model_dir)
            self._external_data_sha256[str(relative)] = file_sha256(
                external_data_path
            )
            for directory in (self.intermediate_outputs_dir, self.output_dir):
                dest = directory / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(external_data_path, dest)
        if self._input_file_type == InputFileType.IR:
            weights = self.config.input_bin
            assert weights is not None
            self._external_data_sha256[weights.name] = file_sha256(weights)
            shutil.copy(
                weights,
                (
                    self.intermediate_outputs_dir
                    / sanitize_net_name(weights.stem)
                ).with_suffix(".bin"),
            )
        self._input_model = (
            self.intermediate_outputs_dir / sanitized_model_name
        )

        if (
            self._onnx_simplification
            and self._input_file_type == InputFileType.ONNX
        ):
            self._input_model = self._simplify_onnx(self._onnx_simplification)

        self._disable_calibration = self.config.get_platform_config(
            self.platform
        ).disable_calibration

        if self.platform == Platform.RVC2 or (
            self.platform == Platform.RVC2NG and self._disable_calibration
        ):
            return
        if self._disable_calibration:
            logger.warning("Calibration has been disabled.")
            logger.warning("The quantization step will be skipped.")
        else:
            self._prepare_random_calibration_data()

    @property
    def inference_model_path(self) -> Path:
        """The path of the model to run inference with.

        Raises:
            ValueError: If the export has not been run yet, so no such
                model exists.

        """
        if self._inference_model_path is None:  # pragma: no cover
            raise ValueError(
                "Inference model path not yet set. Export must be run first."
            )
        return self._inference_model_path

    @property
    def inputs(self) -> dict[str, InputConfig]:
        """The configured inputs, keyed by input name.

        `MultiStageExporter` reads them to resolve a linked calibration,
        so every exporter must provide them.
        """
        return self._inputs

    @property
    def model_name(self) -> str:
        """The sanitized name of the input model, without a suffix.

        `MultiStageExporter` uses it to name the calibration directory
        of a linked stage.
        """
        return self._model_name

    @abstractmethod
    def exporter_buildinfo(self) -> Params:
        """Describe the platform-specific side of the conversion.

        Returns:
            Whatever the platform records about the tools it used,
            merged into ``buildinfo.json`` by `run`.

        """

    @abstractmethod
    def export(self) -> Path:
        """Convert the model with the platform's toolchain.

        Returns:
            Path of the converted model, still under its intermediate
            name.

        """

    def run(self) -> Path:
        """Convert the model and finish the output directory.

        Runs `export`, renames its result after the original model,
        drops the intermediate outputs unless they are to be kept, and
        records the converter revision, original input checksums and
        toolchain details in ``buildinfo.json``.

        Returns:
            Path of the converted model in the output directory.

        """
        output_path = self.export()
        new_output_path = self.output_dir / Path(
            self._original_model_name
        ).with_suffix(output_path.suffix)
        shutil.move(
            str(output_path),
            new_output_path,
        )
        if self._inference_model_path == output_path:
            self._inference_model_path = new_output_path

        if not self._keep_intermediate_outputs:  # pragma: no cover
            shutil.rmtree(self.intermediate_outputs_dir)

        buildinfo: Params = {
            "cmd_info": self._cmd_info,
            "modelconverter_version": version("modelconv"),
            "modelconverter_revision": os.getenv("MODELCONVERTER_REVISION")
            or git_revision(Path(__file__).resolve().parents[2]),
            "source_model_sha256": self._source_model_sha256,
            **self.exporter_buildinfo(),
        }
        if self._external_data_sha256:
            buildinfo["external_data_sha256"] = self._external_data_sha256

        with (self.output_dir / "buildinfo.json").open("w") as f:
            json.dump(buildinfo, f, indent=4)

        return new_output_path

    def _validate_requested_preprocessing(self) -> list[str]:
        """Validate requested preprocessing and return affected input names."""
        requested_inputs: list[str] = []
        for inp in self._inputs.values():
            if not inp.requires_input_preprocessing():
                continue
            requested_inputs.append(inp.name)
            try:
                inp.validate_preprocessing()
            except ValueError as error:
                raise ModelconverterException(str(error)) from error
        return requested_inputs

    def _simplify_onnx(
        self, backend: Literal["onnxsim", "onnxslim"]
    ) -> Path:  # pragma: no cover
        """Simplify the staged ONNX model.

        A missing backend, a failed simplification or a simplified model
        that does not check out are all only warned about, leaving the
        model as it was.

        Args:
            backend: Package that simplifies the model.

        Returns:
            Path of the simplified model, or the path of the staged
            model if the simplification did not happen.

        """
        logger.info("Simplifying ONNX.")
        try:
            if backend == "onnxsim":
                from onnxsim import simplify

                logger.info("Using `onnxsim` for simplification.")
            else:
                from onnxslim import slim

                logger.info("Using `onnxslim` for simplification.")

                def simplify(model: str) -> tuple[onnx.ModelProto, bool]:
                    slimmed = slim(onnx.load(model))
                    assert isinstance(slimmed, onnx.ModelProto)
                    return slimmed, True

        except ImportError:
            logger.warning(
                f"`{backend}` not installed, proceeding without simplification."
                f"Please install it using `pip install {backend}`."
            )
            return self._input_model

        try:
            onnx_sim, check = simplify(str(self._input_model))
        except Exception as e:  # pragma: no cover
            logger.warning(
                f"Failed to simplify ONNX: {e}. Proceeding without simplification."
            )
            return self._input_model
        if not check:  # pragma: no cover
            logger.warning(
                "Provided ONNX could not be simplified. "
                "Proceeding without simplification."
            )
            return self._input_model
        logger.info("ONNX successfully simplified.")
        onnx_sim_path = self._attach_suffix(
            self._input_model, "simplified.onnx"
        )
        logger.info(f"Saving simplified ONNX to {onnx_sim_path}")
        save_onnx_model(
            onnx_sim,
            onnx_sim_path,
            save_as_external_data=has_external_data(self._input_model),
            location=f"{onnx_sim_path.name}_data",
        )
        return onnx_sim_path

    def _read_img_dir(self, path: Path, max_images: int) -> list[Path]:
        """Collect the calibration images from a directory.

        If the directory holds no images, the error is logged and the
        process exits.

        Args:
            path: Directory to read the calibration images from.
            max_images: How many of the images to use. A negative value
                means all of them.

        Returns:
            Paths of the images to calibrate with, sorted by file name.

        """
        imgs = read_calib_dir(path)
        if not imgs:
            exit_with(FileNotFoundError(f"No images found in {path}"))
        imgs = sorted(imgs, key=lambda x: x.name)
        if max_images >= 0:
            logger.info(
                f"Using [{max_images}/{len(imgs)}] images for calibration."
            )
            imgs = imgs[:max_images]
        return imgs

    def _calibration_samples(self) -> Iterator[tuple[CalibrationEntry, ...]]:
        """Pair inputs by sorted filename position after each sample limit."""
        entries: list[list[CalibrationEntry]] = []
        for inp in self._inputs.values():
            calib = inp.calibration
            assert isinstance(calib, ImageCalibrationConfig)
            if inp.shape is None:
                exit_with(
                    ValueError(f"Input `{inp.name}` has no shape specified.")
                )
            paths = self._read_img_dir(calib.path, calib.max_images)
            entries.append(
                [CalibrationEntry(path, inp, calib) for path in paths]
            )
        if len({len(files) for files in entries}) > 1:
            raise ModelconverterException(
                "Calibration requires the same number of samples for each input."
            )
        return zip(*entries, strict=True)

    def _prepare_random_calibration_data(self) -> None:
        for name, inp in self._inputs.items():
            calib = inp.calibration
            if not isinstance(calib, RandomCalibrationConfig):
                continue
            logger.warning(
                f"Random calibration is being used for input '{name}'."
            )
            dest = self.intermediate_outputs_dir / "random" / name
            dest.mkdir(parents=True)
            if inp.shape is None:  # pragma: no cover
                exit_with(
                    ValueError(
                        f"Random calibration requires shape to be specified for input '{name}'."
                    )
                )

            rng = np.random.default_rng()
            for i in range(calib.max_images):
                arr: npt.NDArray[np.generic] = rng.normal(
                    calib.mean, calib.std, inp.shape
                )
                arr = np.clip(arr, calib.min_value, calib.max_value)
                arr = arr.astype(calib.data_type.as_numpy_dtype())
                _save_random_sample(arr, inp, dest, i)

            calibration = calib.to_image_calibration(dest)
            assert inp.layout is not None
            calibration.mark_generated_from_random(inp.layout)
            self._inputs[name].calibration = calibration

    @staticmethod
    def read_calibration_file(
        inp: InputConfig,
        calib: ImageCalibrationConfig,
        path: Path,
    ) -> tuple[npt.NDArray[np.generic], str]:
        """Load managed calibration data for quantization or linked inference.

        Args:
            inp: Input whose runtime values the file contains.
            calib: Calibration source, including its generated tensor layout.
            path: Image or managed tensor file to load.

        Returns:
            The array with externalized preprocessing applied, and its layout.

        Raises:
            ValueError: If the input has no shape or the file is an opaque
                user tensor that must retain its backend-ready contract.
            ModelconverterException: If a generated tensor's rank does not
                match its recorded layout.
        """
        if inp.shape is None:  # pragma: no cover - validated by each backend
            raise ValueError(
                f"Input shape must be provided for calibration input '{inp.name}'."
            )
        if calib.is_user_tensor(path):
            raise ValueError(
                "User calibration tensors must use read_user_calibration_tensor."
            )

        preprocessing = inp.calibration_preprocessing
        encoding = (
            inp.encoding.to
            if preprocessing is None
            else preprocessing.encoding_to
        )
        array = read_image(
            path,
            inp.shape,
            encoding,
            calib.resize_method,
            data_type=inp.data_type,
            transpose=False,
            layout=inp.layout,
        )

        if path.suffix.lower() not in {".npy", ".raw"}:
            # Image decoding always produces HWC, including a singleton C for
            # grayscale images, independently of the model's tensor layout.
            layout = "HWC"
        else:
            layout = calib.generated_layout
            if len(layout) != array.ndim:
                raise ModelconverterException(
                    f"Generated calibration array with shape "
                    f"{list(array.shape)} cannot use its generation-time "
                    f"layout '{layout}'."
                )
        if preprocessing is not None:
            array = apply_calibration_preprocessing(
                array, preprocessing, layout=layout
            )
        return array, layout

    @staticmethod
    def _attach_suffix(path: PathType, suffix: str) -> Path:
        return Path(str(Path(path).with_suffix("")) + f"-{suffix.lstrip('-')}")

    def _optimize_onnx(self, *, skip_optimization: bool = False) -> None:
        """Replace the input model with its optimized form.

        The optimized model is kept only when its outputs match those
        of the original. A failed optimization keeps the original.

        Args:
            skip_optimization: Skip the graph optimization that
                `ONNXModifier` runs when it loads and exports the model.
        """
        onnx_modifier = ONNXModifier(
            model_path=self._input_model,
            output_path=self._attach_suffix(
                self._input_model, "modified_optimized.onnx"
            ),
            skip_optimization=skip_optimization,
        )

        try:
            if (
                onnx_modifier.modify_onnx(
                    **self._onnx_optimizations.model_dump()
                )
                and onnx_modifier.compare_outputs()
            ):
                logger.info(
                    f"ONNX model has been optimized for {self.platform.name}."
                )
                shutil.move(onnx_modifier.output_path, self._input_model)
        except Exception as e:  # pragma: no cover
            logger.warning(
                f"Failed to optimize ONNX model: {e}. "
                "Proceeding with unoptimized model."
            )
        finally:
            if onnx_modifier.output_path.exists():  # pragma: no cover
                onnx_modifier.output_path.unlink()

    @staticmethod
    def _add_args(
        args: list[str], new_args: list[str], index: int = 0
    ) -> None:
        if new_args[index] not in args:
            args.extend(new_args)

    def _subprocess_run(
        self, args: list[str], meta_name: str
    ) -> SubprocessResult:
        result = subprocess_run(args)
        self._cmd_info[meta_name] = [str(arg) for arg in args]
        return result

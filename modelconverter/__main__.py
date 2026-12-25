"""Entry point of the ``modelconverter`` command-line interface.

Defines the commands the CLI exposes: converting a model for a platform,
running inference, benchmarking and analyzing it on a device,
visualizing the analysis, packaging a model into an NN Archive, opening
a shell in a platform's container and managing the cache. The commands
that need the vendor conversion tools -- ``convert``, ``infer`` and
``shell`` -- are re-run inside the Docker image of the requested
platform unless they already run inside one; the others run on the host.
"""

import importlib.metadata
import os
import shutil
import signal
import sys
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from types import FrameType
from typing import Annotated, Literal

from cyclopts import App, Group, Parameter
from loguru import logger
from luxonis_ml.nn_archive import ArchiveGenerator
from luxonis_ml.nn_archive.config_building_blocks import PreprocessingBlock
from luxonis_ml.telemetry import Telemetry
from luxonis_ml.typing import ParamValue
from luxonis_ml.utils import LuxonisFileSystem, setup_logging
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm
from rich.table import Table

from modelconverter.cli import (
    display_output_path,
    extract_preprocessing,
    get_configs,
    get_output_dir_name,
    init_dirs,
    resolve_output_dir,
)
from modelconverter.platforms import (
    get_analyzer,
    get_benchmark,
    get_exporter,
    get_inferer,
    get_visualizer,
)
from modelconverter.platforms.base_benchmark import Configuration
from modelconverter.platforms.base_exporter import Exporter
from modelconverter.platforms.multistage_exporter import MultiStageExporter
from modelconverter.utils import (
    ModelconverterException,
    PreprocessingEmbeddingError,
    archive_from_model,
    default_archive_input_type,
    docker_build,
    docker_exec,
    get_default_tool_version,
    get_local_docker_image,
    in_docker,
    resolve_path,
    upload_to_remote,
)
from modelconverter.utils.config import Config, SingleStageConfig
from modelconverter.utils.constants import (
    CONVERSION_MARKER,
    MODELS_DIR,
    get_cache_dir,
)
from modelconverter.utils.general import (
    dir_stats,
    human_size,
    parse_size,
    sanitize_net_name,
)
from modelconverter.utils.input_staging import (
    cache_budget,
    cache_is_in_use,
    path_flags_for,
    stage_inputs,
)
from modelconverter.utils.nn_archive import generate_archive
from modelconverter.utils.telemetry import (
    COMMAND_EVENT,
    CONFIGURED_EVENT,
    CONVERSION_RUN_ID_ENV_VAR,
    RESULT_EVENT,
    ArchiveOutputMode,
    CommandResult,
    ConfigSource,
    ConversionPhase,
    FailureReason,
    TelemetryFlowStep,
    build_command_properties,
    build_conversion_result_properties,
    build_conversion_summary,
    build_flow_properties,
    command_failure_reason_from_exception,
    command_result_from_exception,
    detect_config_source,
    get_component_telemetry,
    get_conversion_run_id,
    peak_ram_usage_bytes,
    resolve_tool_version,
    runtime_failure_reason_from_exception,
)
from modelconverter.utils.types import Platform, is_rvc2ng_model

CLIPlatform = Annotated[Platform, Parameter(name_transform=str.lower)]

app = App(
    name="Modelconverter",
    version=lambda: (
        f"ModelConverter v{importlib.metadata.version('modelconv')}"
    ),
)

app.meta.group_parameters = Group("Global Parameters", sort_key=0)
app["--help"].group = app.meta.group_parameters
app["--version"].group = app.meta.group_parameters

docker_parameters = Group.create_ordered(
    "Docker Parameters", help="Global parameters for all docker commands"
)
docker_commands = Group.create_ordered("Docker Commands")
device_commands = Group.create_ordered("Device Commands")


@contextmanager
def catch_exceptions() -> Generator[None, None, None]:
    """Log any exception raised in the block and exit.

    Exits with status 1 for a ``ModelconverterException`` and with
    status 2 for any other exception.
    """
    try:
        yield
    except ModelconverterException:
        logger.exception("Encountered an exception in the conversion process!")
        sys.exit(1)
    except Exception:
        logger.exception("Encountered an unexpected error!")
        sys.exit(2)


def _exit_on_signal(signum: int, _frame: FrameType | None) -> None:
    """Exit with status 130 when the conversion receives a signal."""
    logger.error(f"{signal.Signals(signum).name} received, exiting...")
    sys.exit(130)


def _inline_model_path(
    platform: Platform, path: str | None, overrides: list[str]
) -> tuple[str | None, list[str]]:
    """Turn a standalone model file into ``input_model`` overrides.

    Returns:
        The path that is left for `get_configs`, ``None`` once the model
        went into the overrides, and the overrides.

    Raises:
        ValueError: If ``path`` names an OpenVINO IR file (``.xml`` or
            ``.bin``) and ``platform`` is neither RVC2 nor RVC3.
    """
    if path is None:
        return None, overrides
    model = Path(path)
    if is_rvc2ng_model(model):
        raise ValueError(
            "This is a compiled RVC2NG model. Convert the source ONNX instead."
        )
    if model.suffix in {".xml", ".bin"} and platform not in {
        Platform.RVC2,
        Platform.RVC3,
    }:
        raise ValueError(
            f"OpenVINO IR format is not supported for platform {platform.name}."
        )
    if model.suffix == ".xml":
        bin_path = str(model.with_suffix(".bin"))
        return None, ["input_bin", bin_path, "input_model", path, *overrides]
    if model.suffix == ".bin":
        xml_path = str(model.with_suffix(".xml"))
        return None, ["input_model", xml_path, "input_bin", path, *overrides]
    if model.suffix in {".onnx", ".dlc", ".tflite"}:
        return None, ["input_model", path, *overrides]
    return path, overrides


def _validate_inputs(cfg: Config) -> None:
    """Check the preprocessing or the input contract of every input."""
    try:
        for stage in cfg.stages.values():
            for inp in stage.inputs:
                if inp.requires_input_preprocessing():
                    inp.validate_preprocessing()
                else:
                    inp.validate_input_contract()
    except ValueError as error:
        raise ModelconverterException(str(error)) from error


def _conversion_result(
    caught_exc: BaseException | None, failure_reason: FailureReason | None
) -> CommandResult:
    """Classify how a conversion ended."""
    if caught_exc is None:
        return CommandResult.SUCCESS
    if failure_reason is FailureReason.USER_INTERRUPT:
        return CommandResult.INTERRUPTED
    return CommandResult.FAILED


@dataclass
class _ConversionRecord:
    """The telemetry state of one ``convert`` run.

    ``summary`` stays ``None`` until the configuration is resolved.
    """

    telemetry: Telemetry
    run_id: str
    platform: Platform
    start: float
    conversion_start: float | None = None
    summary: dict[str, ParamValue] | None = None
    configuration_captured: bool = False
    output_artifact_count: int | None = None
    uploaded_output: bool = False
    uploaded_intermediate_outputs: bool = False
    phase: ConversionPhase = ConversionPhase.CONFIGURATION

    def capture_configuration(self) -> None:
        """Send the configuration event once, after the summary exists."""
        if self.summary is None or self.configuration_captured:
            return
        self.telemetry.capture(
            CONFIGURED_EVENT,
            self.summary,
            include_system_metadata=True,
            distinct_id=self.run_id,
        )
        self.configuration_captured = True

    def capture_result(self, caught_exc: BaseException | None) -> None:
        """Log the resource usage and send the result event."""
        peak_ram_bytes = peak_ram_usage_bytes()
        logger.info(f"Peak RAM usage: {peak_ram_bytes / (1024 * 1024):.2f} MB")
        elapsed = time.monotonic() - self.start
        logger.info(f"Conversion finished in {elapsed:.2f} seconds")
        failure_reason = runtime_failure_reason_from_exception(
            caught_exc, phase=self.phase
        )
        if self.summary is None:
            # Pre-rename telemetry key, kept for analytics continuity (see
            # telemetry.py).
            properties: dict[str, ParamValue] = {"target": self.platform.value}
        else:
            properties = {
                key: value
                for key, value in self.summary.items()
                if key != "flow_step"
            }
        duration = time.monotonic() - (self.conversion_start or self.start)
        properties |= build_conversion_result_properties(
            result=_conversion_result(caught_exc, failure_reason),
            failure_reason=failure_reason,
            duration_ms=int(duration * 1000),
            output_artifact_count=self.output_artifact_count,
            uploaded_output=self.uploaded_output,
            uploaded_intermediate_outputs=self.uploaded_intermediate_outputs,
            peak_ram_bytes=peak_ram_bytes,
        )
        self.telemetry.capture(
            RESULT_EVENT,
            build_flow_properties(
                self.run_id, TelemetryFlowStep.RESULT_RECORDED, properties
            ),
            include_system_metadata=True,
            distinct_id=self.run_id,
        )


@dataclass
class _ConversionPlan:
    """The resolved configuration of one ``convert`` run.

    `extract_preprocessing` clears the inputs in place, so
    ``source_cfg`` keeps an untouched copy for a retry that moves the
    preprocessing into the NN Archive.
    """

    platform: Platform
    cfg: Config
    to: Literal["native", "nn_archive"]
    config_source: ConfigSource
    main_stage_provided: bool
    source_cfg: Config = field(init=False)
    preprocessing: dict[str, PreprocessingBlock] = field(default_factory=dict)
    input_types: dict[str, Literal["raw", "image"]] = field(
        default_factory=dict
    )
    externalized: bool = False

    def __post_init__(self) -> None:
        """Copy the config before any preprocessing leaves it."""
        self.source_cfg = self.cfg.model_copy(deep=True)

    @property
    def is_multistage(self) -> bool:
        """Whether the config has more than one stage."""
        return len(self.cfg.stages) > 1

    def externalize(self) -> None:
        """Move the preprocessing of the source config to the archive."""
        self.cfg = self.source_cfg.model_copy(deep=True)
        stage = next(iter(self.cfg.stages.values()))
        self.input_types = {
            inp.name: default_archive_input_type(is_raw_input=inp.is_raw_input)
            for inp in stage.inputs
        }
        self.cfg, self.preprocessing = extract_preprocessing(self.cfg)
        self.externalized = True

    def fall_back_to_archive(
        self, error: PreprocessingEmbeddingError, output_path: Path
    ) -> bool:
        """Move the preprocessing to the archive when a retry is safe.

        Returns:
            Whether the conversion can run again.
        """
        if self.to != "nn_archive" or self.externalized or self.is_multistage:
            return False
        stage = next(iter(self.source_cfg.stages.values()))
        input_names = [
            inp.name
            for inp in stage.inputs
            if inp.requires_input_preprocessing()
        ]
        if not input_names:
            return False

        self.externalize()
        # The failed attempt may have materialized random calibration in
        # the runtime domain. The retry regenerates it from the pristine
        # configuration.
        shutil.rmtree(output_path / "intermediate_outputs", ignore_errors=True)
        names = ", ".join(input_names)
        logger.warning(
            f"Could not embed preprocessing for input(s) {names}: "
            f"{error}. Falling back to NN Archive preprocessing; the "
            "converted model will not contain these preprocessing "
            "operations."
        )
        return True

    def summary(self, run_id: str) -> dict[str, ParamValue]:
        """Build the configuration telemetry of the current plan."""
        return build_flow_properties(
            run_id,
            TelemetryFlowStep.CONFIGURATION_RESOLVED,
            build_conversion_summary(
                self.cfg,
                platform=self.platform,
                config_source=self.config_source,
                archive_output_mode=ArchiveOutputMode(self.to),
                archive_preprocess=self.externalized,
                main_stage_provided=self.main_stage_provided,
            ),
        )

    def make_exporter(
        self, output_path: Path
    ) -> Exporter | MultiStageExporter:
        """Create the exporter for the current config."""
        if self.is_multistage:
            return MultiStageExporter(
                platform=self.platform, config=self.cfg, output_dir=output_path
            )
        return get_exporter(
            self.platform,
            config=next(iter(self.cfg.stages.values())),
            output_dir=output_path,
        )


def _export(
    plan: _ConversionPlan, output_path: Path, record: _ConversionRecord
) -> tuple[Exporter | MultiStageExporter, list[Path]]:
    """Run the exporter.

    When the preprocessing cannot be embedded into the model, the
    export runs once more with the preprocessing in the NN Archive.

    Returns:
        The exporter that ran and the paths of the models it exported.

    Raises:
        PreprocessingEmbeddingError: If the exporter cannot embed the
            preprocessing and the export cannot fall back to the NN
            Archive.
    """
    record.summary = plan.summary(record.run_id)
    try:
        exporter = plan.make_exporter(output_path)
    except PreprocessingEmbeddingError as error:
        if not plan.fall_back_to_archive(error, output_path):
            raise
        record.summary = plan.summary(record.run_id)
        exporter = plan.make_exporter(output_path)

    record.conversion_start = time.monotonic()
    record.phase = ConversionPhase.CONVERSION
    try:
        out_models = exporter.run()
    except PreprocessingEmbeddingError as error:
        if not plan.fall_back_to_archive(error, output_path):
            raise
        record.summary = plan.summary(record.run_id)
        exporter = plan.make_exporter(output_path)
        out_models = exporter.run()

    if not isinstance(out_models, list):
        out_models = [out_models]
    return exporter, out_models


def _upload_outputs(
    exporter: Exporter | MultiStageExporter,
    out_models: list[Path],
    record: _ConversionRecord,
) -> None:
    """Upload the outputs to the remote URLs that the config names."""
    if isinstance(exporter.config, SingleStageConfig):
        cfg = exporter.config
    else:
        cfg = next(iter(exporter.config.stages.values()))

    upload_url = cfg.output_remote_url
    if upload_url is not None:
        record.phase = ConversionPhase.UPLOAD_OUTPUT
        for model_path in out_models:
            logger.info(f"Uploading {model_path} to {upload_url}")
            upload_to_remote(model_path, upload_url, cfg.put_file_plugin)
        record.uploaded_output = True

    intermediate_url = cfg.intermediate_outputs_remote_url
    if intermediate_url is not None:
        record.phase = ConversionPhase.UPLOAD_INTERMEDIATE
        exporters = (
            exporter.exporters.values()
            if isinstance(exporter, MultiStageExporter)
            else [exporter]
        )
        for stage_exporter in exporters:
            logger.info(
                f"Uploading intermediate outputs to {intermediate_url}"
            )
            upload_to_remote(
                stage_exporter.intermediate_outputs_dir,
                intermediate_url,
                cfg.put_file_plugin,
            )
        record.uploaded_intermediate_outputs = True


def _convert(
    record: _ConversionRecord,
    platform: Platform,
    path: str | None,
    overrides: list[str],
    *,
    output_dir: str | None,
    to: Literal["native", "nn_archive"],
    main_stage: str | None,
    archive_preprocess: bool,
) -> None:
    """Run the conversion that `convert` describes."""
    if archive_preprocess and to != "nn_archive":
        raise ModelconverterException(
            "`--archive-preprocess` requires `--to nn_archive`; native "
            "output cannot store externalized preprocessing."
        )

    main_stage_provided = main_stage is not None
    original_path = path
    path, overrides = _inline_model_path(platform, path, overrides)

    init_dirs()
    cfg, archive_cfg, detected_main_stage = get_configs(
        platform, path, list(overrides)
    )
    main_stage = main_stage or detected_main_stage
    if len(cfg.stages) > 1 and main_stage is None:
        raise ValueError(
            "Main stage name must be provided for multistage models."
        )
    _validate_inputs(cfg)

    plan = _ConversionPlan(
        platform=platform,
        cfg=cfg,
        to=to,
        config_source=detect_config_source(
            original_path, overrides, archive_cfg
        ),
        main_stage_provided=main_stage_provided,
    )
    if archive_preprocess:
        plan.externalize()

    output_path = get_output_dir_name(platform, plan.cfg.name, output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / CONVERSION_MARKER).touch()
    setup_logging(
        file=str(output_path / "modelconverter.log"),
        use_rich=plan.cfg.rich_logging,
    )
    if archive_preprocess:
        logger.info(
            "`--archive-preprocess` was specified; storing input "
            "preprocessing in the NN Archive instead of baking it into "
            "the converted model."
        )

    exporter, out_models = _export(plan, output_path, record)
    record.capture_configuration()
    if to == "nn_archive":
        assert main_stage is not None
        if isinstance(exporter, Exporter):
            inference_model_path = exporter.inference_model_path
        else:
            inference_model_path = exporter.exporters[
                main_stage
            ].inference_model_path
        out_models = [
            generate_archive(
                platform=platform,
                cfg=plan.cfg,
                main_stage=main_stage,
                out_models=out_models,
                output_path=output_path,
                archive_cfg=archive_cfg,
                preprocessing=plan.preprocessing,
                preprocessing_input_types=plan.input_types,
                inference_model_path=inference_model_path,
            )
        ]

    for model_path in out_models:
        logger.info(f"Model exported to {display_output_path(model_path)}")
    record.output_artifact_count = len(out_models)

    _upload_outputs(exporter, out_models, record)
    logger.info("Conversion finished successfully")


@app.command(group=docker_commands)
def convert(
    platform: CLIPlatform,
    /,
    *opts: str,
    path: str | None = None,
    output_dir: str | None = None,
    to: Literal["native", "nn_archive"] = "nn_archive",
    main_stage: str | None = None,
    archive_preprocess: bool = False,
) -> None:
    """Export the model for the specified platform.

    Args:
        platform: The platform to export the model for.
        opts: A list of optional CLI overrides for the configuration
            file.
        path: A URL or a path to the configuration file, NN Archive
            or a standalone model file.
        output_dir: Directory under ``output/`` for all conversion results
            when running through Docker. Defaults to
            ``<name>_to_<platform>_<YYYY_MM_DD_HH_MM_SS>`` (UTC),
            with the package name sanitized for the directory.
        to: Whether to export the model to a simple model file or a
            Luxonis NN Archive.
        main_stage: Name of the stage with the main model.
            Only needed for multistage configs and when converting to
            NN Archive. When converting from NN Archive, the main stage
            uses ``model.metadata.name``; postprocessor stages use their
            model filenames without the suffix. The package ``name``
            does not rename archive stages.
        archive_preprocess: Force preprocessing into NN Archive metadata
            instead of embedding it in the model. Only valid with
            ``to="nn_archive"``. Without this option, preprocessing is first
            embedded when possible and otherwise falls back to archive
            metadata for NN Archive output.

    Raises:
        SystemExit: If the conversion fails or is interrupted. The exit
            status is 130 on Ctrl-C or ``SIGTERM``, 1 on a
            ``ModelconverterException`` and 2 on any other
            ``Exception``. A ``SystemExit`` from the conversion itself
            keeps its own status.

    """
    signal.signal(signal.SIGTERM, _exit_on_signal)

    if output_dir is not None:
        output_dir = sanitize_net_name(output_dir)
    record = _ConversionRecord(
        start=time.monotonic(),
        telemetry=get_component_telemetry(),
        run_id=get_conversion_run_id(),
        platform=platform,
    )
    caught_exc: BaseException | None = None

    try:
        _convert(
            record,
            platform,
            path,
            list(opts),
            output_dir=output_dir,
            to=to,
            main_stage=main_stage,
            archive_preprocess=archive_preprocess,
        )
    except KeyboardInterrupt as exc:
        caught_exc = exc
        logger.error("Keyboard interrupt received, exiting...")
        raise SystemExit(130) from exc
    except SystemExit as exc:
        caught_exc = exc
        raise
    except ModelconverterException as exc:
        caught_exc = exc
        logger.exception("Encountered an exception in the conversion process!")
        raise SystemExit(1) from exc
    except Exception as exc:
        caught_exc = exc
        logger.exception("Encountered an unexpected error!")
        raise SystemExit(2) from exc
    finally:
        record.capture_configuration()
        record.capture_result(caught_exc)
        os.environ.pop(CONVERSION_RUN_ID_ENV_VAR, None)


@app.command(group=docker_commands)
def infer(
    platform: CLIPlatform,
    /,
    *opts: str,
    model_path: str,
    input_path: Path,
    output_dir: str,
    config: str | None = None,
    path: str | None = None,
    stage: str | None = None,
) -> None:
    """Run a converted model locally and save each output as a ``.npy`` file.

    RVC2, RVC2NG and RVC4 run inside their Docker images without a
    connected device.

    Args:
        platform: The platform the model was converted for.
        opts: A list of optional CLI overrides for the configuration
            file.
        model_path: Path or URL to the converted model. Use the OpenVINO
            ``.xml`` with its ``.bin`` weights for RVC2, the native ``.bin`` for
            RVC2NG, or the ``.dlc`` for RVC4.
        input_path: Path to the directory with data for inference.
            The directory must contain one subdirectory per input, named
            the same as the input. The files may be images, ``.npy``
            arrays or ``.raw`` buffers.
        output_dir: Name of the directory where the inference results
            will be saved.
        config: A URL or a path to the configuration file.
        path: An alias for ``config``. Deprecated.
        stage: Name of the stage to run. Only needed for multistage
            configs. If not provided, the first stage will be used.

    """
    if path is not None:
        config = path
    with catch_exceptions():
        mult_cfg, _, _ = get_configs(platform, str(config), list(opts))
        cfg = mult_cfg.get_stage_config(stage)
        output_path = resolve_output_dir(output_dir)
        setup_logging(
            file=str(output_path.parent / f"{output_path.name}.log"),
            use_rich=mult_cfg.rich_logging,
        )
        logger.info("Starting inference")
        get_inferer(platform, model_path, input_path, output_path, cfg).run()


@app.command(group=docker_commands)
def shell(
    platform: CLIPlatform,
    /,
    *,
    command: Annotated[str | None, Parameter(name=["-c", "--command"])] = None,
) -> None:
    """Boot up a shell inside a docker container for the specified
    platform.

    Args:
        platform: The platform.
        command: The command to run in the shell. If not provided, a
            bash shell is started. If you want to run a command with
            arguments, use quotes around the command.

    """
    args = ["bash"]
    if command is not None:
        args.extend(["-c", command])
    os.execle("/bin/bash", *args, os.environ)  # noqa: S606


_dai_benchmark_option = Parameter(group=["RVC2", "RVC2NG", "RVC4"])
_native_benchmark_option = Parameter(group=["RVC2NG", "RVC4"])


@app.meta.command(group=device_commands)
def benchmark(
    platform: CLIPlatform,
    /,
    *,
    model_path: str,
    full: bool = False,
    save: bool = False,
    repetitions: Annotated[int, _dai_benchmark_option] = 10,
    benchmark_time: Annotated[int, _dai_benchmark_option] = 20,
    input_fps: Annotated[float, _dai_benchmark_option] = -1.0,
    num_threads: Annotated[int, _dai_benchmark_option] = 2,
    num_messages: Annotated[int, _dai_benchmark_option] = 50,
    requests: Annotated[int, Parameter(group="RVC3")] = 1,
    profile: Annotated[
        Literal[
            "low_balanced",
            "balanced",
            "high_performance",
            "sustained_high_performance",
            "burst",
            "low_power_saver",
            "power_saver",
            "high_power_saver",
            "extreme_power_saver",
            "system_settings",
        ],
        Parameter(group="RVC4"),
    ] = "balanced",
    runtime: Annotated[Literal["dsp", "cpu"], Parameter(group="RVC4")] = "dsp",
    num_images: Annotated[int, _native_benchmark_option] = 500,
    device_ip: Annotated[str | None, _native_benchmark_option] = None,
    device_id: Annotated[str | None, Parameter(group="RVC4")] = None,
    dai_benchmark: Annotated[bool, _native_benchmark_option] = True,
    device_monitor: Annotated[bool, Parameter(group="RVC4")] = True,
) -> None:
    """Run benchmark on the specified platform.

    Args:
        platform: The platform to run the benchmark on.
        model_path: A URL or a path to the model file.
        full: If ``True``, runs the full benchmark using all
            configurations.
        save: If ``True``, saves the benchmark results to a file.
        repetitions: The number of repetitions to perform. Only relevant
            for DAI benchmark.
        benchmark_time: The duration in seconds for time-based
            benchmarking (overrides repetitions).
        input_fps: Rate at which inputs are sent by the DAI
            benchmark. Use ``-1`` for no limit.
        num_threads: The number of threads to use for inference. Only
            relevant for DAI benchmark.
        num_messages: The number of messages to measure for each report.
            Only relevant for DAI benchmark.
        requests: The number of requests to perform.
        profile: The SNPE profile to use for inference.
        runtime: The SNPE runtime to use for inference (dsp or cpu).
        num_images: Measured inferences for DMP or images for SNPE.
            DMP runs one extra warmup inference.
        device_ip: Device IP address. Required for native RVC2NG over
            SSH. DepthAI selects a device automatically if you omit the IP
            and device ID. On RVC4, ``device_id`` takes precedence.
        device_id: The unique ID of the device to run the benchmark on.
            Interchangeable with ``device_ip``. If neither is given, DAI
            selects the default device. If both are given, ``device_id``
            takes precedence.
        dai_benchmark: Use DepthAI by default. Disable to run DMP on
            RVC2NG or SNPE on RVC4.
        device_monitor: Whether to monitor the device performance during
            benchmarking and include it in the results. Only relevant
            for RVC4.

    """
    if platform is Platform.RVC3:
        kwargs: Configuration = {
            "requests": requests,
        }
    else:
        kwargs = {
            "repetitions": repetitions,
            "benchmark_time": benchmark_time,
            "input_fps": input_fps,
            "num_threads": num_threads,
            "num_messages": num_messages,
        }
        if platform in {Platform.RVC2NG, Platform.RVC4}:
            kwargs |= {
                "num_images": num_images,
                "dai_benchmark": dai_benchmark,
                "device_ip": device_ip,
            }
        if platform is Platform.RVC4:
            kwargs |= {
                "profile": profile,
                "runtime": runtime,
                "device_id": device_id,
                "device_monitor": device_monitor,
            }
    get_benchmark(platform, model_path).run(full=full, save=save, **kwargs)


def _image_dirs_by_input(
    image_dirs: list[str], image_subset: int | None
) -> dict[str, str]:
    """Check the analysis arguments and pair each input with its images.

    Args:
        image_dirs: One image directory, or input names and image
            directories in turn.
        image_subset: The number of files to analyze per directory.

    Returns:
        The image directory of each input, keyed by input name. A single
        directory is keyed by ``"default"``.

    Raises:
        ValueError: If ``image_subset`` is given and not positive, or if
            the input names and the directories do not come in pairs.

    """
    if image_subset is not None and image_subset <= 0:
        raise ValueError("image_subset must be a positive integer.")
    if len(image_dirs) == 1:
        return {"default": image_dirs[0]}
    if len(image_dirs) % 2 != 0:
        raise ValueError(
            "Please supply the same amount of model input names and test image directories."
        )
    return {
        image_dirs[i]: image_dirs[i + 1] for i in range(0, len(image_dirs), 2)
    }


@app.meta.command(group=device_commands)
def analyze(
    *,
    device_ip: str | None = None,
    device_id: str | None = None,
    dlc_model_path: str,
    onnx_model_path: str,
    image_subset: int | None = None,
    image_dirs: Annotated[
        list[str], Parameter(negative_iterable=[], consume_multiple=True)
    ],
    analyze_outputs: bool = True,
    analyze_cycles: bool = True,
) -> None:
    """Run layer and cycle analysis on the specified DLC model.

    Requires the RVC4 device to be connected and accessible using
    the ``adb`` command.

    Args:
        device_ip: IP address of the device to run the analysis on.
            Interchangeable with ``device_id``. If neither is given, ADB
            selects the first connected device. If both are given,
            ``device_id`` takes precedence.
        device_id: The unique ID of the device to run the analysis on.
            Interchangeable with ``device_ip``. If neither is given, ADB
            selects the first connected device. If both are given,
            ``device_id`` takes precedence.
        dlc_model_path: The path to the DLC model file.
        onnx_model_path: The path to the corresponding ONNX model file
            that was used for converting to DLC.
        image_subset: If provided, limit analysis to the first N
            supported input files per input directory.
        image_dirs: A list of names and paths to directories with images
            for each input of the model.
        analyze_outputs: Whether to analyze the layer outputs.
        analyze_cycles: Whether to analyze the layer cycles.

    """
    with catch_exceptions():
        logger.info("Starting analysis")
        image_dirs_dict = _image_dirs_by_input(image_dirs, image_subset)
        analyzer = get_analyzer(
            Platform.RVC4,
            device_ip,
            device_id,
            dlc_model_path,
            image_dirs_dict,
            image_subset=image_subset,
        )
        if analyze_outputs:
            logger.info("Analyzing layer outputs")
            analyzer.analyze_layer_outputs(
                resolve_path(onnx_model_path, Path.cwd())
            )
        if analyze_cycles:
            logger.info("Analyzing layer cycles")
            analyzer.analyze_layer_cycles()
        logger.info("Analysis finished successfully")


@app.meta.command
def visualize(dir_path: str) -> None:
    """Visualize the analysis results.

    Args:
        dir_path: The path to the directory holding the analysis CSV
            files. The analyzer writes them to
            ``output/analysis/<model_name>``.

    """
    get_visualizer(Platform.RVC4, dir_path).visualize()


@app.meta.command
def archive(
    path: str,
    *,
    save_path: str | None = None,
    put_file_plugin: str | None = None,
) -> None:
    """Convert a model file to a Luxonis NN Archive.

    Args:
        path: A URL or a path to the model file.
        save_path: Path or URL to save the archive to. By default, it is
            saved to the current directory under the name of the model.
        put_file_plugin: The name of the plugin to use for uploading the
            file.

    """
    model_path = resolve_path(path, MODELS_DIR)
    cfg = archive_from_model(model_path)
    save_path = save_path or f"{cfg.model.metadata.name}.tar.xz"
    if save_path.endswith("tar.xz"):
        compression = "xz"
    elif save_path.endswith("tar.gz"):
        compression = "gz"
    elif save_path.endswith("tar.bz2"):
        compression = "bz2"
    else:
        compression = "xz"

    if not save_path.endswith(f".tar.{compression}"):
        save_path += f"/{cfg.model.metadata.name}.tar.{compression}"
    archive_name = save_path.split("/")[-1]
    protocol = LuxonisFileSystem.get_protocol(save_path)
    if protocol != "file":
        archive_save_path = "./"
    else:
        archive_save_path = str(Path(save_path).parent)
    archive_save_path = ArchiveGenerator(
        archive_name=archive_name,
        save_path=archive_save_path,
        compression=compression,
        cfg_dict=cfg.model_dump(),
        executables_paths=[str(model_path)],
    ).make_archive()

    if protocol != "file":
        upload_to_remote(archive_save_path, save_path, put_file_plugin)
        Path(archive_save_path).unlink()
        logger.info(f"Archive uploaded to {save_path}")
    else:
        logger.info(f"Archive saved to {save_path}")


cache_app = App(
    name="cache",
    help="Manage the hidden modelconverter cache "
    "(staged inputs and remote downloads).",
)
app.meta.command(cache_app)


_CACHE_SUBDIR_DESCRIPTIONS = {
    "inputs": "Staged input files",
    "models": "Downloaded models",
    "calibration_data": "Calibration datasets",
    "misc": "Miscellaneous downloads",
    "configs": "Configuration files",
}


def _cache_entries(root: Path) -> list[Path] | None:
    """Return the cache's top-level entries, or ``None`` if the cache
    root itself cannot be read.

    A container killed before its entrypoint could chown the mounts back
    can leave the cache root owned by another user, which is precisely
    the situation these commands exist to report on and recover from.
    """
    if not root.exists():
        return []
    try:
        return sorted(root.iterdir(), key=lambda p: p.name)
    except OSError:
        return None


@cache_app.command(name="info", sort_key=0)
def cache_info() -> None:
    """Report the location and disk usage of the modelconverter
    cache.
    """
    console = Console()
    root = get_cache_dir()

    entries = _cache_entries(root)
    if entries is None:
        console.print(
            Panel(
                f"The cache at [cyan]{root}[/] cannot be read. It is owned "
                "by another user, most likely written by a container that "
                "was killed before it could hand it back.\nRemove it with "
                f"[bold]sudo rm -rf {root}[/].",
                title="[bold]ModelConverter cache[/]",
                border_style="yellow",
                expand=False,
            )
        )
        return

    if not entries:
        console.print(
            Panel(
                f"The cache is empty.\nLocation: [cyan]{root}[/]",
                title="[bold]ModelConverter cache[/]",
                border_style="cyan",
                expand=False,
            )
        )
        return

    table = Table(box=box.SIMPLE_HEAD, expand=False, pad_edge=False)
    table.add_column("Directory", style="cyan", no_wrap=True)
    table.add_column("Contents", style="dim")
    table.add_column("Files", justify="right", style="magenta")
    table.add_column("Size", justify="right", style="green")

    total_size = 0
    total_files = 0
    for entry in entries:
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            size, count = dir_stats(entry)
            description = _CACHE_SUBDIR_DESCRIPTIONS.get(entry.name, "")
        else:
            try:
                size, count = entry.stat().st_size, 1
            except OSError:
                size, count = 0, 1
            description = ""
        total_size += size
        total_files += count
        table.add_row(entry.name, description, str(count), human_size(size))

    table.add_section()
    table.add_row(
        "[bold]Total[/]",
        "",
        f"[bold]{total_files}[/]",
        f"[bold]{human_size(total_size)}[/]",
    )

    budget = cache_budget()
    if budget:
        table.add_row(
            "[dim]Budget[/]",
            "[dim]MODELCONVERTER_CACHE_MAX_SIZE[/]",
            "",
            f"[dim]{human_size(budget)}[/]",
        )

    console.print(
        Panel(
            table,
            title="[bold]ModelConverter cache[/]",
            subtitle=f"[dim]{root}[/]",
            border_style="cyan",
            expand=False,
        )
    )


def _refuse_while_in_use(console: Console, root: Path) -> bool:
    """Whether a running conversion still needs the cache.

    The cache is bind-mounted into every running container, so emptying it
    would pull the staged inputs -- and the downloads the container writes
    as it runs -- out from under a conversion that is still using them.

    Returns:
        ``True`` if a live process still uses the cache, after printing
        a notice to ``console``; ``False`` otherwise.
    """
    if not cache_is_in_use():
        return False
    console.print(
        f"Not clearing [cyan]{root}[/]: it is still in use by a running "
        "conversion. Wait for it to finish and try again."
    )
    return True


def _confirm(question: str) -> bool:
    """Ask ``question``, treating anything but an answer as a decline.

    Piped or closed stdin (a CI step, ``</dev/null``) makes ``input()``
    raise ``EOFError``, and Ctrl-C at the prompt raises
    ``KeyboardInterrupt``. A destructive command must not abort with a
    traceback on either, nor read silence for consent nobody gave.

    Returns:
        ``True`` if the user answers yes; ``False`` on no, on closed
        stdin or on Ctrl-C.
    """
    try:
        return Confirm.ask(question)
    except (EOFError, KeyboardInterrupt):
        return False


@cache_app.command(name="clean", sort_key=1)
def cache_clean(
    *,
    yes: Annotated[
        bool,
        Parameter(
            name="-y",
            negative_bool=[],
        ),
    ] = False,
) -> None:
    """Remove the entire modelconverter cache.

    Args:
        yes: Clear the cache without prompting for confirmation.

    """
    console = Console()
    root = get_cache_dir()
    entries = _cache_entries(root)
    if entries is not None and not entries:
        console.print(f"Cache is already empty ([cyan]{root}[/]).")
        return

    if _refuse_while_in_use(console, root):
        return
    size, _ = dir_stats(root)
    if not yes and not _confirm(
        f"Clear the entire ModelConverter cache at [cyan]{root}[/]?"
    ):
        console.print("Cache clean cancelled.")
        return

    if _refuse_while_in_use(console, root):
        return

    shutil.rmtree(root, ignore_errors=True)
    if root.exists():
        remaining, _ = dir_stats(root)
        console.print(
            f"Cleared what could be removed from [cyan]{root}[/] "
            f"([green]{human_size(size - remaining)}[/] freed, "
            f"[yellow]{human_size(remaining)}[/] left). The remaining "
            "files are owned by another user, most likely written by a "
            "container that was killed before it could hand them back. "
            f"Remove them with [bold]sudo rm -rf {root}[/]."
        )
        return
    console.print(
        f":wastebasket:  Cleared cache at [cyan]{root}[/] "
        f"(freed [green]{human_size(size)}[/])."
    )


def _exec_in_docker(
    command: Callable[..., object],
    tokens: tuple[str, ...],
    platform: Platform,
    *,
    dev: bool,
    gpu: bool,
    tool_version: str | None,
    image: str | None,
    memory: int | None,
    cpus: float | None,
) -> None:
    """Run the command in the Docker image of the platform.

    A ``dev`` image is built first, unless CI already holds it.
    """
    tag = "dev" if dev else "latest"
    if dev:
        version = tool_version or get_default_tool_version(platform.value)
        if not (
            os.getenv("CI") == "true"
            and get_local_docker_image(
                platform.value, bare_tag=tag, version=version, image=image
            )
        ):
            docker_build(
                platform.value, bare_tag=tag, version=version, image=image
            )

    docker_exec(
        platform.value,
        *stage_inputs(list(tokens), path_flags_for(command)),
        bare_tag=tag,
        use_gpu=gpu,
        version=tool_version,
        image=image,
        memory=memory,
        cpus=cpus,
    )


@app.meta.default
def launcher(
    *tokens: Annotated[
        str,
        Parameter(
            show=False,
            allow_leading_hyphen=True,
            json_dict=False,
            json_list=False,
        ),
    ],
    dev: Annotated[bool, Parameter(group=docker_parameters)] = False,
    gpu: Annotated[bool, Parameter(group=docker_parameters)] = True,
    tool_version: Annotated[
        str | None, Parameter(group=docker_parameters)
    ] = None,
    image: Annotated[
        str | None,
        Parameter(["image", "docker-image"], group=docker_parameters),
    ] = None,
    memory: Annotated[str | None, Parameter(group=docker_parameters)] = None,
    cpus: Annotated[float | None, Parameter(group=docker_parameters)] = None,
) -> None:
    """Convert neural network models for Luxonis devices.

    The ``convert``, ``infer`` and ``shell`` commands run in a docker
    container, unless they already run inside one. The other commands
    run on the host.

    Args:
        *tokens: The command and its arguments, parsed by the wrapped
            app.
        dev: If ``True``, builds and runs the platform's ``dev`` image,
            which also mounts the host's sources, tests and
            ``pyproject.toml`` over the ones baked into it.
        gpu: If ``True``, runs the container with the ``nvidia``
            runtime. Only has an effect for the ``hailo`` platform.
        tool_version: Version of the underlying conversion tools to use.
            Available options differ based on the platform.
        image: Full name of the docker image to use. If the name
            includes a tag (e.g. ``:latest``), it will be used as is and
            the ``--tool-version`` argument will be ignored.
        memory: Amount of memory to allocate to the docker container, as
            a number with an optional binary unit: ``4g`` for four
            gibibytes, ``512m``, ``2GiB``, or a bare count of bytes. By
            default, uses all available system memory.
        cpus: Number of CPU cores to allocate to the docker container.
            Can be a fractional number, e.g. ``0.5`` for half a core. By
            default, uses all available CPU cores.

    Raises:
        ValueError: If ``memory`` is not a positive size or ``cpus`` is
            not a positive number.

    """
    command, bound, _ = app.parse_args(tokens)
    platform = bound.arguments.get("platform")

    memory_bytes = parse_size(memory) if memory is not None else None
    if memory_bytes is not None and memory_bytes <= 0:
        raise ValueError("Memory value must be a positive size.")

    if cpus is not None and cpus <= 0:
        raise ValueError("CPUs value must be a positive number.")

    if in_docker():
        command(*bound.args, **bound.kwargs)
        return

    assert platform is not None
    run = partial(
        _exec_in_docker,
        command,
        tokens,
        platform,
        dev=dev,
        gpu=gpu,
        tool_version=tool_version,
        image=image,
        memory=memory_bytes,
        cpus=cpus,
    )
    if getattr(command, "__name__", "") != "convert":
        run()
        return

    command_telemetry = get_component_telemetry()
    previous_conversion_run_id = os.environ.get(CONVERSION_RUN_ID_ENV_VAR)
    conversion_run_id = get_conversion_run_id()
    command_start = time.monotonic()
    caught_exc: BaseException | None = None

    try:
        run()
    except BaseException as exc:
        caught_exc = exc
        raise
    finally:
        try:
            command_telemetry.capture(
                COMMAND_EVENT,
                build_command_properties(
                    conversion_run_id=conversion_run_id,
                    platform=platform,
                    runs_in_docker=True,
                    dev_image=dev,
                    gpu_enabled=gpu,
                    tool_version=resolve_tool_version(
                        platform=platform,
                        tool_version=tool_version,
                        image=image,
                    ),
                    custom_image_provided=image is not None,
                    memory_limit_set=memory is not None,
                    cpu_limit_set=cpus is not None,
                    result=command_result_from_exception(caught_exc),
                    failure_reason=command_failure_reason_from_exception(
                        caught_exc
                    ),
                    duration_ms=int((time.monotonic() - command_start) * 1000),
                ),
                include_system_metadata=True,
                distinct_id=conversion_run_id,
            )
        finally:
            if previous_conversion_run_id is None:
                os.environ.pop(CONVERSION_RUN_ID_ENV_VAR, None)
            else:
                os.environ[CONVERSION_RUN_ID_ENV_VAR] = (
                    previous_conversion_run_id
                )


if __name__ == "__main__":
    app.meta()

"""The DepthAI benchmark pipeline for RVC2, RVC2NG and RVC4.

Benchmark nodes on the device feed one input to the model in a loop and
report the throughput. The latency of one inference comes from the
device logs or the neural network node timings.
"""

import re
from collections.abc import Callable, Iterable
from contextlib import closing
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
import numpy.typing as npt
from luxonis_ml.typing import BaseModelExtraForbid

from modelconverter.platforms.base_benchmark import (
    Configuration,
    Result,
    get_input_fps,
    get_option,
    get_optional_option,
)
from modelconverter.utils import DataType
from modelconverter.utils.log_latency import parse_inference_latency
from modelconverter.utils.progress_handler import create_progress_handler

if TYPE_CHECKING:
    import depthai as dai

NetworkSetup: TypeAlias = tuple[
    "dai.NNData", Callable[["dai.node.NeuralNetwork"], None]
]


DAI_DEFAULTS: Configuration = {
    "repetitions": 10,
    "benchmark_time": 20,
    "input_fps": -1.0,
    "num_messages": 50,
    "num_threads": 2,
}


def dai_thread_sweep() -> list[Configuration]:
    """Return the thread counts for a full RVC2 or RVC2NG benchmark."""
    return [{"num_threads": count} for count in (1, 2, 3)]


def benchmark_dai_model(
    configuration: Configuration,
    *,
    platform: str,
    prepare_network: Callable[["dai.Device"], NetworkSetup],
    latency_pattern: re.Pattern[str] | None = None,
) -> Result:
    """Open the device and run the DepthAI pipeline for an RVC2 or RVC2NG model.

    The platform supplies input tensors and a function that loads the network.
    Without a log pattern, latency comes from NN node timings.

    Returns:
        Throughput in FPS and latency in milliseconds, or ``"N/A"`` for
        latency if no timing samples were available.

    Raises:
        RuntimeError: The installed DepthAI build lacks platform support.
        ValueError: The connected device uses a different platform.
    """
    import depthai as dai

    if not hasattr(dai.Platform, platform):
        raise RuntimeError(f"Install a DepthAI build with {platform} support.")
    ip = get_optional_option(configuration, "device_ip", str)
    with closing(
        dai.Device(dai.DeviceInfo(ip)) if ip else dai.Device()
    ) as device:
        if device.getPlatform().name != platform:
            raise ValueError(
                f"Found {device.getPlatformAsString()}, expected {platform} platform."
            )
        input_data, configure_network = prepare_network(device)
        return run_dai_benchmark(
            device,
            input_data,
            configure_network,
            latency_pattern=latency_pattern,
            log_level=dai.LogLevel.TRACE
            if latency_pattern
            else dai.LogLevel.WARN,
            repetitions=get_option(configuration, "repetitions", int),
            num_messages=get_option(configuration, "num_messages", int),
            num_threads=get_option(configuration, "num_threads", int),
            benchmark_time=get_option(configuration, "benchmark_time", int),
            input_fps=get_input_fps(configuration),
        )


class InputSpec(BaseModelExtraForbid):
    """Description of one model input to generate benchmark data for.

    Attributes:
        name: Name of the input tensor.
        shape: Shape of the input tensor.
        data_type: Data type of the input tensor.

    """

    name: str
    shape: list[int]
    data_type: DataType


def create_random_input(spec: InputSpec) -> npt.NDArray[np.generic]:
    """Generate a tensor in the model input format."""
    if spec.data_type is DataType.INT32:
        # Zero is a valid token index.
        return np.zeros(spec.shape, dtype=np.int32)
    rng = np.random.default_rng()
    if spec.data_type == DataType.INT8:
        return rng.integers(-128, 128, size=spec.shape, dtype=np.int8)
    if spec.data_type == DataType.INT16:
        return rng.integers(-32768, 32768, size=spec.shape, dtype=np.int16)
    if spec.data_type in {DataType.UINT8, DataType.UFXP8}:
        return rng.integers(0, 256, size=spec.shape, dtype=np.uint8)
    if spec.data_type in {DataType.UINT16, DataType.UFXP16}:
        return rng.integers(0, 65536, size=spec.shape, dtype=np.uint16)

    return rng.random(spec.shape).astype(spec.data_type.as_numpy_dtype())


def create_input_data(input_specs: Iterable[InputSpec]) -> "dai.NNData":
    """Pack a random tensor for each named input."""
    import depthai as dai

    packet = dai.NNData()
    for spec in input_specs:
        packet.addTensor(
            spec.name,
            create_random_input(spec),
            dataType=spec.data_type.as_dai_dtype(),
        )
    return packet


def _node_latency(state: "dai.NodeState") -> float | None:
    """Estimate processing time in ms, excluding input and output waits."""
    micros = (
        state.mainLoopTiming.durationStats.averageMicrosRecent
        - state.inputsGetTiming.durationStats.averageMicrosRecent
        - state.outputsSendTiming.durationStats.averageMicrosRecent
    )
    return micros / 1000 if micros > 0 else None


def run_dai_benchmark(
    device: "dai.Device",
    input_data: "dai.NNData",
    configure_network: Callable[["dai.node.NeuralNetwork"], None],
    *,
    latency_pattern: re.Pattern[str] | None,
    log_level: "dai.LogLevel",
    input_fps: float,
    num_threads: int,
    num_messages: int,
    benchmark_time: int,
    repetitions: int,
) -> Result:
    """Run the model on the device in a loop and measure its speed.

    Args:
        device: Device to run the pipeline on.
        input_data: Input that is sent to the model on every inference.
        configure_network: Loads the model into the network node.
        latency_pattern: Pattern of the latency in the device logs,
            with a ``latency_ms`` group. Use ``None`` to sample node timings.
        log_level: Log level at which the device reports the latency.
            The logs reach the callback only; stdout gets warnings.
        input_fps: Rate of the inputs, ``-1`` for no limit.
        num_threads: Number of inference threads of the network.
        num_messages: Number of messages in each throughput report.
        benchmark_time: Duration of the run in seconds. A value that is
            not positive runs ``repetitions`` reports instead.
        repetitions: Number of reports to collect in a run that
            ``benchmark_time`` does not limit.

    Returns:
        Mean ``fps`` and ``latency`` in milliseconds. Latency uses the mean
        of the device logs or the node's recent mean processing time.
        Short runs without timing data report ``"N/A"``.

    Raises:
        TypeError: If the report queue returns a message that is not a
            ``dai.BenchmarkReport``.
    """
    import depthai as dai

    latencies: list[float] = []

    def on_log_message(log_message: "dai.LogMessage") -> None:
        """Collect the inference latency from a device log message."""
        assert latency_pattern is not None
        latency = parse_inference_latency(log_message, latency_pattern)
        if latency is not None:
            latencies.append(latency)

    callback_id = (
        device.addLogCallback(on_log_message) if latency_pattern else None
    )
    device.setLogLevel(log_level)
    device.setLogOutputLevel(dai.LogLevel.WARN)

    fps_list = []
    try:
        with dai.Pipeline(device) as pipeline:
            if latency_pattern is None:
                pipeline.enablePipelineDebugging()
            benchmark_out = pipeline.create(dai.node.BenchmarkOut)
            benchmark_out.setRunOnHost(False)
            benchmark_out.setFps(input_fps)

            neural_network = pipeline.create(dai.node.NeuralNetwork)
            configure_network(neural_network)
            neural_network.setNumInferenceThreads(num_threads)

            benchmark_in = pipeline.create(dai.node.BenchmarkIn)
            benchmark_in.setRunOnHost(False)
            benchmark_in.sendReportEveryNMessages(num_messages)
            benchmark_in.logReportsAsWarnings(logReportsAsWarnings=False)

            benchmark_out.out.link(neural_network.input)
            neural_network.out.link(benchmark_in.input)

            output_queue = benchmark_in.report.createOutputQueue()
            input_queue = benchmark_out.input.createInputQueue()

            pipeline.start()
            input_queue.send(input_data)

            progress, on_tick, should_continue = create_progress_handler(
                benchmark_time, repetitions
            )

            with progress:
                while pipeline.isRunning() and should_continue():
                    benchmark_report = output_queue.get()
                    if not isinstance(benchmark_report, dai.BenchmarkReport):
                        raise TypeError(
                            "Expected BenchmarkReport, got "
                            f"{type(benchmark_report)}"
                        )

                    fps_list.append(benchmark_report.fps)
                    on_tick()
            if latency_pattern is None:
                state = (
                    pipeline.getPipelineState()
                    .nodes(neural_network.id)
                    .detailed()
                )
                latency = _node_latency(state)
                if latency is not None:
                    latencies.append(latency)
    finally:
        if callback_id is not None:
            device.removeLogCallback(callback_id)

    return {
        "fps": float(np.mean(fps_list)),
        "latency": float(np.mean(latencies)) if latencies else "N/A",
    }

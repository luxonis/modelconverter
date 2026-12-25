"""Benchmarking of converted models on an RVC2 device.

Runs a ``.blob`` or an NN Archive on a connected RVC2 device through a
DepthAI benchmark pipeline, feeding it random data of the shape the
model declares, and reports the throughput and the inference latency the
device logs.
"""

from pathlib import Path

import depthai as dai
import numpy as np
from luxonis_ml.typing import PathType
from typing_extensions import override

from modelconverter.platforms.base_benchmark import (
    Benchmark,
    Configuration,
    Result,
)
from modelconverter.platforms.dai_benchmark import (
    DAI_DEFAULTS,
    NetworkSetup,
    benchmark_dai_model,
    dai_thread_sweep,
)
from modelconverter.utils import environ
from modelconverter.utils.log_latency import RVC2_INFERENCE_LATENCY_RE


class RVC2Benchmark(Benchmark):
    """Benchmark of a model running on a connected RVC2 device."""

    _HUBAI_PLATFORM = "RVC2"

    @property
    @override
    def default_configuration(self) -> Configuration:
        """DepthAI settings for a single run.

        A positive ``benchmark_time`` in seconds overrides ``repetitions``.
        Each report covers ``num_messages`` inputs. Use ``num_threads`` to set
        inference parallelism and ``input_fps=-1`` for unlimited input rate.
        """
        return DAI_DEFAULTS.copy()

    @property
    @override
    def all_configurations(self) -> list[Configuration]:
        return dai_thread_sweep()

    @override
    def benchmark(self, configuration: Configuration) -> Result:
        """Measure throughput and inference latency from RVC2 device logs."""
        return benchmark_dai_model(
            configuration,
            platform="RVC2",
            prepare_network=self._prepare_network,
            latency_pattern=RVC2_INFERENCE_LATENCY_RE,
        )

    def _prepare_network(self, device: dai.Device) -> NetworkSetup:
        model = _load_model(self.model_path, device)

        def configure_network(network: dai.node.NeuralNetwork) -> None:
            """Load the archive or the blob into the network node."""
            if isinstance(model, dai.NNArchive):
                network.setNNArchive(model)
            else:
                network.setBlobPath(model)

        return _random_input_data(model), configure_network


def _load_model(
    model_path: PathType, device: dai.Device
) -> dai.NNArchive | Path:
    """Load the NN Archive of a path or a HubAI slug, or keep a blob path."""
    if isinstance(model_path, str):
        return dai.NNArchive(
            Path(
                dai.getModelFromZoo(
                    dai.NNModelDescription(
                        model_path, platform=device.getPlatformAsString()
                    ),
                    apiKey=environ.HUBAI_API_KEY or "",
                )
            )
        )
    if str(model_path).endswith(".tar.xz"):
        return dai.NNArchive(model_path)
    if model_path.suffix == ".blob":
        return model_path
    raise ValueError(
        "Unsupported model format. Supported formats: .tar.xz, .blob, or HubAI model slug."
    )


def _random_input_data(model: dai.NNArchive | Path) -> dai.NNData:
    """Build a random 8-bit HWC image for each input of the model."""
    if isinstance(model, dai.NNArchive):
        sizes = [
            (archive_input.name, archive_input.shape[::-1])
            for archive_input in model.getConfig().model.inputs
        ]
    else:
        blob = dai.OpenVINO.Blob(model)
        sizes = [
            (name, blob.networkInputs[name].dims)
            for name in blob.networkInputs
        ]

    input_data = dai.NNData()
    rng = np.random.default_rng()
    for name, size in sizes:
        img = rng.integers(0, 255, (size[1], size[0], 3), np.uint8)
        input_data.addTensor(name, img)
    return input_data

"""Benchmark native RVC2NG binaries and NNArchives on the device."""

import json
import re
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from uuid import uuid4

from typing_extensions import override

from modelconverter.platforms.base_benchmark import (
    Benchmark,
    Configuration,
    ConfigValue,
    Result,
    get_option,
    get_optional_option,
)
from modelconverter.platforms.dai_benchmark import (
    DAI_DEFAULTS,
    InputSpec,
    NetworkSetup,
    benchmark_dai_model,
    create_input_data,
    dai_thread_sweep,
)
from modelconverter.utils import DataType, SSHHandler, get_metadata
from modelconverter.utils.types import is_rvc2ng_model

if TYPE_CHECKING:
    import depthai as dai


def _archive_binary(archive_path: Path, dest: Path) -> Path:
    """Copy the binary selected by the NNArchive config."""
    with tarfile.open(archive_path) as archive:
        try:
            config = archive.extractfile("config.json")
            if config is None:
                raise ValueError(
                    "Expected a config.json file in the NNArchive."
                )
            name = json.load(config)["model"]["metadata"]["path"]
            if not name.endswith(".bin"):
                raise ValueError(
                    "Expected an NNArchive containing a native RVC2NG .bin."
                )
            model = archive.extractfile(name)
            if model is None:
                raise ValueError(f"Expected a model file at {name}.")
        except KeyError as exc:
            raise ValueError(
                f"Invalid NNArchive {archive_path.name}: {exc}"
            ) from exc
        with dest.open("wb") as file:
            shutil.copyfileobj(model, file)
    return dest


def _parse_dmp_report(stdout: str) -> Result:
    """Convert DMP mean inference time from microseconds to milliseconds."""
    match = re.search(
        r"Run\[\d+\]\s+(\d+) usec ;\s+\[FPS\] ([\d.eE+-]+) fps ;\s+"
        r"\[DrambwR\] (\d+) Bytes ;\s+\[DrambwW\] (\d+) Bytes",
        stdout,
    )
    if not match:
        raise RuntimeError(
            "Missing inference_single_session benchmark summary."
        )
    return {
        "latency": int(match[1]) / 1000,
        "fps": float(match[2]),
        "dram_read_bytes": int(match[3]),
        "dram_write_bytes": int(match[4]),
    }


def _benchmark_dmp(path: Path, ip: str, num_images: int) -> Result:
    if num_images < 1:
        raise ValueError("DMP benchmarking requires a positive --num-images.")
    handler = SSHHandler(ip)
    remote = f"/tmp/modelconverter-{uuid4().hex}"  # noqa: S108
    with TemporaryDirectory() as work:
        if path.suffix != ".bin":
            path = _archive_binary(path, Path(work) / "model.bin")
        if not is_rvc2ng_model(path):
            raise ValueError(f"Expected a native RVC2NG binary: {path}")
        handler.shell(f"mkdir -m 700 {remote}")
        try:
            handler.push(path, f"{remote}/model.bin")
            code, stdout, stderr = handler.shell(
                f"inference_single_session {remote}/model.bin -n {num_images + 1} -p 0",
                check=False,
            )
            if code:
                raise RuntimeError(
                    f"inference_single_session failed: {stderr.strip() or stdout.strip()}"
                )
            return _parse_dmp_report(stdout)
        finally:
            handler.shell(
                f"rm -f {remote}/model.bin && rmdir {remote}", check=False
            )


class RVC2NGBenchmark(Benchmark):
    """Benchmark via DepthAI by default or DMP over SSH.

    Set ``dai_benchmark=False`` and ``device_ip`` to run the device's
    ``inference_single_session`` tool. It measures ``num_images`` inferences
    after one warmup and reports DRAM traffic in bytes per inference.
    """

    _VALID_EXTENSIONS = (".tar.xz", ".bin")

    @property
    @override
    def default_configuration(self) -> Configuration:
        """Use DepthAI timing and thread settings by default.

        DMP uses ``num_images`` for the measured run count and requires
        ``device_ip`` for SSH.
        """
        return {
            **DAI_DEFAULTS,
            "dai_benchmark": True,
            "device_ip": None,
            "num_images": 500,
        }

    @property
    @override
    def all_configurations(self) -> list[Configuration]:
        return dai_thread_sweep()

    @override
    def run(
        self, *, full: bool = True, save: bool = False, **kwargs: ConfigValue
    ) -> None:
        """Only DepthAI supports the full inference thread sweep."""
        super().run(
            full=full and kwargs.get("dai_benchmark") is not False,
            save=save,
            **kwargs,
        )

    @override
    def benchmark(self, configuration: Configuration) -> Result:
        """Measure throughput and latency with the selected backend."""
        if get_option(configuration, "dai_benchmark", bool):
            configuration.pop("num_images", None)
            return benchmark_dai_model(
                configuration,
                platform="RVC2NG",
                prepare_network=self._prepare_network,
            )

        ip = get_optional_option(configuration, "device_ip", str)
        if not ip:
            raise ValueError(
                "Native RVC2NG benchmarking requires --device-ip for SSH."
            )
        for key in DAI_DEFAULTS:
            configuration.pop(key, None)
        return _benchmark_dmp(
            Path(self.model_path),
            ip,
            get_option(configuration, "num_images", int),
        )

    @override
    def _extra_header(
        self, results: list[tuple[Configuration, Result]]
    ) -> list[str]:
        if "dram_read_bytes" not in results[0][1]:
            return []
        return ["DRAM read (bytes)", "DRAM write (bytes)"]

    @override
    def _extra_row_cells(
        self, configuration: Configuration, result: Result
    ) -> list[str]:
        if "dram_read_bytes" not in result:
            return []
        return [
            str(result["dram_read_bytes"]),
            str(result["dram_write_bytes"]),
        ]

    def _prepare_network(self, device: "dai.Device") -> NetworkSetup:
        path = Path(self.model_path)
        if path.suffix == ".bin":
            if not is_rvc2ng_model(path):
                raise ValueError(f"Expected a native RVC2NG binary: {path}")
            try:
                metadata = get_metadata(path)
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "Install lz4 to benchmark a standalone RVC2NG .bin or use an NNArchive."
                ) from exc
            specs = [
                InputSpec(
                    name=name,
                    shape=shape,
                    data_type=metadata.input_dtypes[name],
                )
                for name, shape in metadata.input_shapes.items()
            ]
            return create_input_data(specs), lambda nn: nn.setModelPath(path)

        import depthai as dai

        archive = dai.NNArchive(path)
        model = archive.getConfig().model
        if not model.metadata.path.endswith(".bin"):
            raise ValueError(
                "Expected an NNArchive containing a native RVC2NG .bin."
            )
        specs = [
            InputSpec(
                name=inp.name,
                shape=inp.shape,
                data_type=DataType(inp.dtype.name.lower()),
            )
            for inp in model.inputs
        ]
        return create_input_data(specs), lambda nn: nn.setNNArchive(archive)

"""Per-platform conversion, inference and benchmarking packages.

Each platform provides an exporter and an inferer. All except Hailo
support benchmarking. Only RVC4 provides an analyzer and a visualizer.
The exporters and inferers drive the vendor toolchains
and run inside the platform's Docker image. The benchmarks, the
analyzer and the visualizer run on the host. The getters re-exported
from this package pick the implementation matching the requested
platform.
"""

from .getters import (
    get_analyzer,
    get_benchmark,
    get_exporter,
    get_inferer,
    get_visualizer,
)

__all__ = [
    "get_analyzer",
    "get_benchmark",
    "get_exporter",
    "get_inferer",
    "get_visualizer",
]

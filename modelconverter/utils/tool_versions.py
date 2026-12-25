"""Default conversion tool versions of the supported platforms.

Each platform is converted by a vendor toolchain that ships in its own
Docker image, and several versions of it may be available. This module
holds the version used when the user does not pass ``--tool-version``.
"""

from typing import Literal

PlatformName = Literal["rvc2", "rvc2ng", "rvc3", "rvc4", "hailo"]


def get_default_tool_version(platform: PlatformName) -> str:
    """Return the default conversion tool version for a platform.

    Args:
        platform: Name of the platform.

    Returns:
        Version string of the toolchain used for ``platform`` by
        default.

    """
    return {
        "rvc2": "2022.3.0",
        "rvc2ng": "2.3.0.1",
        "rvc3": "2022.3.0",
        "rvc4": "2.41.0",
        "hailo": "2025.04",
    }[platform]
